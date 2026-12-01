"""xlabel 推理服务：多路视频流推理（检测、分割、关键点、分类）+ 告警推送 + HTTP 接口。

视频流支持 RTSP、HTTP-FLV、HLS（m3u8）、http 上的 MP4，也可以是本地视频文件。

只依赖 onnxruntime、opencv-python-headless、numpy，配置见 config.json，说明见 README.md。
运行：python service.py [config.json]
"""

from __future__ import annotations

import base64
import collections
import datetime as dt
import email.parser
import email.policy
import json
import logging
import os
import queue
import socket
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

# 提示文字的语言：服务包里带 locale.json（中文原文 → 译文）时用它，没有就是中文
try:
    _LOCALE = json.loads((Path(__file__).with_name("locale.json")).read_text(encoding="utf-8"))
except (OSError, ValueError):
    _LOCALE = {}


def tr(zh: str) -> str:
    return _LOCALE.get(zh) or zh


import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
# 模型解码（检测、分割、关键点、分类；Wulabel 和 Ultralytics 等格式）：服务包里 onnx_decode.py 和本文件放在一起，
# 开发时用 worker/xlabel_worker 里的同一份
for _d in (HERE, HERE.parent / "xlabel_worker"):
    if (_d / "onnx_decode.py").exists():
        sys.path.insert(0, str(_d))
        break
from onnx_decode import OnnxModel  # noqa: E402
log = logging.getLogger("xlabel")


# ---------------- 推理 ----------------


class Detector:
    """模型解码交给 onnx_decode：任务（检测、分割、关键点、分类）和格式（Wulabel、Ultralytics 等）自动识别"""

    def __init__(self, model_path: Path, use_gpu: bool, max_side: int):
        mj = model_path.with_name("model.json")
        meta = json.loads(mj.read_text(encoding="utf-8")) if mj.exists() else {}
        self.m = OnnxModel(model_path, meta, use_gpu=use_gpu, max_side=max_side)
        self.task = self.m.task
        self.classes: list[str] = self.m.classes
        # 多标签分类：每个类别各自的分数，够阈值的都算
        self.multi = self.m.multi
        self.lock = threading.Lock()
        log.info(tr("模型已加载：%s，类别 %s，推理设备 %s"), model_path.name, self.classes, self.m.provider)

    def name_of(self, i: int) -> str:
        return self.classes[i] if 0 <= i < len(self.classes) else str(i)

    def detect(self, bgr: np.ndarray, min_score: float = 0.05) -> list[dict]:
        """检测、分割、关键点：每个目标一项，带 box [x, y, w, h]（分割多 polygon，关键点多 keypoints [x, y, v, ...]）。
        分类：概率不低于 min_score 的类别各一项（按概率从高到低，最多 5 个；多标签分类不限个数），没有 box"""
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self.lock:
            res = self.m.predict(rgb, min_score)
        out = []
        for r in res:
            d = {"label": self.name_of(r["cls"]), "score": round(float(r["score"]), 4)}
            if "box" in r:
                x0, y0, x1, y1 = r["box"]
                d["box"] = [round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)]
                if self.task == "segment":
                    d["polygon"] = [round(v, 1) for v in r.get("polygon") or []]
                elif self.task == "pose":
                    d["keypoints"] = [round(v, 1) if j % 3 < 2 else int(v) for j, v in enumerate(r.get("keypoints") or [])]
            out.append(d)
        return out


def draw(bgr: np.ndarray, dets: list[dict], skeleton: list | None = None) -> np.ndarray:
    img = bgr.copy()
    red = (0, 0, 255)
    for k, d in enumerate(dets):
        if "box" not in d:
            # 分类：整张图的类别写在左上角
            cv2.putText(img, f"{d['label']} {d['score']:.2f}", (10, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8, red, 2)
            continue
        x, y, w, h = map(int, d["box"])
        poly = d.get("polygon")
        if poly:
            cv2.polylines(img, [np.array(poly, dtype=np.int32).reshape(-1, 2)], True, red, 2)
        else:
            cv2.rectangle(img, (x, y), (x + w, y + h), red, 2)
        kp = d.get("keypoints")
        if kp:
            pts = [(int(kp[i]), int(kp[i + 1])) if kp[i + 2] > 0 else None for i in range(0, len(kp), 3)]
            for a, b in skeleton or []:
                if 0 <= a < len(pts) and 0 <= b < len(pts) and pts[a] and pts[b]:
                    cv2.line(img, pts[a], pts[b], (0, 200, 255), 2)
            for p in pts:
                if p:
                    cv2.circle(img, p, 4, (0, 255, 0), -1)
        cv2.putText(img, f"{d['label']} {d['score']:.2f}", (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, red, 2)
    return img


def save_jpg(path: Path, img: np.ndarray, quality: int = 90) -> None:
    # cv2.imwrite 不支持中文路径
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buf.tobytes())


# ---------------- 推送 ----------------


def mqtt_publish(cfg: dict, payload: bytes) -> None:
    """最简 MQTT 3.1.1 发布（QoS 0），不依赖第三方库"""

    def s16(b: bytes) -> bytes:
        return struct.pack("!H", len(b)) + b

    def rlen(n: int) -> bytes:
        out = b""
        while True:
            d, n = n % 128, n // 128
            out += bytes([d | (0x80 if n else 0)])
            if not n:
                return out

    flags = 0x02
    body = s16(cfg.get("client_id", f"xlabel-{os.getpid()}").encode())
    if cfg.get("username"):
        flags |= 0x80
        body += s16(cfg["username"].encode())
    if cfg.get("password"):
        flags |= 0x40
        body += s16(cfg["password"].encode())
    var = s16(b"MQTT") + bytes([4, flags]) + struct.pack("!H", 30)
    with socket.create_connection((cfg["host"], int(cfg.get("port", 1883))), timeout=5) as s:
        s.sendall(b"\x10" + rlen(len(var) + len(body)) + var + body)
        ack = s.recv(4)
        if len(ack) < 4 or ack[0] != 0x20 or ack[3] != 0:
            raise RuntimeError(tr("MQTT 连接被拒绝：") + repr(ack))
        pub = s16(cfg["topic"].encode()) + payload
        s.sendall(b"\x30" + rlen(len(pub)) + pub)
        s.sendall(b"\xe0\x00")


class Notifier(threading.Thread):
    """告警推送放到单独线程，网络慢不影响检测"""

    def __init__(self, cfg: dict):
        super().__init__(daemon=True)
        self.cfg = cfg
        self.q: queue.Queue = queue.Queue(maxsize=200)

    def push(self, alert: dict, image: np.ndarray | None) -> None:
        try:
            self.q.put_nowait((alert, image))
        except queue.Full:
            log.warning(tr("告警推送队列已满，丢弃一条告警"))

    def run(self):
        while True:
            alert, image = self.q.get()
            msg = dict(alert)
            wh = self.cfg.get("webhook") or {}
            if wh.get("url"):
                if wh.get("with_image") and image is not None:
                    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok:
                        msg["image_base64"] = base64.b64encode(buf.tobytes()).decode()
                try:
                    req = urllib.request.Request(
                        wh["url"],
                        data=json.dumps(msg, ensure_ascii=False).encode("utf-8"),
                        headers={"Content-Type": "application/json", **(wh.get("headers") or {})},
                        method="POST",
                    )
                    urllib.request.urlopen(req, timeout=10).read()
                except Exception as e:
                    log.warning(tr("Webhook 推送失败：%s"), e)
            mq = self.cfg.get("mqtt") or {}
            if mq.get("host"):
                try:
                    mqtt_publish(mq, json.dumps(alert, ensure_ascii=False).encode("utf-8"))
                except Exception as e:
                    log.warning(tr("MQTT 推送失败：%s"), e)


# ---------------- 规则 ----------------


def in_hours(spec: str, now: dt.datetime) -> bool:
    """生效时段，如 "07:00-19:00"；跨天写 "22:00-06:00"；为空表示全天"""
    if not spec:
        return True
    try:
        a, b = [dt.datetime.strptime(x.strip(), "%H:%M").time() for x in spec.split("-")]
    except ValueError:
        return True
    t = now.time()
    return a <= t <= b if a <= b else (t >= a or t <= b)


def in_region(box: list[float] | None, region: list[list[float]] | None, w: int, h: int) -> bool:
    """区域是归一化坐标（0~1）的多边形；判断框的底边中点（人、车站立的位置）。分类结果没有框，不按区域过滤"""
    if not region or len(region) < 3 or box is None:
        return True
    poly = np.array([[p[0] * w, p[1] * h] for p in region], dtype=np.float32)
    x, y, bw, bh = box
    return cv2.pointPolygonTest(poly, (x + bw / 2, y + bh), False) >= 0


# ---------------- 视频流 ----------------


class Stream(threading.Thread):
    def __init__(self, scfg: dict, cfg: dict, det: Detector, notifier: Notifier, alerts: collections.deque):
        super().__init__(daemon=True)
        self.s = scfg
        self.cfg = cfg
        self.det = det
        self.notifier = notifier
        self.alerts = alerts
        self.name = scfg.get("name") or scfg["url"]
        self.status = {"name": self.name, "connected": False, "last_frame": None, "last_detect": None, "frames": 0, "errors": 0}
        self.frame = None
        self.lock = threading.Lock()
        self.cooldown: dict[str, float] = {}
        self.last_reflux = 0.0
        self.running = True

    def reader(self):
        url = self.s["url"]
        while self.running:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                self.status["connected"] = False
                self.status["errors"] += 1
                if "://" in url:
                    log.warning(tr("[%s] 连接失败，10 秒后重试"), self.name)
                elif os.path.isdir(url):
                    log.warning(tr("[%s] 地址是文件夹，要填视频文件本身（比如 D:\\测试\\1.mp4），10 秒后重试"), self.name)
                elif not os.path.exists(url):
                    log.warning(tr("[%s] 视频文件不存在：%s，10 秒后重试"), self.name, url)
                else:
                    log.warning(tr("[%s] 视频文件打不开（格式不支持或文件损坏；路径有中文的话换成英文路径试试），10 秒后重试"), self.name)
                time.sleep(10)
                continue
            # 本地视频文件和 http(s) 点播（MP4、点播 m3u8，有总帧数）按原速循环播放；直播流有多少读多少
            is_file = "://" not in url or (
                url.lower().startswith(("http://", "https://")) and (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) > 0
            )
            self.status["connected"] = True
            log.info(tr("[%s] 已连接"), self.name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            while self.running:
                ok, frame = cap.read()
                if not ok:
                    if is_file and self.s.get("loop", True):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break
                with self.lock:
                    self.frame = frame
                self.status["frames"] += 1
                self.status["last_frame"] = time.time()
                if is_file:
                    time.sleep(1 / fps)
            cap.release()
            self.status["connected"] = False
            if is_file and not self.s.get("loop", True) and self.running:
                # 本地视频设了不循环：播完就停，不再从头播
                log.info(tr("[%s] 视频播放完了"), self.name)
                return
            log.warning(tr("[%s] 断开，5 秒后重连"), self.name)
            time.sleep(5)

    def run(self):
        threading.Thread(target=self.reader, daemon=True).start()
        interval = float(self.s.get("interval", self.cfg.get("interval", 1.0)))
        rules = self.cfg.get("alert", {})
        while self.running:
            t0 = time.time()
            with self.lock:
                frame, self.frame = self.frame, None
            if frame is not None:
                try:
                    self.handle(frame, rules)
                except Exception:
                    log.exception(tr("[%s] 检测出错"), self.name)
            time.sleep(max(0.05, interval - (time.time() - t0)))

    def handle(self, frame: np.ndarray, rules: dict):
        now = dt.datetime.now()
        h, w = frame.shape[:2]
        dets = self.det.detect(frame, min_score=0.05)
        self.status["last_detect"] = time.time()
        min_score = alert_min_score({"alert": rules}, 0.5)
        # 每个类别单独的阈值（多标签分类用评估时按类别算出的），没写的类别用 min_score
        class_scores = rules.get("class_scores") or {}
        labels = set(rules.get("labels") or [])
        region = self.s.get("region")
        hits = [
            d for d in dets
            if d["score"] >= float(class_scores.get(d["label"], min_score))
            and (not labels or d["label"] in labels)
            and in_region(d.get("box"), region, w, h)
        ]
        # 现场回流：拿不准的画面存下来，回到 xlabel 里标注
        rf = self.cfg.get("reflux", {})
        if rf.get("enabled", True):
            lo, hi = float(rf.get("low", 0.3)), float(rf.get("high", 0.5))
            if any(lo <= d["score"] < hi for d in dets) and time.time() - self.last_reflux >= float(rf.get("interval", 60)):
                self.last_reflux = time.time()
                save_jpg(HERE / "reflux" / now.strftime("%Y%m%d") / f"{safe(self.name)}_{now:%H%M%S}.jpg", frame, 95)
        if not hits or not in_hours(rules.get("hours", ""), now):
            return
        cool = float(rules.get("cooldown", 60))
        fresh = []
        for d in hits:
            last = self.cooldown.get(d["label"], 0)
            if time.time() - last >= cool:
                fresh.append(d)
        if not fresh:
            return
        for d in fresh:
            self.cooldown[d["label"]] = time.time()
        img = draw(frame, hits, self.cfg.get("skeleton"))
        snap = None
        if rules.get("save_image", True):
            snap = HERE / "alerts" / now.strftime("%Y%m%d") / f"{safe(self.name)}_{now:%H%M%S}.jpg"
            save_jpg(snap, img)
        alert = {
            "stream": self.name,
            "time": now.isoformat(timespec="seconds"),
            "labels": sorted({d["label"] for d in fresh}),
            "detections": hits,
            "width": w,
            "height": h,
            "image": str(snap.relative_to(HERE)).replace("\\", "/") if snap else None,
        }
        # 可以直接拼在服务地址后面访问的截图地址（已转义中文）
        alert["image_url"] = "/" + urllib.parse.quote(alert["image"]) if alert["image"] else None
        self.alerts.appendleft(alert)
        log.info(tr("[%s] 告警：%s"), self.name, tr("、").join(alert["labels"]))
        self.notifier.push(alert, img)


def safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name)[:40]


# ---------------- 文件夹模式 ----------------

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".flv", ".wmv", ".m4v", ".ts"}
# Wulabel 批量识别的结果文件夹里有这个记号，扫描时整个跳过
RESULT_MARK = ".wulabel-result"


def passes(d: dict, rules: dict) -> bool:
    """一个识别结果过不过告警规则的阈值和类别（不看检测区域、时段）"""
    min_score = alert_min_score({"alert": rules}, 0.5)
    class_scores = rules.get("class_scores") or {}
    labels = set(rules.get("labels") or [])
    return d["score"] >= float(class_scores.get(d["label"], min_score)) and (not labels or d["label"] in labels)


def read_image(path: Path):
    """读图片，支持中文路径"""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def open_video(path: Path):
    """打开本地视频；OpenCV 打不开（比如 Windows 上的中文路径）时先复制到临时文件再打开。返回 (cap, 临时文件或 None)"""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if cap.isOpened():
        return cap, None
    import shutil
    import tempfile

    tmp = Path(tempfile.gettempdir()) / f"wulabel-watch-{os.getpid()}{path.suffix.lower()}"
    shutil.copyfile(path, tmp)
    return cv2.VideoCapture(str(tmp), cv2.CAP_FFMPEG), tmp


def mmss(t: float) -> str:
    return f"{int(t // 60):02d}m{int(t % 60):02d}s"


class FolderWatcher(threading.Thread):
    """文件夹模式：定时扫描一个文件夹（包括子文件夹），新放进来、不再变化的图片和视频自动识别一遍。
    视频每隔几秒取一帧，一个类别在几帧里检出就算有。识别出的每个类别存一张带框截图，按所在子文件夹（比如单号）放好，
    每个文件在「识别结果.csv」里追加一行；过了告警规则的照常推送。识别过的记在结果文件夹里，重启服务不会重复识别"""

    def __init__(self, wcfg: dict, cfg: dict, det: Detector, notifier: Notifier, alerts: collections.deque):
        super().__init__(daemon=True)
        self.w, self.cfg, self.det, self.notifier, self.alerts = wcfg, cfg, det, notifier, alerts
        self.dir = Path(wcfg["dir"])
        out = Path(wcfg.get("out") or "watch_results")
        self.out = out if out.is_absolute() else HERE / out
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / RESULT_MARK).write_text("Wulabel results\n", encoding="utf-8")
        self.state_path = self.out / ".wulabel-watch.json"
        try:
            self.done: dict = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.done = {}
        # 上次扫描时文件的 [大小, 修改时间]：连续两次一样才算放好了（还在复制的不识别）
        self.seen: dict = {}
        self.status = {"dir": str(self.dir), "out": str(self.out), "processed": 0, "last_file": None, "last_time": None, "errors": 0}

    def files(self):
        for root, dirs, names in os.walk(self.dir):
            rp = Path(root)
            if (rp / RESULT_MARK).exists() or rp == self.out or self.out in rp.parents:
                dirs[:] = []
                continue
            for n in names:
                ext = os.path.splitext(n)[1].lower()
                if ext in IMAGE_EXTS or ext in VIDEO_EXTS:
                    yield rp / n

    def run(self):
        log.info(tr("文件夹模式：监控 %s，结果放在 %s"), self.dir, self.out)
        interval = float(self.w.get("interval", 10))
        while True:
            try:
                self.scan()
            except Exception:
                log.exception(tr("文件夹模式扫描出错"))
            time.sleep(max(2.0, interval))

    def scan(self):
        if not self.dir.is_dir():
            log.warning(tr("要监控的文件夹不存在：%s"), self.dir)
            return
        for f in self.files():
            rel = f.relative_to(self.dir).as_posix()
            try:
                st = f.stat()
            except OSError:
                continue
            sig = [st.st_size, int(st.st_mtime)]
            if self.done.get(rel) == sig:
                continue
            if self.seen.get(rel) != sig or time.time() - st.st_mtime < float(self.w.get("settle", 5)):
                self.seen[rel] = sig
                continue
            try:
                self.handle(f, rel)
            except Exception:
                self.status["errors"] += 1
                log.exception(tr("识别出错：%s"), rel)
            self.done[rel] = sig
            self.state_path.write_text(json.dumps(self.done, ensure_ascii=False), encoding="utf-8")

    def frames(self, f: Path):
        """视频每隔几秒取一帧，返回 [(秒, 画面)]；图片就是它自己"""
        if f.suffix.lower() in IMAGE_EXTS:
            img = read_image(f)
            return [(0.0, img)] if img is not None else []
        cap, tmp = open_video(f)
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25
            step = max(1, int(round(fps * float(self.w.get("every", 1.0)))))
            out, i = [], 0
            while cap.grab():
                if i % step == 0:
                    ok, frame = cap.retrieve()
                    if ok:
                        out.append((i / fps, frame))
                i += 1
            return out
        finally:
            cap.release()
            if tmp:
                tmp.unlink(missing_ok=True)

    def handle(self, f: Path, rel: str):
        rules = self.cfg.get("alert", {})
        frames = self.frames(f)
        if not frames:
            raise RuntimeError(tr("读不了这个文件"))
        min_frames = max(1, int(self.w.get("min_frames", 1)))
        # 每个类别：检出的帧数、最高分，以及最高分那一帧的画面和结果
        best: dict = {}
        for t, img in frames:
            dets = [d for d in self.det.detect(img, min_score=0.05) if passes(d, rules)]
            for d in dets:
                b = best.setdefault(d["label"], {"n": 0, "score": 0.0})
                b["n"] += 1
                if d["score"] > b["score"]:
                    b.update(score=d["score"], t=t, img=img, dets=dets)
        hits = {k: v for k, v in best.items() if v["n"] >= min_frames}
        folder = Path(rel).parent.as_posix()
        folder = "" if folder == "." else folder
        shots = []
        for label, b in sorted(hits.items(), key=lambda kv: -kv[1]["score"]):
            shot = self.out / folder / f"{safe(f.stem)}_{safe(label)}_{mmss(b['t'])}_{b['score']:.2f}.jpg"
            save_jpg(shot, draw(b["img"], b["dets"], self.cfg.get("skeleton")))
            shots.append(shot)
        video = f.suffix.lower() in VIDEO_EXTS
        if hits:
            text = tr("；").join(tr("{name}（{n} 帧）").format(name=k, n=v["n"]) if video else k for k, v in hits.items())
        else:
            text = tr("没有目标")
        top = max((v["score"] for v in hits.values()), default=0.0)
        now = dt.datetime.now()
        csv_path = self.out / (tr("识别结果") + ".csv")
        new = not csv_path.exists()
        import csv

        with open(csv_path, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as fp:
            w = csv.writer(fp)
            if new:
                w.writerow([tr("时间"), tr("文件"), tr("文件夹"), tr("结果"), tr("最高分"), tr("截图")])
            w.writerow([now.isoformat(sep=" ", timespec="seconds"), rel, folder, text, f"{top:.3f}" if hits else "", "; ".join(s.name for s in shots)])
        self.status.update(processed=self.status["processed"] + 1, last_file=rel, last_time=time.time())
        log.info(tr("[文件夹] %s：%s"), rel, text)
        if not hits or not in_hours(rules.get("hours", ""), now):
            return
        b = max(hits.values(), key=lambda v: v["score"])
        img = draw(b["img"], b["dets"], self.cfg.get("skeleton"))
        alert = {
            "stream": tr("文件夹"),
            "file": rel,
            "folder": folder,
            "time": now.isoformat(timespec="seconds"),
            "labels": sorted(hits),
            "detections": b["dets"],
            "width": int(img.shape[1]),
            "height": int(img.shape[0]),
            "image": None,
            "image_url": None,
        }
        self.alerts.appendleft(alert)
        self.notifier.push(alert, img)


# ---------------- HTTP 接口 ----------------


def form_image(content_type: str, body: bytes) -> bytes | None:
    """multipart/form-data 里的图片：字段名 image 或 file（网页 FormData、小程序 uploadFile、requests 的 files= 都是这种）"""
    msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
        b"Content-Type: " + content_type.encode("latin-1") + b"\r\n\r\n" + body
    )
    if not msg.is_multipart():
        return None
    parts = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name and name not in parts:
            parts[name] = part.get_payload(decode=True)
    return parts.get("image") or parts.get("file")


def alert_min_score(cfg: dict, default: float = 0.4) -> float:
    """配置里的 alert.min_score；没写、写成 null / 空字符串 / 不是 0~1 的数时用默认值，不让服务起不来"""
    try:
        v = float((cfg.get("alert") or {}).get("min_score"))
    except (TypeError, ValueError, AttributeError):
        return default
    return v if 0 <= v <= 1 else default


# 只有这两个接口允许网页直接调用（跨域）；告警记录、截图、回流图片不开放给别的网页读
CORS_PATHS = ("/predict", "/health")


def make_handler(det: Detector, streams: list[Stream], alerts: collections.deque, watcher=None, default_conf: float = 0.4):
    """default_conf：/predict 没带 conf 参数时的置信度阈值（main 里用配置的 alert.min_score）"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def cors_ok(self):
            # 请求行解析失败时（send_error）可能还没有 path
            return (getattr(self, "path", "") or "").split("?")[0] in CORS_PATHS

        def end_headers(self):
            if self.cors_ok():
                self.send_header("Access-Control-Allow-Origin", "*")
            super().end_headers()

        def do_OPTIONS(self):
            # 浏览器跨域预检：只给允许跨域的接口
            if not self.cors_ok():
                self.send_json({"error": tr("接口不存在")}, 404)
                return
            self.send_response(204)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def send_json(self, obj, code=200):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            # 路径里可能有中文（截图文件名带视频流名称）
            path = urllib.parse.unquote(self.path.split("?")[0])
            if path == "/health":
                self.send_json(
                    {
                        "ok": True,
                        "task": det.task,
                        "classes": det.classes,
                        "streams": [s.status for s in streams],
                        "watch": watcher.status if watcher else None,
                    }
                )
            elif path == "/alerts":
                q = dict(p.split("=", 1) for p in self.path.partition("?")[2].split("&") if "=" in p)
                self.send_json(list(alerts)[: int(q.get("limit", 50))])
            elif path.startswith("/alerts/") or path.startswith("/reflux/"):
                f = (HERE / path.lstrip("/")).resolve()
                if HERE in f.parents and f.is_file():
                    data = f.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_json({"error": tr("文件不存在")}, 404)
            else:
                self.send_json({"error": tr("接口不存在"), "endpoints": ["GET /health", "GET /alerts?limit=50", "POST /predict"]}, 404)

        def do_POST(self):
            if self.path.split("?")[0] != "/predict":
                self.send_json({"error": tr("接口不存在")}, 404)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            ctype = self.headers.get("Content-Type", "")
            # 三种传法：图片原始字节；JSON {"image": base64}；表单（multipart/form-data）字段 image 或 file
            if ctype.startswith("application/json"):
                try:
                    body = base64.b64decode(json.loads(body)["image"])
                except Exception:
                    self.send_json({"error": tr("JSON 需要 image 字段（base64 图片）")}, 400)
                    return
            elif ctype.startswith("multipart/form-data"):
                try:
                    body = form_image(ctype, body)
                except Exception:
                    body = None
                if not body:
                    self.send_json({"error": tr("表单需要 image 或 file 字段（图片文件）")}, 400)
                    return
            img = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
            if img is None:
                self.send_json({"error": tr("图片解码失败")}, 400)
                return
            q = dict(p.split("=", 1) for p in self.path.partition("?")[2].split("&") if "=" in p)
            try:
                conf = float(q["conf"]) if q.get("conf") else default_conf
            except ValueError:
                self.send_json({"error": tr("conf 要是 0~1 之间的数字")}, 400)
                return
            t0 = time.time()
            dets = det.detect(img, conf)
            self.send_json(
                {"task": det.task, "width": img.shape[1], "height": img.shape[0], "detections": dets, "ms": round((time.time() - t0) * 1000, 1)}
            )

    return Handler


def main():
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    (HERE / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(HERE / "logs" / "service.log", encoding="utf-8")],
    )
    det = Detector(HERE / cfg.get("model", "model.onnx"), bool(cfg.get("gpu", True)), int(cfg.get("max_side", 1280)))
    notifier = Notifier(cfg)
    notifier.start()
    alerts: collections.deque = collections.deque(maxlen=500)
    streams = [Stream(s, cfg, det, notifier, alerts) for s in cfg.get("streams", []) if s.get("url")]
    for s in streams:
        s.start()
    # 文件夹模式：监控一个文件夹，新放进来的图片、视频自动识别
    watcher = None
    wcfg = cfg.get("watch") or {}
    if wcfg.get("dir"):
        watcher = FolderWatcher(wcfg, cfg, det, notifier, alerts)
        watcher.start()
    port = int(cfg.get("port", 8090))
    server = ThreadingHTTPServer((cfg.get("host", "0.0.0.0"), port), make_handler(det, streams, alerts, watcher, alert_min_score(cfg)))
    log.info(tr("推理服务已启动：%d 路视频，HTTP 接口 http://%s:%d"), len(streams), cfg.get("host", "0.0.0.0"), port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info(tr("已停止"))


if __name__ == "__main__":
    main()
