"""Ultralytics 训练引擎：YOLOv8 / YOLO11 / YOLO12 / YOLO26 / YOLOv10 / YOLOv9 / YOLOv5u / RT-DETR 等，
以及用户自己的 .pt（接着训）、.yaml（从头训）。

和内置模型用同一套事件（progress / metric / batch / done），训完自动：导出 ONNX → model.onnx + model.json
→ 用 Wulabel 自己的评估跑验证集 / 测试集写 eval.json。之后预标注、评估、部署都按 ONNX 模型处理。

配置（桌面端写）：
    dataset     评估用的数据集（COCO；分类是分类文件夹 + 清单）
    data_yolo   训练用的 YOLO 格式数据集（检测、分割、关键点）；分类直接用 dataset
    out         训练记录目录；Ultralytics 的产物在 out/native/
    model       模型名（yolo11s-seg.pt 等，自动下载）或本地 .pt / .yaml 的完整路径
    init_weights 接着之前某次 Ultralytics 训练：那次的 native/weights/best.pt
    resume      从断点继续（native/weights/last.pt）
    classes、task、epochs、img_size、batch（-1 表示自动）、device、workers、extra（原样传给训练的参数）
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

from .i18n import tr
from .protocol import capture_prints, emit, log, strip_ansi

# 下载官方权重：按发布版本依次找（新模型在新版本里）
ASSET_TAGS = ["v8.4.0", "v8.3.0", "v8.2.0", "v8.1.0", "v8.0.0"]
ASSET_URL = "https://github.com/ultralytics/assets/releases/download/{tag}/{name}"
# GitHub 连不上时的备用来源：Ultralytics 自己传到魔搭、Hugging Face 的同一批文件。
# 只收逐个和 GitHub 发布版比对过 SHA-256 的（YOLO26 全部、YOLO11 检测 / 分割 / 关键点；
# 那边的 YOLOv8 是旧版文件，不用），下完再核对一遍。
MIRROR_REPOS = {"yolo26": "Ultralytics/YOLO26", "yolo11": "Ultralytics/YOLO11"}
MIRROR_SHA256 = {
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "yolo26n-seg.pt": "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
    "yolo26n-pose.pt": "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
    "yolo26n-cls.pt": "0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26s-seg.pt": "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4",
    "yolo26s-pose.pt": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    "yolo26s-cls.pt": "816790029d5df3fef358f03c8144b96339d8824ee25577aeda8be0963e5c5f09",
    "yolo26m.pt": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "yolo26m-seg.pt": "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5",
    "yolo26m-pose.pt": "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
    "yolo26m-cls.pt": "9f6546f33a70d910e2cd6dcca5265c4617b5670b19a1f287c39e99258bade01a",
    "yolo26l.pt": "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26",
    "yolo26l-seg.pt": "636024306410afa1732692322fba57d22ea2b1c2f07613fcee131a93d7dd380c",
    "yolo26l-pose.pt": "ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf",
    "yolo26l-cls.pt": "7a3aebb7de6f5d79f0153da627a5f68bd3d7df30e648c0fdb7f9217986ee129e",
    "yolo26x.pt": "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92",
    "yolo26x-seg.pt": "92b3de0065766a17180d6219858717dc9d03cdce8a3ca9576c97fd75aabb64f3",
    "yolo26x-pose.pt": "08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d",
    "yolo26x-cls.pt": "ee88a0c71e9596cdfdbb71892725929cb4489b874d24fb581d20bffe79724386",
    "yolo11n.pt": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    "yolo11n-seg.pt": "55ed65c56c91713d23e8402371c6c49a6fd84f257f7dce452e8d70e41dcbe152",
    "yolo11n-pose.pt": "869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0",
    "yolo11s.pt": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
    "yolo11s-seg.pt": "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3",
    "yolo11s-pose.pt": "1060bda4a27012060eca246f9b2adeea22eabb045a1e58f8d229be29b7ebc2ba",
    "yolo11m.pt": "d5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95",
    "yolo11m-seg.pt": "eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf",
    "yolo11m-pose.pt": "29b17eaf3a3117cbea906090dbedf9159f7c6a49db58ec8b99ed2dfde1cf6eb2",
    "yolo11l.pt": "9ebd0e09d59811db4b1d61e2bc6730649608b1ac47f8dd01e2da6bca7c20023f",
    "yolo11l-seg.pt": "cabe90049795dfc9a370b7934d6dec7f6b9e44a20e573b0ff81b7e205512c872",
    "yolo11l-pose.pt": "61921abe1f2ed930bf28328a16b3162278cdb239a1e8280b6ac827119f13cee0",
    "yolo11x.pt": "7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24",
    "yolo11x-seg.pt": "4e53a5f5fd3ee2ae3361c62169c6bb3ed4ae251dd0e57606e230955aa52d919c",
    "yolo11x-pose.pt": "013c43543b0751b8918486ba96e01ee44a59040683a07f96cc22bcc2cb7785f8",
}
# 不允许界面「更多参数」改掉的：路径、输出位置由 Wulabel 管
RESERVED = {"data", "project", "name", "exist_ok", "resume", "model", "task", "mode"}


class _Stop(Exception):
    """界面点了停止"""


def _weights_dir() -> Path:
    th = os.environ.get("TORCH_HOME")
    root = Path(th).parent if th else Path.home() / ".cache" / "wulabel"
    d = root / "ultralytics"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _url_exists(url: str, tries: int = 2) -> bool:
    """文件在返回 True；服务器明确说没有（404 等）返回 False。
    连不上（超时、连接被重置、证书错误、服务器出错）重试后把原来的错误抛出去，不能当成「没有这个文件」"""
    err: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Wulabel"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.status < 400
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500 and e.code not in (403, 408, 429):
                return False
            err = e
        except Exception as e:
            err = e
        log(tr("连接 {url} 失败：{e}", url=url, e=err))
        if i + 1 < tries:
            time.sleep(2)
    assert err is not None
    raise err


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def _mirror_urls(name: str) -> list[str]:
    """备用下载地址：魔搭，再是 Hugging Face（设置里选了国内镜像时 HF_ENDPOINT 是镜像站）"""
    if name not in MIRROR_SHA256:
        return []
    repo = MIRROR_REPOS[name[:6]]
    hf = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return [f"https://modelscope.cn/models/{repo}/resolve/master/{name}", f"{hf}/{repo}/resolve/main/{name}"]


def _short(e: Exception) -> str:
    return str(e) or type(e).__name__


def resolve_model(model: str) -> str:
    """本地文件原样用；官方模型名（yolo11s-seg.pt）下载到训练环境目录，下过的直接用；结构文件名（yolo11s.yaml）交给 Ultralytics。
    先从 GitHub 下（设置里选了国内镜像时先走备用来源），连不上再换另一边。"""
    p = Path(model)
    if p.is_file():
        return str(p)
    if model.lower().endswith((".yaml", ".yml")):
        return model
    name = model if model.lower().endswith(".pt") else model + ".pt"
    dest = _weights_dir() / name
    if dest.exists() and dest.stat().st_size > 0:
        return str(dest)
    from .download import fetch

    errors: list[str] = []
    missing = False  # GitHub 明确说每个发布版本里都没有这个文件

    def download(url: str) -> bool:
        try:
            fetch(url, dest, name)
        except Exception as e:
            errors.append(_short(e))
            log(tr("从 {url} 下载失败：{e}", url=url, e=_short(e)))
            return False
        want = MIRROR_SHA256.get(name)
        if want and _sha256(dest) != want:
            dest.unlink(missing_ok=True)
            errors.append(tr("{name} 文件校验不一致", name=name))
            log(tr("{url} 下载的文件校验不一致，已删除", url=url))
            return False
        return True

    def github() -> bool:
        nonlocal missing
        for tag in ASSET_TAGS:
            url = ASSET_URL.format(tag=tag, name=name)
            try:
                if not _url_exists(url):
                    continue
            except Exception as e:
                # 连不上 GitHub：别的版本也是同一个服务器，不用再试
                errors.append(_short(e))
                return False
            return download(url)
        missing = True
        return False

    def mirrors() -> bool:
        return any(download(u) for u in _mirror_urls(name))

    order = [mirrors, github] if os.environ.get("HF_ENDPOINT") else [github, mirrors]
    for src in order:
        if src():
            return str(dest)
    if missing and not errors:
        raise RuntimeError(
            tr("找不到官方模型 {name}，请检查名字，或者把权重文件下载到本地后用「本地模型文件」选择", name=name)
        )
    manual = (_mirror_urls(name) or [ASSET_URL.format(tag=ASSET_TAGS[0], name=name)])[0]
    raise RuntimeError(
        tr(
            "连不上下载服务器，{name} 下载失败（{err}）。请检查网络或代理后再试；也可以用浏览器打开 {url} 下载，再在模型里选「本地模型文件」",
            name=name,
            err=errors[-1],
            url=manual,
        )
    )


def _forward_logs() -> None:
    """Ultralytics 的日志转成 Wulabel 的日志事件（不直接打到标准输出，免得混进事件流）"""

    class H(logging.Handler):
        def emit(self, record):
            try:
                msg = self.format(record).strip()
            except Exception:
                return
            msg = strip_ansi(msg)
            if msg:
                log(msg)

    lg = logging.getLogger("ultralytics")
    for h in list(lg.handlers):
        lg.removeHandler(h)
    h = H()
    h.setLevel(logging.INFO)
    lg.addHandler(h)
    lg.propagate = False


def _device(want: str):
    import torch

    if want == "cpu":
        return "cpu"
    if torch.cuda.is_available():
        return 0
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _prepare_data(cfg: dict, task: str, out: Path) -> str:
    """训练用的数据：检测/分割/关键点写一份带绝对路径的 data.yaml（没有验证集时用训练集验证）；分类用分类文件夹"""
    if task == "classify":
        root = Path(cfg["dataset"])
        if not (root / "val").exists():
            # Ultralytics 分类必须有 val：没有验证集时用训练集
            shutil.copytree(root / "train", root / "val", copy_function=_link_or_copy)
        return str(root)
    root = Path(cfg["data_yolo"]).resolve()
    splits = {s: (root / "images" / s).exists() for s in ("train", "val", "test")}
    lines = [f"path: {json.dumps(str(root))}", "train: images/train", f"val: images/{'val' if splits['val'] else 'train'}"]
    if splits["test"]:
        lines.append("test: images/test")
    src = (root / "data.yaml").read_text(encoding="utf-8").splitlines()
    keep = False
    for ln in src:
        # 关键点形状、翻转顺序、类别名原样保留
        if ln.startswith(("kpt_shape:", "flip_idx:", "nc:")):
            lines.append(ln)
        if ln.startswith("names:"):
            keep = True
        if keep:
            lines.append(ln)
    yaml = out / "data_ultralytics.yaml"
    yaml.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(yaml)


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _parse_extra(extra) -> dict:
    """「更多参数」：{key: value} 或 "key=value" 一行一个；值按 Python / YAML 习惯转成数字、布尔"""
    if isinstance(extra, dict):
        items = extra.items()
    else:
        items = []
        for ln in str(extra or "").splitlines():
            ln = ln.split("#", 1)[0].strip()
            if "=" in ln:
                k, v = ln.split("=", 1)
                items.append((k.strip(), v.strip()))
    out = {}
    for k, v in items:
        if not k or k in RESERVED:
            continue
        if isinstance(v, str):
            low = v.lower()
            if low in ("true", "false"):
                v = low == "true"
            elif low in ("none", "null"):
                v = None
            else:
                try:
                    v = int(v)
                except ValueError:
                    try:
                        v = float(v)
                    except ValueError:
                        v = v.strip("'\"")
        out[k] = v
    return out


def _metrics(trainer, task: str) -> dict:
    m = getattr(trainer, "metrics", None) or {}
    if task == "classify":
        top1 = float(m.get("metrics/accuracy_top1", 0) or 0)
        return {"map50": top1, "map": top1, "precision": top1, "recall": top1}
    # 分割、关键点也按框的指标（和内置模型、Wulabel 评估一致）
    return {
        "map50": float(m.get("metrics/mAP50(B)", 0) or 0),
        "map": float(m.get("metrics/mAP50-95(B)", 0) or 0),
        "precision": float(m.get("metrics/precision(B)", 0) or 0),
        "recall": float(m.get("metrics/recall(B)", 0) or 0),
    }


def _loss(trainer) -> float:
    """这一轮到目前的平均损失（各项损失相加）。
    Ultralytics 8.4 起 tloss 是 {"box_loss": 张量, ...} 的字典，之前是一个张量（各项损失），刚开始时是 None"""
    t = getattr(trainer, "tloss", None)

    def total(v) -> float:
        if v is None:
            return 0.0
        if isinstance(v, dict):
            return sum(total(x) for x in v.values())
        if hasattr(v, "sum"):
            return float(v.sum())
        return float(v)

    try:
        return total(t)
    except Exception:
        return 0.0


def _note_batch(trainer, state: dict) -> None:
    """记下 Ultralytics 实际用的批大小（自动批大小时 CPU 上是 16，显存不够时它自己也可能调小过）"""
    try:
        b = int(getattr(trainer, "batch_size", 0) or 0)
    except (TypeError, ValueError):
        return
    if b > 0:
        state["batch_used"] = b


def _used_batch(state: dict, batch: int) -> int:
    """这次训练实际用的批大小：优先取训练过程里记下的；没记到时按设置的，自动（≤0）按 Ultralytics 的默认 16"""
    used = int(state.get("batch_used") or 0)
    if used > 0:
        return used
    return batch if batch > 0 else 16


def _resume_takes_batch() -> bool:
    """当前这版 Ultralytics 从断点继续时是否允许改批大小（8.1 前后加的，老版本会忽略、沿用断点里的值）"""
    try:
        import inspect

        from ultralytics.engine.trainer import BaseTrainer

        src = inspect.getsource(BaseTrainer.check_resume)
    except Exception:
        return False
    return '"batch"' in src or "'batch'" in src


def _resume_args(batch: int) -> dict:
    """从断点继续的参数。设了批大小（含显存或内存不够自动调小后的）且这版 Ultralytics 允许改时一起传"""
    args = {"resume": True}
    if batch > 0 and _resume_takes_batch():
        args["batch"] = batch
    return args


def _callbacks(model, out: Path, task: str, epochs: int, state: dict) -> None:
    stop_file = out / "STOP"

    def on_pretrain_end(trainer):
        _note_batch(trainer, state)

    def on_epoch_start(trainer):
        state["iter"] = 0
        state["t_epoch"] = time.time()
        _note_batch(trainer, state)

    def on_batch_end(trainer):
        _note_batch(trainer, state)
        if stop_file.exists():
            raise _Stop()
        state["iter"] = state.get("iter", 0) + 1
        iters = len(getattr(trainer, "train_loader", []) or []) or 1
        now = time.time()
        if now - state.get("last", 0) < 0.5 and state["iter"] < iters:
            return
        state["last"] = now
        ep = int(trainer.epoch) + 1
        done = (ep - 1) * iters + state["iter"]
        elapsed = now - state["t0"]
        eta = elapsed / max(done - state.get("done0", 0), 1) * (epochs * iters - done)
        emit("progress", epoch=ep, epochs=epochs, iter=state["iter"], iters=iters, loss=round(_loss(trainer), 4), eta=int(eta))

    def on_fit_epoch_end(trainer):
        ep = int(trainer.epoch) + 1
        # 训练结束时 Ultralytics 用 best.pt 再验证一遍，也会触发这个回调：同一轮只记一次
        if ep <= state.get("metric_epoch", 0) or ep > epochs:
            return
        state["metric_epoch"] = ep
        m = _metrics(trainer, task)
        fit, best_fit = getattr(trainer, "fitness", None), getattr(trainer, "best_fitness", None)
        best = fit is not None and best_fit is not None and float(fit) >= float(best_fit)
        lr = next(iter((getattr(trainer, "lr", None) or {}).values()), 0)
        if best:
            state["best_epoch"] = ep
            state["best_map50"] = m["map50"]
        line = {"epoch": ep, "loss": round(_loss(trainer), 5), **{k: round(v, 5) for k, v in m.items()},
                "lr": float(lr or 0), "time": round(time.time() - state.get("t_epoch", time.time()), 1), "best": bool(best)}
        with open(out / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
        emit("metric", **line)

    model.add_callback("on_pretrain_routine_end", on_pretrain_end)
    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)


def _cls_names(cfg: dict, names: list[str]) -> list[str]:
    """分类：Ultralytics 的类别是文件夹名（按字母排序），换回项目类别名"""
    root = Path(cfg["dataset"])
    classes = cfg["classes"]
    folder = {}
    for s in ("train", "val", "test"):
        f = root / "annotations" / f"{s}.json"
        if f.exists():
            for it in json.loads(f.read_text(encoding="utf-8"))["images"]:
                parts = it["file"].split("/")
                if len(parts) >= 3 and "label" in it:
                    folder[parts[1]] = classes[int(it["label"])]
    return [folder.get(n, n) for n in names]


def _export(best: Path, out: Path, cfg: dict, task: str, size: int) -> dict:
    from ultralytics import YOLO

    from . import onnx_decode

    log(tr("导出 ONNX…"))
    m = YOLO(str(best))
    path = Path(m.export(format="onnx", imgsz=size, simplify=False, dynamic=False, verbose=False))
    dst = out / "model.onnx"
    shutil.move(str(path), dst)
    names = [str(m.names[i]) for i in sorted(m.names)] if isinstance(m.names, dict) else list(m.names)
    if task == "classify":
        names = _cls_names(cfg, names)
    info = onnx_decode.inspect_session(onnx_decode.session(dst, use_gpu=False))
    meta = {
        "kind": info["kind"], "task": task, "classes": names, "imgSize": size, "kptShape": info.get("kptShape"),
        "engine": "ultralytics", "model": cfg.get("model"),
    }
    (out / "model.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def run(cfg: dict) -> None:
    # Ultralytics 的进度条直接写标准输出，转成日志，免得和训练进度等事件挤在同一行
    with capture_prints():
        _run(cfg)


def _run(cfg: dict) -> None:
    # Ultralytics 不要自己 pip 装东西、不要上报使用统计；设置文件放训练环境目录
    os.environ.setdefault("YOLO_AUTOINSTALL", "False")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(_weights_dir() / "config"))
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise RuntimeError(tr("没有安装 Ultralytics 组件，请重新开始训练（会自动安装）")) from e
    try:
        from ultralytics.utils import SETTINGS

        SETTINGS.update({"sync": False, "weights_dir": str(_weights_dir())})
    except Exception:
        pass
    _forward_logs()
    import torch

    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    task = cfg["task"]
    if task == "multilabel":
        raise RuntimeError(tr("Ultralytics 的分类模型不支持多标签分类，请选内置模型"))
    epochs = int(cfg.get("epochs", 100))
    size = max(32, round(int(cfg.get("img_size", 640)) / 32) * 32)
    native = out / "native"
    last = native / "weights" / "last.pt"
    resume = bool(cfg.get("resume")) and last.exists()
    data = _prepare_data(cfg, task, out)
    extra = _parse_extra(cfg.get("extra"))
    state = {"t0": time.time()}

    while True:
        batch = int(cfg.get("batch", 16))
        if resume:
            weights = str(last)
        else:
            weights = cfg.get("init_weights") or resolve_model(str(cfg["model"]))
        log(tr("模型：{w}", w=weights))
        model = YOLO(weights, task=task)
        if getattr(model, "task", task) != task:
            raise RuntimeError(tr("这个模型是「{m}」任务，和项目的任务类型不一致", m=model.task))
        _callbacks(model, out, task, epochs, state)
        args = {
            "data": data, "epochs": epochs, "imgsz": size, "batch": batch if batch > 0 else -1, "device": _device(cfg.get("device", "auto")),
            "workers": int(cfg.get("workers", 0 if os.name == "nt" else 2)), "project": str(out), "name": "native",
            "exist_ok": True, "plots": False, "verbose": False, "seed": int(cfg.get("seed", 0)),
        }
        args.update(extra)
        stopped = False
        state.pop("batch_used", None)
        try:
            if resume:
                model.train(**_resume_args(batch))
            else:
                model.train(**args)
        except _Stop:
            stopped = True
            log(tr("已停止训练"))
        except Exception as e:  # noqa: BLE001
            from .train import free_memory, is_oom

            # 自动批大小（0）时按实际用的减半，不然 CPU 上用 16 爆内存也不会调
            used = _used_batch(state, batch)
            if is_oom(e) and used > 1 and not (out / "STOP").exists():
                del model
                free_memory()
                new = max(1, used // 2)
                cfg["batch"] = new
                if resume and _resume_takes_batch():
                    # 从断点继续时调小批大小接着训，不丢已经训好的轮次
                    log(tr("显存或内存不够，批大小从 {batch} 自动调到 {new}，接着上次的进度继续训练", batch=used, new=new))
                    emit("batch", batch=new, was=used, resumed=True)
                    continue
                log(tr("显存不够，批大小从 {batch} 自动调到 {new}，从头重新训练", batch=used, new=new))
                emit("batch", batch=new, was=used)
                resume = False
                shutil.rmtree(native, ignore_errors=True)
                (out / "metrics.jsonl").unlink(missing_ok=True)
                continue
            raise
        break

    best = native / "weights" / "best.pt"
    if not best.exists():
        best = last
    if not best.exists():
        if stopped:
            emit("done", stopped=True, bestMap50=None, bestEpoch=None)
            return
        raise RuntimeError(tr("训练没有产出模型"))
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    meta = _export(best, out, cfg, task, size)

    # 用 Wulabel 自己的评估：和内置模型同一套指标、错例和推荐阈值
    from . import evaluate

    try:
        evaluate.run({"dataset": cfg["dataset"], "out": str(out), "weights": str(out / "model.onnx"), "classes": cfg["classes"],
                      "quiet": True})
        ev_path = out / "eval.json"
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        ev.pop("reevaluated", None)
        ev["bestEpoch"] = state.get("best_epoch")
        ev_path.write_text(json.dumps(ev, ensure_ascii=False), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        log(tr("评估没有完成：{e}", e=e))
    emit("done", stopped=stopped, bestMap50=state.get("best_map50"), bestEpoch=state.get("best_epoch"), classes=meta["classes"])
