"""推理服务包的 HTTP 接口：/predict 三种传图方式（原始字节、JSON base64、表单 multipart 的 image / file 字段），
没带 conf 时用配置的 alert.min_score（配错了用 0.4），跨域（CORS）头和预检只给 /predict、/health。

用假的检测器（不需要模型）。运行：python -m unittest discover -s worker/tests
"""

import base64
import collections
import importlib.util
import json
import threading
import unittest
import urllib.error
import urllib.request
import uuid
from http.server import ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

SERVICE = Path(__file__).resolve().parents[1] / "service" / "service.py"


def load_service():
    spec = importlib.util.spec_from_file_location("wulabel_service_api", SERVICE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeDet:
    """什么图都认出一个「扇叶损坏」，记下每次用的阈值"""

    task = "detect"
    classes = ["扇叶损坏"]

    def __init__(self):
        self.scores = []

    def detect(self, bgr, min_score=0.05):
        self.scores.append(min_score)
        h, w = bgr.shape[:2]
        return [{"label": "扇叶损坏", "score": 0.9, "box": [1, 1, w / 2, h / 2]}]


def jpg_bytes():
    ok, buf = cv2.imencode(".jpg", np.full((60, 80, 3), (0, 0, 220), np.uint8))
    return buf.tobytes()


def multipart(field: str, data: bytes):
    b = uuid.uuid4().hex
    body = (
        f'--{b}\r\nContent-Disposition: form-data; name="note"\r\n\r\nhello\r\n'
        f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="测试.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
    ).encode("utf-8") + data + f"\r\n--{b}--\r\n".encode()
    return body, f"multipart/form-data; boundary={b}"


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.svc = load_service()

    def setUp(self):
        self.det = FakeDet()
        handler = self.svc.make_handler(self.det, [], collections.deque(), None, 0.7)
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def call(self, path, body=None, ctype=None, method=None):
        req = urllib.request.Request(self.base + path, data=body, method=method)
        if ctype:
            req.add_header("Content-Type", ctype)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def test_predict_ways(self):
        img = jpg_bytes()
        # 原始字节、JSON base64、表单 image 字段、表单 file 字段
        ways = [
            (img, "image/jpeg"),
            (json.dumps({"image": base64.b64encode(img).decode()}).encode(), "application/json"),
            multipart("image", img),
            multipart("file", img),
        ]
        for body, ctype in ways:
            code, headers, data = self.call("/predict", body, ctype)
            self.assertEqual(code, 200, (ctype, data))
            res = json.loads(data)
            self.assertEqual((res["width"], res["height"]), (80, 60))
            self.assertEqual(res["detections"][0]["label"], "扇叶损坏")
            self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")

    def test_default_conf(self):
        img = jpg_bytes()
        self.call("/predict", img, "image/jpeg")
        self.call("/predict?conf=0.3", img, "image/jpeg")
        # 没带 conf 用配置的 alert.min_score（这里传进来的 0.7），带了用带的
        self.assertEqual(self.det.scores, [0.7, 0.3])
        code, _, _ = self.call("/predict?conf=abc", img, "image/jpeg")
        self.assertEqual(code, 400)

    def test_bad_form(self):
        body, ctype = multipart("photo", jpg_bytes())
        code, headers, data = self.call("/predict", body, ctype)
        self.assertEqual(code, 400)
        self.assertIn("error", json.loads(data))
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")
        code, _, _ = self.call("/predict", b"", "image/jpeg")
        self.assertEqual(code, 400)

    def test_cors(self):
        code, headers, _ = self.call("/predict", method="OPTIONS")
        self.assertEqual(code, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")
        self.assertIn("POST", headers.get("Access-Control-Allow-Methods", ""))
        self.assertIn("Content-Type", headers.get("Access-Control-Allow-Headers", ""))
        code, headers, data = self.call("/health")
        self.assertEqual(code, 200)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")
        self.assertEqual(json.loads(data)["classes"], ["扇叶损坏"])

    def test_no_cors_for_alerts(self):
        # 告警记录、截图、回流图片不允许别的网页跨域读
        code, headers, data = self.call("/alerts")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(data), [])
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        for path in ["/alerts/x.jpg", "/reflux/x.jpg", "/nothing"]:
            code, headers, _ = self.call(path)
            self.assertEqual(code, 404, path)
            self.assertNotIn("Access-Control-Allow-Origin", headers, path)
        code, headers, _ = self.call("/alerts", method="OPTIONS")
        self.assertEqual(code, 404)
        self.assertNotIn("Access-Control-Allow-Origin", headers)
        self.assertNotIn("Access-Control-Allow-Methods", headers)
        code, headers, _ = self.call("/health", method="OPTIONS")
        self.assertEqual(code, 204)
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")

    def test_alert_min_score(self):
        # 没写、null、空字符串、乱写、超出 0~1 都用 0.4，不让服务起不来
        f = self.svc.alert_min_score
        self.assertEqual(f({"alert": {"min_score": 0.6}}), 0.6)
        self.assertEqual(f({"alert": {"min_score": "0.3"}}), 0.3)
        for cfg in [{}, {"alert": None}, {"alert": {}}, {"alert": {"min_score": None}}, {"alert": {"min_score": ""}},
                    {"alert": {"min_score": "abc"}}, {"alert": {"min_score": [1]}}, {"alert": {"min_score": 5}}, {"alert": "x"}]:
            self.assertEqual(f(cfg), 0.4, cfg)


if __name__ == "__main__":
    unittest.main()
