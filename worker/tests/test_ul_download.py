"""Ultralytics 官方权重下载：连不上 GitHub 时不能说「找不到官方模型」，要换备用来源或说清是网络问题。

不联网：用假的 urlopen、fetch 代替。
运行：python -m unittest discover -s worker/tests
"""

import hashlib
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

from xlabel_worker import download, ul_train

GOOD = b"weights"


class _Resp:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _not_found(req, timeout=None):
    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)


def _unreachable(req, timeout=None):
    raise urllib.error.URLError(ConnectionResetError(10054, "connection reset"))


class UlDownloadTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        env = {k: v for k, v in os.environ.items() if k != "HF_ENDPOINT"}
        env["TORCH_HOME"] = str(Path(self.tmp.name) / "torch")
        self.patches = [
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(ul_train.time, "sleep", lambda s: None),
            mock.patch.object(ul_train, "log", lambda *a, **k: None),
            mock.patch.dict(ul_train.MIRROR_SHA256, {"yolo26s.pt": hashlib.sha256(GOOD).hexdigest()}),
        ]
        for p in self.patches:
            p.start()
        self.fetched = []

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()
        self.tmp.cleanup()

    def fake_fetch(self, data=GOOD, fail_hosts=()):
        def fetch(url, dest, name=None):
            self.fetched.append(url)
            if any(h in url for h in fail_hosts):
                raise ConnectionError("timed out")
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(data)
            return Path(dest)

        return mock.patch.object(download, "fetch", fetch)

    def test_github_unreachable_uses_mirror(self):
        with mock.patch.object(ul_train.urllib.request, "urlopen", side_effect=_unreachable) as op, self.fake_fetch():
            out = ul_train.resolve_model("yolo26s.pt")
        self.assertEqual(Path(out).read_bytes(), GOOD)
        self.assertEqual(op.call_count, 2)  # 重试一次就换来源，不把每个版本都试一遍
        self.assertEqual(len(self.fetched), 1)
        self.assertIn("modelscope.cn/models/Ultralytics/YOLO26/resolve/master/yolo26s.pt", self.fetched[0])

    def test_china_mirror_setting_tries_mirror_first(self):
        with mock.patch.dict(os.environ, {"HF_ENDPOINT": "https://hf-mirror.com"}), mock.patch.object(
            ul_train.urllib.request, "urlopen", side_effect=AssertionError("不该先连 GitHub")
        ), self.fake_fetch(fail_hosts=("modelscope.cn",)):
            out = ul_train.resolve_model("yolo26s")
        self.assertTrue(out.endswith("yolo26s.pt"))
        self.assertEqual(self.fetched[-1], "https://hf-mirror.com/Ultralytics/YOLO26/resolve/main/yolo26s.pt")

    def test_unreachable_without_mirror_says_network(self):
        with mock.patch.object(ul_train.urllib.request, "urlopen", side_effect=_unreachable), self.fake_fetch():
            with self.assertRaises(RuntimeError) as cm:
                ul_train.resolve_model("yolov8s.pt")
        msg = str(cm.exception)
        self.assertIn("连不上下载服务器", msg)
        self.assertNotIn("检查名字", msg)
        self.assertIn("github.com/ultralytics/assets/releases/download/v8.4.0/yolov8s.pt", msg)
        self.assertEqual(self.fetched, [])

    def test_really_missing_says_not_found(self):
        with mock.patch.object(ul_train.urllib.request, "urlopen", side_effect=_not_found) as op, self.fake_fetch():
            with self.assertRaises(RuntimeError) as cm:
                ul_train.resolve_model("yolo99z.pt")
        self.assertIn("找不到官方模型 yolo99z.pt", str(cm.exception))
        self.assertEqual(op.call_count, len(ul_train.ASSET_TAGS))  # 404 不重试

    def test_bad_mirror_file_is_deleted(self):
        with mock.patch.object(ul_train.urllib.request, "urlopen", side_effect=_unreachable), self.fake_fetch(data=b"html page"):
            with self.assertRaises(RuntimeError) as cm:
                ul_train.resolve_model("yolo26s.pt")
        self.assertIn("连不上下载服务器", str(cm.exception))
        self.assertEqual(len(self.fetched), 2)  # 魔搭、Hugging Face 都试了
        self.assertFalse(list(Path(self.tmp.name).rglob("yolo26s.pt")))

    def test_github_ok(self):
        with mock.patch.object(ul_train.urllib.request, "urlopen", return_value=_Resp()), self.fake_fetch():
            ul_train.resolve_model("yolo26s.pt")
        self.assertEqual(self.fetched, ["https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s.pt"])


if __name__ == "__main__":
    unittest.main()
