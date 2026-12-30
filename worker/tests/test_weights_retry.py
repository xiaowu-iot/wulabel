"""YOLOX 预训练权重：缓存损坏时重下、GitHub 连不上换 Hugging Face、核对 SHA-256、都失败时给出手动下载办法。

不联网：用假的下载函数代替真正的下载。
运行：python -m unittest discover -s worker/tests
"""

import hashlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from xlabel_worker import yolox_det

NAME = "yolox_nano.pth"


class WeightsTest(unittest.TestCase):
    def setUp(self):
        self.net = yolox_det.build_net("yolox_nano", 2)
        buf = io.BytesIO()
        torch.save({"model": self.net.state_dict()}, buf)
        self.good = buf.getvalue()
        self.sha = mock.patch.dict(yolox_det.WEIGHT_SHA256, {NAME: hashlib.sha256(self.good).hexdigest()})
        self.sha.start()
        self.tmp = tempfile.TemporaryDirectory()
        self.old_dir = torch.hub.get_dir()
        torch.hub.set_dir(self.tmp.name)
        self.cached = Path(self.tmp.name) / "checkpoints" / NAME
        self.env = mock.patch.dict(os.environ)
        self.env.start()
        os.environ.pop("HF_ENDPOINT", None)
        self.calls: list[str] = []

    def tearDown(self):
        self.env.stop()
        torch.hub.set_dir(self.old_dir)
        self.tmp.cleanup()
        self.sha.stop()

    def fetch_with(self, *results):
        """依次返回：bytes 写进文件；异常就抛出"""
        results = list(results)

        def fake(url, dest, name=None):
            self.calls.append(url)
            r = results.pop(0)
            if isinstance(r, Exception):
                raise r
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(r)
            return Path(dest)

        return fake

    def load(self, fake):
        with mock.patch.object(yolox_det, "fetch", fake), mock.patch.object(yolox_det, "log"), mock.patch.object(
            yolox_det, "warn"
        ) as w:
            ok = yolox_det.load_pretrained(self.net, "yolox_nano")
        return ok, w

    def test_cached_file_used(self):
        self.cached.parent.mkdir(parents=True)
        self.cached.write_bytes(self.good)
        ok, _ = self.load(self.fetch_with())
        self.assertTrue(ok)
        self.assertEqual(self.calls, [])

    def test_corrupt_cache_is_redownloaded(self):
        self.cached.parent.mkdir(parents=True)
        self.cached.write_bytes(b"half a file")
        ok, _ = self.load(self.fetch_with(self.good))
        self.assertTrue(ok)
        self.assertEqual(len(self.calls), 1)
        self.assertIn("github.com", self.calls[0])
        self.assertEqual(self.cached.read_bytes(), self.good)

    def test_github_down_uses_mirror(self):
        ok, _ = self.load(self.fetch_with(OSError("network unreachable"), self.good))
        self.assertTrue(ok)
        self.assertIn("github.com", self.calls[0])
        self.assertEqual(self.calls[1], "https://huggingface.co/kadirnar/yolox_nano-v0.1.1/resolve/main/yolox_nano.pth")

    def test_hf_endpoint_mirror_first(self):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com/"
        ok, _ = self.load(self.fetch_with(self.good))
        self.assertTrue(ok)
        self.assertEqual(self.calls, ["https://hf-mirror.com/kadirnar/yolox_nano-v0.1.1/resolve/main/yolox_nano.pth"])

    def test_hash_mismatch_tries_next(self):
        ok, _ = self.load(self.fetch_with(b"not the real weights", self.good))
        self.assertTrue(ok)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.cached.read_bytes(), self.good)

    def test_all_fail_gives_manual_download(self):
        ok, w = self.load(self.fetch_with(OSError("network unreachable"), OSError("network unreachable")))
        self.assertFalse(ok)
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(self.cached.exists())
        w.assert_called_once()
        code, _msg, detail = w.call_args[0]
        self.assertEqual(code, "no_pretrained")
        self.assertIn(self.calls[0], detail)
        self.assertIn(self.calls[1], detail)
        self.assertIn(str(self.cached.parent), detail)

    def test_official_hashes_complete(self):
        self.sha.stop()
        try:
            self.assertEqual(set(yolox_det.WEIGHT_SHA256), {s["file"] for s in yolox_det.SPECS.values()})
        finally:
            self.sha.start()


if __name__ == "__main__":
    unittest.main()
