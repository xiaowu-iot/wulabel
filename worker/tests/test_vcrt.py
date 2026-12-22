"""Windows 上 VC++ 运行库太旧：训练环境带的新版先加载；环境检查崩溃时也能知道是哪个组件、给出处理办法。

运行：python -m unittest discover -s worker/tests
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from xlabel_worker import envcheck, vcrt

WORKER = Path(__file__).resolve().parents[1]


def touch(d: Path, *names: str) -> None:
    for n in names:
        (d / n).write_bytes(b"")


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.env = root / "env"
        self.sys32 = root / "System32"
        self.env.mkdir()
        self.sys32.mkdir()
        touch(self.env, *vcrt.MSVCP, *vcrt.EXTRA)

    def tearDown(self):
        self.tmp.cleanup()

    def plan(self, mine, system):
        vers = {str(self.env / "msvcp140.dll"): mine, str(self.sys32 / "msvcp140.dll"): system}
        with mock.patch.object(vcrt, "file_version", lambda p: vers.get(str(p))):
            return vcrt.plan(str(self.env), str(self.sys32))

    def test_no_bundled(self):
        self.assertEqual(vcrt.plan(None, str(self.sys32)), [])

    def test_system_older(self):
        touch(self.sys32, "msvcp140.dll")
        got = self.plan((14, 44, 35211, 0), (14, 34, 31931, 0))
        self.assertEqual(got[0], "msvcp140.dll")
        self.assertEqual(set(got), set(vcrt.MSVCP + vcrt.EXTRA))

    def test_system_missing(self):
        self.assertEqual(len(self.plan((14, 44, 35211, 0), None)), len(vcrt.MSVCP + vcrt.EXTRA))

    def test_system_newer_or_same(self):
        touch(self.sys32, "msvcp140.dll", "vcruntime140_threads.dll")
        self.assertEqual(self.plan((14, 44, 35211, 0), (14, 50, 1, 0)), [])
        self.assertEqual(self.plan((14, 44, 35211, 0), (14, 44, 35211, 0)), [])

    def test_only_threads_missing(self):
        # 系统的 msvcp140 够新，但没有新版 PyTorch 要的 vcruntime140_threads.dll
        touch(self.sys32, "msvcp140.dll")
        self.assertEqual(self.plan((14, 44, 35211, 0), (14, 44, 35211, 0)), ["vcruntime140_threads.dll"])

    def test_only_present_files(self):
        (self.env / "concrt140.dll").unlink()
        self.assertNotIn("concrt140.dll", self.plan((14, 44, 35211, 0), None))


class BundledDirTest(unittest.TestCase):
    def test_prefix_or_scripts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.object(vcrt.sys, "prefix", tmp):
                self.assertIsNone(vcrt.bundled_dir())
                (root / "Scripts").mkdir()
                touch(root / "Scripts", "msvcp140.dll")
                self.assertEqual(vcrt.bundled_dir(), str(root / "Scripts"))
                touch(root, "msvcp140.dll")
                self.assertEqual(vcrt.bundled_dir(), tmp)


class PreloadTest(unittest.TestCase):
    def test_once(self):
        state = {"done": False, "loaded": []}
        with mock.patch.object(vcrt, "_state", state), mock.patch.object(vcrt, "plan", return_value=[]) as plan:
            vcrt.preload()
            vcrt.preload()
        self.assertTrue(state["done"])
        self.assertLessEqual(plan.call_count, 1)

    def test_not_windows(self):
        state = {"done": False, "loaded": []}
        with mock.patch.object(vcrt, "_state", state), mock.patch.object(vcrt.sys, "platform", "linux"):
            self.assertEqual(vcrt.preload(), [])

    @unittest.skipUnless(sys.platform == "win32", "Windows")
    def test_file_version(self):
        v = vcrt.file_version(os.path.join(vcrt.system_dir(), "kernel32.dll"))
        self.assertIsInstance(v, tuple)
        self.assertGreaterEqual(v[0], 6)
        self.assertIsNone(vcrt.file_version(os.path.join(vcrt.system_dir(), "no-such.dll")))


class EnvCheckTest(unittest.TestCase):
    def test_dll_load_failed_hint(self):
        err = "DLL load failed while importing _C: 找不到指定的模块。"
        with mock.patch.object(envcheck.sys, "platform", "win32"), mock.patch.object(vcrt, "bundled_dir", return_value=None):
            got = envcheck._explain(err, {})
        self.assertIn(envcheck.tr("可能是电脑上的 VC++ 运行库太旧，请重新安装训练环境（会带上新版运行库）后再试"), got)
        self.assertIn("_C", got)
        with mock.patch.object(envcheck.sys, "platform", "win32"), mock.patch.object(vcrt, "bundled_dir", return_value="x"):
            self.assertIn(envcheck.VC_REDIST, envcheck._explain(err, {}))
        # 其他系统、其他报错原样返回
        with mock.patch.object(envcheck.sys, "platform", "linux"):
            self.assertEqual(envcheck._explain(err, {}), err)
        self.assertEqual(envcheck._explain("boom", {}), "boom")

    def test_reports_progress(self):
        out = StringIO()
        with redirect_stdout(out):
            envcheck.run()
        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(lines[-1]["type"], "env")
        checked = [v["module"] for v in lines if v["type"] == "checking"]
        self.assertEqual(checked, ["torch", "numpy", "PIL", "onnx", "onnxruntime", "cv2"])
        if sys.platform == "win32":
            self.assertEqual(lines[0]["type"], "sys")
            self.assertIn("msvcp140", lines[-1]["vcRuntime"])


class SiteCustomizeTest(unittest.TestCase):
    def test_chains_other_sitecustomize(self):
        # 环境里原本的 sitecustomize 不能被挡掉
        with tempfile.TemporaryDirectory() as tmp:
            mark = Path(tmp) / "mark.txt"
            (Path(tmp) / "sitecustomize.py").write_text(f"open({str(mark)!r}, 'w').write('ok')\n", encoding="utf-8")
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(WORKER), tmp])}
            r = subprocess.run([sys.executable, "-c", "import sys; print(sys.modules['sitecustomize'].__file__)"], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(Path(r.stdout.strip()).resolve(), (WORKER / "sitecustomize.py").resolve())
            self.assertEqual(mark.read_text(), "ok")


if __name__ == "__main__":
    unittest.main()
