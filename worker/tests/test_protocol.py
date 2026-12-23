"""protocol.emit：事件字段里有 kind（onnx-info 返回的模型格式）时不能和参数撞名。
运行：python -m unittest discover -s worker/tests
"""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout

from xlabel_worker.protocol import capture_prints, emit


class EmitTest(unittest.TestCase):
    def test_field_named_kind(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            emit("onnx", **{"kind": "yolov8", "task": "detect", "classes": ["a"]})
        ev = json.loads(buf.getvalue())
        self.assertEqual(ev["type"], "onnx")
        self.assertEqual(ev["kind"], "yolov8")
        self.assertEqual(ev["classes"], ["a"])

    def _run(self, fn):
        buf = io.StringIO()
        with redirect_stdout(buf):
            with capture_prints():
                fn()
        # 每一行都必须是完整的事件，桌面端才解析得了
        return [json.loads(ln) for ln in buf.getvalue().splitlines()]

    def test_progress_bar_does_not_break_events(self):
        """进度条不换行地反复刷新，中间夹着训练进度事件：事件单独成行，进度条只留最后一次"""

        def bar():
            for i in range(3):
                sys.stdout.write(f"\r\033[K\033[34m91/100\033[0m 6.36G: {i * 50}% ━━ {i}/2")
                emit("progress", epoch=91, iter=i)
            sys.stdout.write("\n")

        ev = self._run(bar)
        self.assertEqual([e["iter"] for e in ev if e["type"] == "progress"], [0, 1, 2])
        self.assertEqual([e["msg"] for e in ev if e["type"] == "log"], ["91/100 6.36G: 100% ━━ 2/2"])

    def test_plain_prints(self):
        """普通输出按行转成日志；Windows 换行拆成两次写、最后一行没换行也不丢"""

        def out():
            print("第一行")
            sys.stdout.write("第二行\r")
            sys.stdout.write("\n\n没换行")

        self.assertEqual([e["msg"] for e in self._run(out)], ["第一行", "第二行", "没换行"])

    def test_restored_after_error(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(ValueError):
                with capture_prints():
                    raise ValueError
            self.assertIs(sys.stdout, buf)
            emit("done")
        self.assertEqual(json.loads(buf.getvalue()), {"type": "done"})


if __name__ == "__main__":
    unittest.main()
