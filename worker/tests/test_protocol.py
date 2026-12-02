"""protocol.emit：事件字段里有 kind（onnx-info 返回的模型格式）时不能和参数撞名。
运行：python -m unittest discover -s worker/tests
"""

import io
import json
import unittest
from contextlib import redirect_stdout

from xlabel_worker.protocol import emit


class EmitTest(unittest.TestCase):
    def test_field_named_kind(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            emit("onnx", **{"kind": "yolov8", "task": "detect", "classes": ["a"]})
        ev = json.loads(buf.getvalue())
        self.assertEqual(ev["type"], "onnx")
        self.assertEqual(ev["kind"], "yolov8")
        self.assertEqual(ev["classes"], ["a"])


if __name__ == "__main__":
    unittest.main()
