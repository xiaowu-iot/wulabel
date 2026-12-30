import contextlib
import io
import json
import re
import sys
import threading

_lock = threading.Lock()
# 接管标准输出期间事件写到这里；None 表示直接写 sys.stdout
_out = None
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def emit(kind: str, /, **fields) -> None:
    """输出一行 JSON 事件给桌面端。kind 只能按位置传：fields 里也可以有叫 kind 的字段（比如 onnx-info 的模型格式）"""
    line = json.dumps({"type": kind, **fields}, ensure_ascii=False)
    with _lock:
        out = _out or sys.stdout
        out.write(line + "\n")
        out.flush()


def log(msg: str) -> None:
    emit("log", msg=msg)


def warn(code: str, msg: str, detail: str | None = None) -> None:
    """要醒目提示的问题：同时写进日志，界面显示成黄色提示条（桌面端记进训练记录，刷新后还在）。
    code 区分是哪种：no_pretrained 没加载到预训练权重，zero_metric 主指标一直是 0。
    detail：具体怎么办（如手动下载地址），界面显示在提示条里，代替通用的说明"""
    log(msg)
    if detail:
        log(detail)
        emit("warn", code=code, msg=msg, detail=detail)
    else:
        emit("warn", code=code, msg=msg)


def strip_ansi(s: str) -> str:
    """去掉终端控制字符：颜色、清行（\\x1b[K）等"""
    return _ANSI.sub("", s)


class _PrintsToLog(io.TextIOBase):
    """第三方库直接写标准输出的文字转成日志事件。进度条用 \\r 反复刷新、不换行，只留换行前的最后一次"""

    def __init__(self, real):
        self._real = real
        self._buf = ""
        self._buf_lock = threading.Lock()

    encoding = "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._real.fileno()

    def write(self, s: str) -> int:
        with self._buf_lock:
            *lines, rest = (self._buf + s).split("\n")
            # 没换行的部分只留最后一次刷新的内容，免得一直变长；末尾的 \r 可能是 \r\n 的前一半，先留着
            i = rest.rfind("\r", 0, len(rest) - 1)
            self._buf = rest[i + 1 :]
        for ln in lines:
            self._log(ln)
        return len(s)

    def finish(self) -> None:
        """最后没换行的一行也记下来"""
        with self._buf_lock:
            rest, self._buf = self._buf, ""
        self._log(rest)

    @staticmethod
    def _log(ln: str) -> None:
        ln = strip_ansi(ln.rstrip("\r").rsplit("\r", 1)[-1]).rstrip()
        if ln:
            log(ln)


@contextlib.contextmanager
def capture_prints():
    """期间第三方库往标准输出打的东西都转成日志事件，不会和事件挤在同一行（挤在一行桌面端解析不了，进度就丢了）"""
    global _out
    real = sys.stdout
    prev, _out = _out, _out or real
    sys.stdout = sink = _PrintsToLog(real)
    try:
        yield
    finally:
        sys.stdout = real
        sink.finish()
        _out = prev
