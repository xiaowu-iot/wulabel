"""Wulabel 启动的每个 Python 进程开头都会执行这里（worker 目录在 PYTHONPATH 上，子进程也继承）。

Windows 上先加载训练环境里带的新版 VC++ 运行库，见 xlabel_worker/vcrt.py。
环境里原本有自己的 sitecustomize 时，接着执行它。
"""

import os
import sys

if sys.platform == "win32":
    try:
        from xlabel_worker import vcrt

        vcrt.preload()
    except Exception:
        pass


def _chain() -> None:
    import importlib.machinery
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)


try:
    _chain()
except Exception:
    pass
