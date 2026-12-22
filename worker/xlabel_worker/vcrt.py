"""Windows：系统里的 VC++ 运行库（msvcp140.dll 等）太旧时，先加载训练环境里带的新版。

系统的 msvcp140.dll 是 14.34 这类旧版本时，onnxruntime 一导入整个进程就崩溃（0xC0000005，
什么报错都留不下）；新版 PyTorch 还要用到旧运行库里没有的 vcruntime140_threads.dll。
训练环境装了 msvc-runtime 包（DLL 放在环境根目录），这里在导入任何第三方库之前按完整路径
先把它们加载进来，之后各个库按名字找这些 DLL 时用的就是已加载的这一份。
系统的版本更新（或一样新）时不加载，用系统的。

worker 目录下的 sitecustomize.py 会在每个 Python 进程启动时调用 preload()
（PYTHONPATH 指向 worker 目录，训练时 DataLoader 的子进程也一样），命令行入口里也会再调一次。
这里只能用标准库。
"""

from __future__ import annotations

import os
import sys

# msvcp140.dll 放第一个：后面几个都依赖它
MSVCP = ("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll")
EXTRA = ("vcomp140.dll", "concrt140.dll", "vcruntime140_threads.dll")

_state: dict = {"done": False, "loaded": []}
_handles: list = []


def file_version(path: str) -> tuple[int, int, int, int] | None:
    """DLL 的文件版本（如 (14, 44, 35112, 1)），文件不在或读不到时返回 None"""
    if sys.platform != "win32" or not os.path.isfile(path):
        return None
    try:
        import ctypes
        from ctypes import wintypes

        ver = ctypes.WinDLL("version")
        size = ver.GetFileVersionInfoSizeW(path, None)
        if not size:
            return None
        buf = ctypes.create_string_buffer(size)
        if not ver.GetFileVersionInfoW(path, 0, size, buf):
            return None
        ptr = ctypes.c_void_p()
        n = wintypes.UINT()
        if not ver.VerQueryValueW(buf, "\\", ctypes.byref(ptr), ctypes.byref(n)) or n.value < 16:
            return None
        # VS_FIXEDFILEINFO：签名、结构版本、FileVersionMS、FileVersionLS
        ms, ls = ctypes.cast(ptr, ctypes.POINTER(wintypes.DWORD * 4)).contents[2:4]
        return (ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF)
    except Exception:
        return None


def system_dir() -> str:
    return os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32")


def bundled_dir() -> str | None:
    """训练环境里 msvc-runtime 包放 DLL 的目录（环境根目录，或 Scripts）"""
    for d in (sys.prefix, os.path.join(sys.prefix, "Scripts")):
        if os.path.isfile(os.path.join(d, "msvcp140.dll")):
            return d
    return None


def plan(bundled: str | None, system: str) -> list[str]:
    """要从训练环境加载的 DLL（文件名）：带的比系统的新就全加载，否则只补系统里没有的线程库"""
    if not bundled:
        return []
    have = [f for f in MSVCP + EXTRA if os.path.isfile(os.path.join(bundled, f))]
    mine = file_version(os.path.join(bundled, "msvcp140.dll"))
    sys_ver = file_version(os.path.join(system, "msvcp140.dll"))
    if mine and (sys_ver is None or mine > sys_ver):
        return have
    return [f for f in have if f == "vcruntime140_threads.dll" and not os.path.isfile(os.path.join(system, f))]


def preload() -> list[str]:
    """导入第三方库之前调用；只做一次。返回加载了的 DLL"""
    if _state["done"]:
        return _state["loaded"]
    _state["done"] = True
    if sys.platform != "win32":
        return []
    try:
        import ctypes

        d = bundled_dir()
        for f in plan(d, system_dir()):
            try:
                _handles.append(ctypes.WinDLL(os.path.join(d, f)))
                _state["loaded"].append(f)
            except OSError:
                pass
    except Exception:
        pass
    return _state["loaded"]


def _fmt(v: tuple | None) -> str | None:
    return ".".join(map(str, v)) if v else None


def report() -> dict:
    """环境检查里带上的运行库版本，排查用"""
    sysd = system_dir()
    d = bundled_dir()
    return {
        "msvcp140": _fmt(file_version(os.path.join(sysd, "msvcp140.dll"))),
        "vcruntime140": _fmt(file_version(os.path.join(sysd, "vcruntime140.dll"))),
        "bundled": _fmt(file_version(os.path.join(d, "msvcp140.dll"))) if d else None,
        "preloaded": len(_state["loaded"]) > 0,
    }
