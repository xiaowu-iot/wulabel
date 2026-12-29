import platform
import sys

from . import vcrt
from .i18n import tr
from .protocol import emit

VC_REDIST = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def runtime_hint() -> str:
    """Windows 上 VC++ 运行库太旧（DLL 加载失败、进程崩溃）时的说明"""
    if vcrt.bundled_dir() is None:
        return tr("可能是电脑上的 VC++ 运行库太旧，请重新安装训练环境（会带上新版运行库）后再试")
    return tr("可能是电脑上的 VC++ 运行库太旧，请安装最新的 VC++ 运行库 x64（{url}）后重启电脑再试", url=VC_REDIST)


def _explain(err: str, info: dict) -> str:
    """把常见的显卡报错换成看得懂的说明，原文附在后面"""
    if "no kernel image" in err.lower():
        # 新显卡（RTX 50 系列等，算力 10.x / 12.x）要 CUDA 12.8 以上的 PyTorch；
        # 老显卡（GTX 10 系列、MX 系列等，算力 7.5 以下）CUDA 12.8 起的 PyTorch 不再支持，要用 CUDA 12.6
        try:
            parts = str(info.get("cap", "")).split(".")
            cap = (int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)
        except ValueError:
            cap = None
        name = str(info.get("device", ""))
        if (cap and cap[0] >= 10) or "RTX 50" in name:
            hint = tr("这张显卡需要 CUDA 12.8 版的 PyTorch，请改选后重新安装")
        elif cap and cap < (5, 0):
            hint = tr("这张显卡太老，现在的 PyTorch 已经用不了它，请改选 CPU 版后重新安装")
        elif cap and cap < (7, 5):
            hint = tr("这张显卡比较老，要用 CUDA 12.6 版的 PyTorch，请改选 CUDA 12.6 后重新安装")
        else:
            hint = tr("显卡和装的 PyTorch 版本不匹配，请换一个 CUDA 版本重新安装")
        first = err.strip().splitlines()[0] if err.strip() else err
        return f"{hint}（{first}）"
    if sys.platform == "win32" and "dll load failed" in err.lower():
        first = err.strip().splitlines()[0]
        return f"{runtime_hint()}（{first}）"
    return err


def checking(module: str) -> None:
    """先报正在检查哪个组件：导入时整个进程崩溃（拿不到报错）也能知道是哪个"""
    emit("checking", module=module)


def run() -> None:
    vcrt.preload()
    info = {"python": sys.version.split()[0], "platform": platform.platform()}
    if sys.platform == "win32":
        info["vcRuntime"] = vcrt.report()
        # 先单独报一次：后面导入时崩溃，桌面端也能把运行库版本写进报错
        emit("sys", vcRuntime=info["vcRuntime"])
    try:
        checking("torch")
        import torch
        import torchvision

        info["torch"] = torch.__version__
        info["torchvision"] = torchvision.__version__
        info["cuda"] = torch.cuda.is_available()
        info["cudaVersion"] = torch.version.cuda
        if info["cuda"]:
            info["device"] = torch.cuda.get_device_name(0)
            info["vram"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
            cap = torch.cuda.get_device_capability(0)
            info["cap"] = f"{cap[0]}.{cap[1]}"
            # 真跑一次运算，确认显卡可用（新显卡配旧 CUDA 版本会在这里报错）
            x = torch.ones(64, 64, device="cuda")
            info["cudaOk"] = float((x @ x).sum()) == 64 * 64 * 64
        else:
            mps = getattr(torch.backends, "mps", None)
            info["mps"] = bool(mps is not None and mps.is_available())
            info["device"] = tr("Apple 芯片（MPS）") if info["mps"] else "CPU"
    except Exception as e:
        info["error"] = _explain(str(e), info)
    for m in ("numpy", "PIL", "onnx", "onnxruntime", "cv2"):
        checking(m)
        try:
            __import__(m)
            info[m] = True
        except Exception:
            info[m] = False
    emit("env", **info)
