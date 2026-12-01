@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
rem 换下载源：先 set PIP_INDEX_URL=https://pypi.org/simple 再运行
set "INDEX=https://pypi.tuna.tsinghua.edu.cn/simple"
if defined PIP_INDEX_URL set "INDEX=%PIP_INDEX_URL%"
if not exist venv\.ok (
  echo 首次运行：创建 Python 环境并安装依赖（需要已安装 Python 3.9 及以上）...
  python -m venv venv || (echo 没有找到 Python，请先安装 Python 3.9+ 并勾选 Add to PATH & pause & exit /b 1)
  venv\Scripts\python.exe -m pip install -r requirements.txt -i "%INDEX%" || (pause & exit /b 1)
  type nul > venv\.ok
)
venv\Scripts\python.exe service.py config.json
pause
