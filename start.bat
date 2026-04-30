@echo off
echo ========================================
echo PhotoFix Web - AI图片修复工具
echo ========================================
echo.

cd /d "%~dp0"

echo [1/3] 检查Python环境...
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到Python，请先安装Python 3.8+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)
echo [OK] Python已安装

echo.
echo [2/3] 安装依赖...
pip install -r requirements.txt -q
if errorlevel 1 (
    echo [警告] 部分依赖安装失败，尝试手动安装
)
echo [OK] 依赖安装完成

echo.
echo [3/3] 启动服务...
echo.
echo ========================================
echo 服务已启动！
echo 访问地址: http://localhost:8000
echo 按 Ctrl+C 停止服务
echo ========================================
echo.

uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

pause
