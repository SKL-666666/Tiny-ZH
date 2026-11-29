@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set MODEL=..\dist\tiny-zh-33m-sft-f16.gguf
set SERVER=..\tools\llama-server.exe
set APIPORT=8080
set WEBPORT=8081

if not exist "%MODEL%"  ( echo [错误] 找不到模型 %MODEL% & pause & exit /b 1 )
if not exist "%SERVER%" ( echo [错误] 找不到 llama-server.exe & pause & exit /b 1 )

echo ================================================
echo   Tiny-ZH 33.37M 本地服务
echo     模型 API : http://127.0.0.1:%APIPORT%
echo     聊天页面 : http://127.0.0.1:%WEBPORT%/index.html
echo ================================================
echo.
echo 三层约束（由网页端施加）：
echo   1. 屏蔽 EOS(3)            =^> 防空回答
echo   2. 屏蔽 1142 个英文 token  =^> 防满屏英文
echo   3. rep 1.25 + dry 1.2     =^> 防重复
echo.
echo 关闭本窗口即停止全部服务。
echo.

:: llama-server：只当 API，不提供静态文件
start "tiny-zh-api" /min "%SERVER%" -m "%MODEL%" --host 127.0.0.1 --port %APIPORT% ^
  -c 2048 -t 8 --parallel 2 --no-webui

:: 静态页面服务器
start "tiny-zh-web" /min python -m http.server %WEBPORT% --bind 127.0.0.1

timeout /t 7 >nul
start "" "http://127.0.0.1:%WEBPORT%/index.html"

echo 服务已在两个最小化窗口中运行。
echo 关掉它们或在任务管理器结束 llama-server / python 即可停止。
pause
