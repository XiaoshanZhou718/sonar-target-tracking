@echo off
setlocal

rem ---- 定位项目目录：以本 bat 所在目录为准（bat 与 sonar 文件夹同级）----
set "PYW=D:\ANACONDA\pythonw.exe"
set "PYC=D:\ANACONDA\python.exe"

cd /d "%~dp0"
set "HERE=%CD%"

if exist "%HERE%\..\sonar\ui\__main__.py" goto :useparent
if exist "%HERE%\sonar\ui\__main__.py" goto :usehere

echo.
echo   ============================================================
echo   [找不到程序] sonar 文件夹不在预期位置
echo     1^) 本 bat 所在目录：%HERE%
echo   项目文件夹可能被移动或改名了。
echo   ============================================================
pause
goto :eof

:useparent
set "APPDIR=%HERE%\.."
goto :go
:usehere
set "APPDIR=%HERE%"

:go
cd /d "%APPDIR%"

rem pythonw 启动：不弹黑窗口。没有就用 python 兜底
if exist "%PYW%" goto :runpyw
if exist "%PYC%" goto :runpyc
echo   [提示] 没找到 Anaconda 的 python，改用系统 python
start "" python -m sonar.ui
goto :eof

:runpyw
start "" "%PYW%" -m sonar.ui
goto :eof

:runpyc
start "" "%PYC%" -m sonar.ui
