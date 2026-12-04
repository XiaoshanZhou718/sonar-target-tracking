@echo off
setlocal

rem ---- 定位项目目录：以本 bat 所在目录为准（bat 与 sonar 文件夹同级）----
set "PYEXE=D:\ANACONDA\python.exe"

cd /d "%~dp0"
set "HERE=%CD%"

if exist "%HERE%\sonar\app.py" goto :usehere
if exist "%HERE%\..\sonar\app.py" goto :useparent

echo.
echo   ============================================================
echo   [找不到程序] sonar\app.py 不在预期位置
echo     1^) 本 bat 所在目录：%HERE%
echo   项目文件夹可能被移动或改名了。
echo   ============================================================
goto :end

:useparent
set "APPDIR=%HERE%\.."
goto :prep
:usehere
set "APPDIR=%HERE%"

:prep
cd /d "%APPDIR%"

set "PY=%PYEXE%"
if exist "%PY%" goto :havepy
set "PY=python"
:havepy

rem ---- 取输入：拖到图标上 ^> 拖进窗口（无默认文件，必须提供） ----
if not "%~1"=="" goto :tookarg
set "INPUT="
set /p "INPUT=  把 npz 文件拖到本窗口里再按回车（无默认文件，需提供实际路径）："
if not defined INPUT goto :noinput
set "INPUT=%INPUT:"=%"
goto :run

:tookarg
set "INPUT=%~1"
goto :run

:noinput
echo.
echo   [未指定输入] 请把 npz 文件拖进本窗口再按回车，或直接把文件拖到本 bat 图标上。
echo.
goto :end

:run
echo.
echo ============================================================
echo   声呐弱目标轨迹提取
echo   程序目录：%APPDIR%
echo   输入：%INPUT%
echo ============================================================
echo.

"%PY%" -m sonar.app "%INPUT%"
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" goto :fail
echo ============================================================
echo   完成。结果在输入文件旁边的「输出_文件名」文件夹里
echo   看图：进那个文件夹，双击 阵1.png / 阵2.png / 阵3.png
echo ============================================================
goto :end

:fail
echo ============================================================
echo   [出错] 退出码 %RC%，把上面最后几行报错发给我
echo ============================================================

:end
if not defined NOPAUSE pause
