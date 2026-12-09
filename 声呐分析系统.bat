@echo off
setlocal enabledelayedexpansion
title 声呐分析系统

rem ============================================================
rem  唯一入口。双击直接打开界面，所有功能都在界面里：
rem    处理数据 / 人工复核 / 导出训练数据 / 训练模型 / 出图 / 打包
rem  也可以把数据文件夹拖到本文件图标上，路径自动带进界面
rem ============================================================

set "PYW=D:/ANACONDA/pythonw.exe"
set "PYC=D:/ANACONDA/python.exe"
set "FIXED=C:/Users/Xiaoshan Zhou/Desktop/20261113-122230-r0000(1)/20261113-122230-r0000"

rem ---- 找项目目录：本目录 > 上一级 > 写死路径（桌面副本靠这条）----
cd /d "%~dp0"
set "HERE=%CD%"
set "APPDIR="

if exist "%HERE%\sonar\ui\__main__.py" set "APPDIR=%HERE%"
if not defined APPDIR if exist "%HERE%\..\sonar\ui\__main__.py" set "APPDIR=%HERE%\.."
if not defined APPDIR if exist "%FIXED%\sonar\ui\__main__.py" set "APPDIR=%FIXED%"
if not defined APPDIR goto :nofind

cd /d "%APPDIR%"

rem ---- 拖进来的路径：走环境变量传，避开命令行引号转义 ----
rem      用 | 分隔（Windows 路径里不可能出现该字符）
rem      尾斜杠不在这里处理，交给 Python 的 normpath，免得踩 \" 的坑
set "SONAR_ARGS="
if not "%~1"=="" set "SONAR_ARGS=%~1"
if not "%~2"=="" set "SONAR_ARGS=!SONAR_ARGS!|%~2"
if not "%~3"=="" set "SONAR_ARGS=!SONAR_ARGS!|%~3"

if exist "%PYW%" goto :runpyw
if exist "%PYC%" goto :runpyc
where python >nul 2>nul && goto :runpy
goto :nopy

:runpyw
start "" "%PYW%" -m sonar.ui
goto :eof

:runpyc
start "" "%PYC%" -m sonar.ui
goto :eof

:runpy
start "" python -m sonar.ui
goto :eof

:nopy
echo.
echo   没有找到 Python。
echo   请确认 D:/ANACONDA/python.exe 存在，或把 Python 加进 PATH 后重试。
echo.
pause
goto :eof

:nofind
echo.
echo   [找不到程序] 没有在下列位置找到 sonar\ui\__main__.py
echo     1) 本文件所在目录：%HERE%
echo     2) 它的上一级目录
echo     3) %FIXED%
echo.
echo   项目文件夹可能被移动或改名了。
echo.
pause
goto :eof
