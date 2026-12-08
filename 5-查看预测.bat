@echo off
setlocal enabledelayedexpansion

rem ---- 找项目目录：本 bat 所在目录或上一级 ----
set "PYC=D:\ANACONDA\python.exe"
cd /d "%~dp0"
set "HERE=%CD%"
if exist "%HERE%\train_unet.py" (set "APPDIR=%HERE%") else (set "APPDIR=%HERE%\..")
cd /d "%APPDIR%"
if not exist "train_unet.py" goto :nodir
if not exist "%PYC%" set "PYC=python"
rem 第 2 步训练时把用过的数据写在这里，本 bat 无参数启动就沿用它
set "MEMO=%APPDIR%\last_data.txt"

rem ---- 取输入：命令行参数 > 上次训练记下的数据（回车沿用）> 手动拖入 ----
set "DATA=%~1"
if defined DATA goto :havedata

set "LAST="
if exist "%MEMO%" set /p LAST=<"%MEMO%"
if not defined LAST goto :ask
if not exist "%LAST%\manifest.json" (
  echo.
  echo   [提示] 上次训练用的数据现在不在了：
  echo          %LAST%
  goto :ask
)
echo.
echo   上次训练用的数据：
echo       %LAST%
set "DATA="
set /p "DATA=  直接回车沿用这份，或拖入/粘贴另一份："
if defined DATA goto :havedata
set "DATA=%LAST%"
goto :havedata

:ask
set "DATA="
set /p "DATA=  把「训练数据」文件夹拖进本窗口（或粘贴路径），然后回车："
:havedata
if not defined DATA goto :nodata
set "DATA=%DATA:"=%"
rem 拖拽进来的文件夹常带一个尾部反斜杠，去掉它，否则后面的引号会被吃掉
:stripslash
if not defined DATA goto :nodata
if not "%DATA:~-1%"=="\" goto :checkone
set "DATA=%DATA:~0,-1%"
goto :stripslash

:checkone
if not exist "%DATA%" goto :nopath
if exist "%DATA%\manifest.json" goto :dataready

rem ---- 拖的是上一层（比如 UNet训练）：往下找一层带 manifest.json 的 ----
:probe
set "PREF="
set "FOUND="
set "NFOUND=0"
for /d %%D in ("%DATA%\*") do (
  if exist "%%~fD\manifest.json" (
    set /a NFOUND+=1
    set "FOUND=%%~fD"
    if /i "%%~nxD"=="训练数据" set "PREF=%%~fD"
  )
)
if defined PREF goto :usepref
if "%NFOUND%"=="0" goto :bad
if "%NFOUND%"=="1" (
  set "DATA=%FOUND%"
  echo.
  echo   [自动] 这一层下面只有一份训练数据，已自动选用：
  echo          !DATA!
  goto :dataready
)

echo.
echo   [多个候选] 这个目录下面有好几份训练数据：
set "K=0"
for /d %%D in ("%DATA%\*") do (
  if exist "%%~fD\manifest.json" (
    set /a K+=1
    echo      !K!. %%~nxD
  )
)
echo.
set "PICK="
set /p "PICK=  输入要用第几份（直接回车 = 取消）："
if not defined PICK goto :nodata
set "K=0"
set "PICKED="
for /d %%D in ("%DATA%\*") do (
  if exist "%%~fD\manifest.json" (
    set /a K+=1
    if "!K!"=="%PICK%" set "PICKED=%%~fD"
  )
)
if not defined PICKED goto :bad
set "DATA=%PICKED%"
goto :dataready

:usepref
set "DATA=%PREF%"
echo.
echo   [自动] 在该目录下找到了「训练数据」，已自动选用：%DATA%
goto :dataready

:dataready
for %%F in ("%DATA%\..") do set "PARENT=%%~fF"
rem 权重默认取同级的 models；找不到就用 models_truth（历史训练产物）
set "MODELS=%PARENT%\models"
if exist "%MODELS%\best_unet.pt" goto :gotmodels
if exist "%PARENT%\models_truth\best_unet.pt" set "MODELS=%PARENT%\models_truth"
:gotmodels

echo.
echo   ============================================================
echo     第 3 步：出图看结果
echo   ------------------------------------------------------------
echo     输入：还是那个「训练数据」文件夹
echo     权重：上面同级目录里的 models\best_unet.pt（没有就用 models_truth）
echo   ============================================================
echo.

if not exist "%MODELS%\best_unet.pt" goto :nochk
echo   权重目录：%MODELS%

set "THR=0.8"
set "N="
set /p "N=  概率阈值（直接回车 = %THR%，越大报得越瘦）："
if defined N set "THR=%N%"

echo.
"%PYC%" train_unet.py "%DATA%" --out "%MODELS%" --predict auto --thr "%THR%" --predict-out "%MODELS%\预测图"
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" goto :fail

start "" "%MODELS%\预测图"
echo   ============================================================
echo     图在：%MODELS%\预测图
echo     四联图：输入 / 真值 / 概率 / 对错（绿对 红多报 蓝漏报）
echo     阈值不满意就再跑一遍本 bat，换个数字，不用重新训练
echo   ============================================================
goto :end

:nodir
echo.
echo   [找不到项目] train_unet.py 不在 %HERE% 也不在上一级。
goto :end

:nodata
echo.
echo   [没输入] 什么都没填，退出了。
goto :end

:nopath
echo.
echo   [路径不存在] %DATA%
goto :end

:bad
echo.
echo   [不对] %DATA% 里没有 manifest.json，往下找一层也没有。
echo   那不是「训练数据」文件夹 —— 先回第 1 步导出。
goto :end

:nochk
echo.
echo   [没有权重] %MODELS%\best_unet.pt 不存在。
echo   先跑第 2 步（4-训练U-Net.bat）。
goto :end

:fail
echo   ============================================================
echo     [失败] 退出码 %RC%，看上面几行报错。
echo   ============================================================

:end
echo.
pause
