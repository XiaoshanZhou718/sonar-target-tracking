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

rem ---- 取输入：命令行参数优先，没有就让人拖进来 ----
set "DATA=%~1"
if defined DATA goto :havedata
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
rem      优先挑名字正好叫「训练数据」的那个，避免误用别处的旧标注包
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
set "MODELS=%PARENT%\models"

rem 记下这次用的数据：下次双击 5-查看预测.bat 直接回车就能沿用，不用再拖
set "MEMO=%APPDIR%\last_data.txt"
> "%MEMO%" echo(!DATA!

echo.
echo   ============================================================
echo     第 2 步：训练 U-Net
echo   ------------------------------------------------------------
echo     输入：第 1 步导出的「训练数据」文件夹（里面有 manifest.json）
echo   ============================================================
echo.

set "EPOCHS=30"
set "N="
set /p "N=  训练轮数（直接回车 = %EPOCHS%）："
if defined N set "EPOCHS=%N%"

echo.
echo ------------------------------------------------------------
echo   数据：%DATA%
rem 下面这行让 check_export.py 只吐 ASCII，中文由 bat 打，避免控制台乱码
set "NITEM=?"
set "MSRC=?"
set "SIZE=?"
set "NFAIL=?"
for /f "tokens=1,2,3,4 delims=|" %%A in ('%PYC% check_export.py "%DATA%"') do (
  set "NITEM=%%A"
  set "MSRC=%%B"
  set "SIZE=%%C"
  set "NFAIL=%%D"
)
echo   内容：!NITEM! 份　!SIZE! MB　掩码来源：!MSRC!　失败：!NFAIL!
if /i "!MSRC!"=="labels" echo   [注意] 这份用的是旧 labels 标注，训练效果会明显变差（IoU 约 0.15），建议重新导出
if /i "!MSRC!"=="missing" echo   [注意] 这份里读不出 manifest.json
echo   模型：%MODELS%
echo   轮数：%EPOCHS%（验证 IoU 连续 10 轮不涨会自动提前停）
echo ------------------------------------------------------------
echo.

"%PYC%" train_unet.py "%DATA%" --out "%MODELS%" --epochs "%EPOCHS%" --patience 10
set "RC=%ERRORLEVEL%"

echo.
if not "%RC%"=="0" goto :fail
echo   ============================================================
echo     训练完成
echo     权重：%MODELS%\best_unet.pt
echo     日志：%MODELS%\train_log.csv
echo   ------------------------------------------------------------
echo     第 3 步：双击 5-查看预测.bat，直接回车就行（会沿用这次的数据）
echo   ============================================================
goto :end

:nodir
echo.
echo   [找不到项目] train_unet.py 不在 %HERE% 也不在上一级。
echo   把这个 bat 放回项目文件夹再双击。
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
echo   说明它不是「训练数据」文件夹 —— 回第 1 步重新导出
echo   （3-处理系统.bat 里勾上「同时导出训练数据」）。
goto :end

:fail
echo   ============================================================
echo     [失败] 训练退出码 %RC%，看上面几行报错。
echo   ============================================================

:end
echo.
pause
