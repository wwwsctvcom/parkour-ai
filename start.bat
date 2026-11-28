@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "VENV=%~dp0.venv"
set "PYTHON=%VENV%\Scripts\python.exe"
set "PYTHONW=%VENV%\Scripts\pythonw.exe"

if not exist "%PYTHON%" (
    echo [ERROR] Virtual environment not found:
    echo         %VENV%
    echo.
    echo Create it first, for example:
    echo   uv venv .venv
    echo   uv pip install --python .venv\Scripts\python.exe -e ".[train,scrcpy,openvino,rl,dev]"
    pause
    exit /b 1
)

if not exist "%~dp0config.yaml" (
    if exist "%~dp0config.example.yaml" (
        copy /y "%~dp0config.example.yaml" "%~dp0config.yaml" >nul
        echo Created config.yaml from config.example.yaml
    )
)

:menu
cls
echo ============================================================
echo  PARKOUR AI - MuMu Control Deck
echo ============================================================
echo  Project : %~dp0
echo  Python  : %PYTHON%
echo ------------------------------------------------------------
echo  [1] Open UI
echo  [2] Environment check
echo  [3] Export OpenVINO IR (FP32 + INT8)
echo  [4] Open activated shell
echo  [5] Exit
echo ============================================================
set /p "CHOICE=Select [1-5]: "

if "%CHOICE%"=="1" goto open_ui
if "%CHOICE%"=="2" goto check
if "%CHOICE%"=="3" goto export_ov
if "%CHOICE%"=="4" goto shell
if "%CHOICE%"=="5" goto end
echo Invalid choice.
timeout /t 1 >nul
goto menu

:open_ui
echo Starting UI...
"%PYTHON%" -m parkour_ai
echo.
echo UI closed.
pause
goto menu

:check
echo.
"%PYTHON%" -m parkour_ai check
echo.
pause
goto menu

:export_ov
echo.
echo Exporting OpenVINO FP32 + INT8 IR...
"%PYTHON%" -m parkour_ai export-openvino --precision both
echo.
pause
goto menu

:shell
echo.
echo Opening a shell with the virtual environment activated.
echo Type "exit" to return to the menu.
echo.
call "%VENV%\Scripts\activate.bat"
cmd /k
goto menu

:end
endlocal
exit /b 0
