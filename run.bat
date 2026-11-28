@echo off
rem One command on Windows: the first run makes .venv-<runtime> beside this script and installs requirements.txt
rem plus requirements-<runtime>.txt, then every run calls v4_layout.py with the arguments given.
rem   run.bat page.png scans\ paper.pdf -o out --vis                          (CPU)
rem   set V4_RUNTIME=directml ^& run.bat scans\ -o out --device dml            (AMD / Intel / NVIDIA GPU)
rem   set V4_RUNTIME=openvino ^& run.bat scans\ -o out --device openvino:GPU   (Intel GPU)
rem   set V4_RUNTIME=paddle ^& run.bat scans\ -o out --device paddle            (official Paddle model, CPU)
setlocal
set "HERE=%~dp0"
if "%V4_RUNTIME%"=="" set "V4_RUNTIME=cpu"
set "VENV=%HERE%.venv-%V4_RUNTIME%"
if not exist "%VENV%\.installed" (
    python -m venv "%VENV%" || exit /b 1
    "%VENV%\Scripts\python.exe" -m pip install -q -r "%HERE%requirements.txt" || exit /b 1
    if exist "%HERE%requirements-%V4_RUNTIME%.txt" "%VENV%\Scripts\python.exe" -m pip install -q -r "%HERE%requirements-%V4_RUNTIME%.txt" || exit /b 1
    echo ok> "%VENV%\.installed"
)
"%VENV%\Scripts\python.exe" "%HERE%v4_layout.py" %*
