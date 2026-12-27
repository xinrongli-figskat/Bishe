@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv-py311\Scripts\python.exe" (
    echo SpinePlan V2 requires Python 3.11 in .venv-py311. See README.md for setup. 1>&2
    popd
    exit /b 1
)
".venv-py311\Scripts\python.exe" -B "script\ui\main_v2.py" %*
set "code=%ERRORLEVEL%"
popd
exit /b %code%
