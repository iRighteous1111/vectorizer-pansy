@echo off
setlocal
cd /d "%~dp0"

set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"

where cargo >nul 2>&1
if %errorlevel%==0 (
    echo Starting Lokal Vectorizer AI...
    if "%~1"=="" (
        cargo run --release -p vectorizer-app
    ) else (
        cargo run --release -p vectorizer-app -- %*
    )
    if errorlevel 1 (
        echo.
        echo Server exited with an error.
        pause
        exit /b 1
    )
    exit /b 0
)

if exist "target\release\vectorizer-app.exe" (
    echo Starting Lokal Vectorizer AI ^(pre-built binary^)...
    "target\release\vectorizer-app.exe" %*
    if errorlevel 1 (
        echo.
        echo Server exited with an error.
        pause
        exit /b 1
    )
    exit /b 0
)

echo Rust / Cargo was not found and no pre-built binary exists at target\release\vectorizer-app.exe.
echo Please install Rust from https://rustup.rs/ and run start.bat again.
pause
exit /b 1
