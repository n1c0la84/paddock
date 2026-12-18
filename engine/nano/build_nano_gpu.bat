@echo off
rem Builds bin\nano\nano_gpu.dll (Nano's single-token GPU kernels) with nvcc + MSVC.
setlocal
set VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
if not exist ..\bin\nano mkdir ..\bin\nano
nvcc -O3 -arch=sm_89 -shared -Xcompiler "/MT" csrc\nano_gpu.cu -o ..\bin\nano\nano_gpu.dll || exit /b 1
echo built
