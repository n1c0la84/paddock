@echo off
rem Builds bin\nano_cpu.dll (Nano's CPU experts) with MSVC.
setlocal
rem Preserve the original AVX-VNNI build unless called with "avx2".
set "DOT_FLAGS=/DNANO_AVXVNNI"
if /I "%~1"=="avx2" set "DOT_FLAGS="
set VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
if not exist ..\bin\nano mkdir ..\bin\nano
cl /nologo /std:c11 /O2 /arch:AVX2 %DOT_FLAGS% /W3 /MT /D_CRT_SECURE_NO_WARNINGS /LD csrc\nano_cpu.c csrc\nano_io.c csrc\nano_igpu.c ..\src\threads.c /I"%CUDA_PATH%\include" "%CUDA_PATH%\lib\x64\OpenCL.lib" /Fo..\bin\nano\ /Fe..\bin\nano\nano_cpu.dll || exit /b 1
echo built
