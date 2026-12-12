@echo off
set NoDefaultCurrentDirectoryInExePath=
rem Builds the q4e tools with MSVC (Visual Studio Build Tools) and CUDA on Windows x64.
setlocal
set VS=C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
cd /d "%~dp0"
if not exist bin mkdir bin
set CF=/nologo /std:c11 /O2 /arch:AVX2 /openmp /W3 /MT /D_CRT_SECURE_NO_WARNINGS
set CORE=src\gguf.c src\quant.c src\model.c
set CPU=src\cpu_kernels.c src\threads.c src\cpu_moe.c
set CUDALIB=/link /LIBPATH:"%CUDA_PATH%\lib\x64" cudart_static.lib cuda.lib
cl %CF% tools\q4ref.c %CORE% src\ref.c /Fobin\ /Febin\q4ref.exe || exit /b 1
cl %CF% tools\q4moe.c %CORE% %CPU% /Fobin\ /Febin\q4moe.exe || exit /b 1
nvcc -O3 -arch=sm_89 -Xcompiler "/MT /O2" -c src\gpu.cu -o bin\gpu.obj || exit /b 1
cl %CF% tools\q4gpu.c %CORE% %CPU% src\ref.c bin\gpu.obj /Fobin\ /Febin\q4gpu.exe %CUDALIB% || exit /b 1
cl %CF% tools\q4run.c %CORE% %CPU% src\ref.c src\ngram.c src\engine.c bin\gpu.obj /Fobin\ /Febin\q4run.exe %CUDALIB% || exit /b 1
cl %CF% tools\q4ngram.c %CORE% src\ngram.c /Fobin\ /Febin\q4ngram.exe || exit /b 1
cl %CF% /LD src\q4e_api.c %CORE% %CPU% src\ref.c src\ngram.c src\engine.c bin\gpu.obj /Fobin\ /Febin\q4e.dll %CUDALIB% || exit /b 1
rc /nologo /fo bin\paddock.res tools\paddock.rc || exit /b 1
rem paddock.exe hosts the GUI in WebView2. Its SDK is the NuGet package Microsoft.Web.WebView2 (headers and the
rem static loader): set WEBVIEW2_SDK to its folder, or it is taken from the NuGet cache.
if not defined WEBVIEW2_SDK for /d %%d in ("%USERPROFILE%\.nuget\packages\microsoft.web.webview2\*") do set "WEBVIEW2_SDK=%%d"
if not exist "%WEBVIEW2_SDK%\build\native\include\WebView2.h" (echo missing the NuGet package Microsoft.Web.WebView2: set WEBVIEW2_SDK & exit /b 1)
cl /nologo /O2 /W3 /MT /EHsc /D_CRT_SECURE_NO_WARNINGS /I"%WEBVIEW2_SDK%\build\native\include" tools\paddock.c tools\appwin.cpp bin\paddock.res "%WEBVIEW2_SDK%\build\native\x64\WebView2LoaderStatic.lib" /Fobin\ /Febin\paddock.exe /link /SUBSYSTEM:WINDOWS || exit /b 1
rem paddock_server.exe: the same launcher without the window, in the tray only (engine, API, menu and log)
if not exist bin\srv mkdir bin\srv
cl /nologo /O2 /W3 /MT /EHsc /D_CRT_SECURE_NO_WARNINGS /DPADDOCK_SERVER /I"%WEBVIEW2_SDK%\build\native\include" tools\paddock.c tools\appwin.cpp bin\paddock.res "%WEBVIEW2_SDK%\build\native\x64\WebView2LoaderStatic.lib" /Fobin\srv\ /Febin\paddock_server.exe /link /SUBSYSTEM:WINDOWS || exit /b 1
echo built
