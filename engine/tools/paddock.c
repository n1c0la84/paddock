/* paddock.exe: starts the inference engine and the GUI server (q4server.py), shows a small loading window while
 * the model loads, then opens the GUI in its own native window (appwin.cpp: WebView2, the Edge engine built into
 * Windows; if WebView2 cannot start, Microsoft Edge in --app mode).
 *
 * The server answers only this window: paddock.exe gives it a random key (PADDOCK_TOKEN), the window turns the key
 * into a cookie, and a browser that opens the address without it is turned away. "paddock.exe --debug [PORT]"
 * (or debug_port= in paddock.ini) opens the window with the Chrome DevTools Protocol on 127.0.0.1:PORT (default
 * 9333), which tools/appctl.py uses to take screenshots of the GUI and drive it.
 *
 * paddock lives in the system tray: closing the app window leaves the engine running there, and the tray icon
 * opens the window again, switches the model between normal, uncensored and cyber, and quits. Quitting stops the
 * engine: the server runs in a job object that is killed with this process, together with whatever it started
 * (MCP servers, the agent's commands). The GUI's own "spegni" asks the server to exit, and this follows.
 *
 * Settings live in paddock.ini next to the exe (written on the first run):
 *   [paddock]
 *   model=       first file of the GGUF (asked with a file dialog when missing)
 *   uncensored=  overlay GGUF of the uncensored variant (turns on the model switch)
 *   cyber=       overlay GGUF of the cybersecurity variant (a third choice of the switch)
 *   variant=     normal, uncensored or cyber: the variant loaded at start (the switch remembers the last one)
 *   ctx=         context size in tokens (default 32768; the GUI changes it and saves it here)
 *   python=      python.exe (default: the first one on PATH)
 *   port=8080
 *   workspace=   folder of the default environment (default: %USERPROFILE%\paddock)
 *   args=        extra server options, e.g. --ctx 16384 --mtp
 *   browser=     a Chromium browser for the fallback window, when WebView2 cannot start (empty: Edge)
 *   debug_port=  as --debug: the DevTools Protocol for tools/appctl.py (empty or 0: off)
 *   window=      size and position of the window (written when it closes)
 *   api_thinking= reasoning of the API's answers: auto (as the client asks), on, off (paddock_server's menu)
 *   api_effort=  effort of that reasoning: auto, low, high, xhigh (paddock_server's menu)
 *
 * Built with /DPADDOCK_SERVER the same source makes paddock_server.exe: the engine and its API without a window.
 * It lives only in the tray, and the tray menu picks the model (variant or another GGUF), the context, thinking and
 * effort of the API's answers, shows the server log live, copies the API address or the Claude Code command,
 * restarts the engine and starts it with Windows. It writes its key to %USERPROFILE%\.paddock\server.key, so that
 * paddock.exe, started while it runs, opens its window on that engine instead of starting another.
 */
#define WIN32_LEAN_AND_MEAN
#ifndef UNICODE
#define UNICODE
#endif
#define _UNICODE
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <objbase.h>
#include <commdlg.h>
#include <shellapi.h>
#include <stdio.h>
#include <stdlib.h>
#include <wchar.h>
#include <bcrypt.h>
#include "appwin.h"

#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "advapi32.lib")
#pragma comment(lib, "bcrypt.lib")
#pragma comment(lib, "ole32.lib")

#define APP L"paddock"
#define WM_READY   (WM_APP + 1)
#define WM_FAILED  (WM_APP + 2)
#define WM_UIEXIT  (WM_APP + 3)
#define WM_TRAY    (WM_APP + 4)
#define WM_SHOWUI  (WM_APP + 5)      /* sent by a second paddock.exe */
#define WM_GONE    (WM_APP + 6)      /* the server exited after it was ready */
#define WM_VARIANT (WM_APP + 7)      /* a variant switch finished: wParam 1 ok, lParam 0 normal 1 uncensored 2 cyber */
#define ID_OPEN 1
#define ID_NORMAL 2
#define ID_UNCENSORED 3
#define ID_CYBER 4
#define ID_QUIT 5
#define ID_PICKMODEL 6
#define ID_LOG 7
#define ID_COPYAPI 8
#define ID_COPYCLAUDE 9
#define ID_OPENAPP 10
#define ID_AUTOSTART 11
#define ID_RESTART 12
#define ID_THINK0 20      /* + index in THINKS */
#define ID_EFFORT0 30     /* + index in EFFORTS */
#define ID_CTX0 40        /* + index in CTXS */
#define WM_CTXDONE (WM_APP + 8)      /* a context change finished: wParam 1 ok, lParam the new size */
#ifdef PADDOCK_SERVER
#define CLASS L"paddock-server"
#define MUTEX L"Local\\paddock-server"
#else
#define CLASS L"paddock-launcher"
#define MUTEX L"Local\\paddock-launcher"
#endif
#define S(v) ((int)((v) * g_sc + 0.5))
#define WIN_W S(480)
#define WIN_H S(230)

static double g_sc = 1.0;      /* system DPI / 96 */
static wchar_t g_dir[MAX_PATH], g_ini[MAX_PATH], g_log[MAX_PATH], g_url[64];
static int g_port = 8080, g_debug, g_native, g_manual;
static char g_token[64];            /* the server's access key, also in the launcher's own requests */
static wchar_t g_wtoken[64];
static HANDLE g_job, g_server, g_ui;
static HWND g_wnd;
static DWORD g_t0, g_uit;
static int g_phase;            /* 0 loading, 1 running in the tray */
static int g_frame, g_ready, g_quitting, g_hinted, g_switching;
static HFONT g_ftitle, g_ftext, g_fsmall;
static HICON g_icon, g_icon_small;
static NOTIFYICONDATAW g_nid;
static int g_gen;              /* the server's generation: a restart makes the old watcher's messages stale */
static wchar_t g_keyfile[MAX_PATH];
static HINSTANCE g_inst;

/* ---------- small helpers ---------- */
static int exists(const wchar_t *p) { DWORD a = GetFileAttributesW(p); return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY); }
static int is_dir(const wchar_t *p) { DWORD a = GetFileAttributesW(p); return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY); }

static void ini_get(const wchar_t *key, const wchar_t *def, wchar_t *out, DWORD n) {
    wchar_t raw[2048];
    GetPrivateProfileStringW(APP, key, def, raw, 2048, g_ini);
    ExpandEnvironmentStringsW(raw, out, n);
}

static void fail(const wchar_t *msg) {
    MessageBoxW(g_wnd, msg, L"paddock", MB_ICONERROR | MB_OK);
    ExitProcess(1);
}

/* Last bytes of the server log, for an error message. */
static void log_tail(wchar_t *out, int n) {
    out[0] = 0;
    FILE *f = _wfopen(g_log, L"rb");
    if (!f) return;
    char buf[1600];
    fseek(f, 0, SEEK_END);
    long sz = ftell(f), from = sz > (long)sizeof buf - 1 ? sz - (long)sizeof buf + 1 : 0;
    fseek(f, from, SEEK_SET);
    size_t r = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[r] = 0;
    MultiByteToWideChar(CP_UTF8, 0, buf, -1, out, n);
}

/* One HTTP/1.0 request to the server. Returns the status code (0 when unreachable); the body goes in out. */
static int http(const char *method, const char *path, const char *body, char *out, int outn, DWORD timeout_ms) {
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return 0;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&timeout_ms, sizeof timeout_ms);
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&timeout_ms, sizeof timeout_ms);
    struct sockaddr_in a = {0};
    a.sin_family = AF_INET;
    a.sin_port = htons((u_short)g_port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int code = 0;
    if (out && outn) out[0] = 0;
    if (connect(s, (struct sockaddr *)&a, sizeof a) == 0) {
        char req[1024];
        int bl = body ? (int)strlen(body) : 0;
        int n = _snprintf(req, sizeof req, "%s %s HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                                           "Cookie: paddock_token=%s\r\nContent-Length: %d\r\n\r\n%s",
                          method, path, g_token, bl, body ? body : "");
        if (n > 0 && send(s, req, n, 0) > 0) {
            static char buf[65536];
            int got = 0, r;
            while (got < (int)sizeof buf - 1 && (r = recv(s, buf + got, (int)sizeof buf - 1 - got, 0)) > 0) got += r;
            buf[got] = 0;
            if (got > 12 && strncmp(buf, "HTTP/1.", 7) == 0) code = atoi(buf + 9);
            char *b = strstr(buf, "\r\n\r\n");
            if (out && b) { strncpy(out, b + 4, outn - 1); out[outn - 1] = 0; }
        }
    }
    closesocket(s);
    return code;
}

static int health(void) { return http("GET", "/health", NULL, NULL, 0, 1500) == 200; }

/* ---------- settings ---------- */
static void first_run_ini(void) {
    if (exists(g_ini)) return;
    FILE *f = _wfopen(g_ini, L"w, ccs=UTF-16LE");
    if (!f) return;
    fwprintf(f, L"; paddock.exe settings. Delete this file to start over.\n"
                L"[paddock]\n"
                L"; first file of the model GGUF (asked on the first run)\n"
                L"model=\n"
                L"; overlay GGUF of the uncensored variant: turns on the normal/uncensored switch\n"
                L"uncensored=\n"
                L"; overlay GGUF of the cybersecurity variant: a third choice of the switch\n"
                L"cyber=\n"
                L"; folder of Mistral 5 Nano's official weights (NemoChonk-Nano-95B-A7B): a fourth choice of the switch, in the GUI\n"
                L"nano=\n"
                L"; variant loaded at start: normal, uncensored or cyber (the switch remembers the last one)\n"
                L"variant=normal\n"
                L"; context size in tokens: 8192, 16384, 32768 or 65536 (the GUI changes it and saves it here)\n"
                L"ctx=32768\n"
                L"; python.exe with tokenizers and jinja2 (empty: the first one on PATH)\n"
                L"python=\n"
                L"port=8080\n"
                L"; folder of the default environment\n"
                L"workspace=%%USERPROFILE%%\\paddock\n"
                L"; extra server options, e.g. --ctx 16384 --mtp\n"
                L"args=\n"
                L"; a Chromium browser for the app window (empty: Microsoft Edge)\n"
                L"browser=\n");
    fclose(f);
}

/* Asks for the model file and saves it in paddock.ini; 0 when the dialog is cancelled. */
static int pick_file(wchar_t *model, DWORD n) {
    wchar_t file[MAX_PATH] = L"";
    OPENFILENAMEW o = {sizeof o};
    o.hwndOwner = g_wnd;
    o.lpstrTitle = L"paddock: scegli il modello (il primo file del GGUF, ...-00001-of-0000N.gguf)";
    o.lpstrFilter = L"Modello GGUF\0*.gguf\0Tutti i file\0*.*\0";
    o.lpstrFile = file;
    o.nMaxFile = MAX_PATH;
    o.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!GetOpenFileNameW(&o)) return 0;
    wcsncpy(model, file, n);
    WritePrivateProfileStringW(APP, L"model", model, g_ini);
    return 1;
}

static void pick_model(wchar_t *model, DWORD n) { if (!pick_file(model, n)) ExitProcess(0); }

static void find_python(wchar_t *out, DWORD n) {
    ini_get(L"python", L"", out, n);
    if (out[0] && exists(out)) return;
    /* the first python.exe on PATH that is not the Microsoft Store alias */
    wchar_t path[8192];
    if (!GetEnvironmentVariableW(L"PATH", path, 8192)) path[0] = 0;
    for (wchar_t *ctx = NULL, *d = wcstok(path, L";", &ctx); d; d = wcstok(NULL, L";", &ctx)) {
        if (wcsstr(d, L"WindowsApps")) continue;
        size_t dl = wcslen(d);
        _snwprintf(out, n, dl && d[dl - 1] == L'\\' ? L"%spython.exe" : L"%s\\python.exe", d);
        if (exists(out)) return;
    }
    fail(L"Non trovo python.exe. Installa Python 3 (con i pacchetti tokenizers e jinja2) "
         L"o scrivi il suo percorso alla voce python= di paddock.ini.");
}

static int find_server(wchar_t *out, DWORD n) {
    const wchar_t *rel[] = {L"..\\py\\q4server.py", L"engine\\py\\q4server.py", L"py\\q4server.py"};
    for (int i = 0; i < 3; i++) {
        wchar_t p[MAX_PATH];
        _snwprintf(p, MAX_PATH, L"%s\\%s", g_dir, rel[i]);
        if (GetFullPathNameW(p, n, out, NULL) && exists(out)) return 1;
    }
    return 0;
}

/* ---------- processes ---------- */
static void start_server(void) {
    wchar_t py[MAX_PATH], script[MAX_PATH], model[MAX_PATH], ws[MAX_PATH], args[2048], cwd[MAX_PATH];
    wchar_t unc[MAX_PATH], cyb[MAX_PATH], nano[MAX_PATH], variant[32], extra[3 * MAX_PATH + 128] = L"", ctxs[32], ctxarg[48] = L"";
    wchar_t ath[16], aef[16], apiarg[96] = L"";
    find_python(py, MAX_PATH);
    if (!find_server(script, MAX_PATH))
        fail(L"Non trovo engine\\py\\q4server.py: tieni paddock.exe in engine\\bin, nella cartella del repository.");
    ini_get(L"model", L"", model, MAX_PATH);
    if (!model[0] || !exists(model)) pick_model(model, MAX_PATH);
    ini_get(L"workspace", L"%USERPROFILE%\\paddock", ws, MAX_PATH);
    CreateDirectoryW(ws, NULL);
    ini_get(L"args", L"", args, 2048);
    ini_get(L"uncensored", L"", unc, MAX_PATH);
    ini_get(L"cyber", L"", cyb, MAX_PATH);
    ini_get(L"nano", L"", nano, MAX_PATH);
    ini_get(L"variant", L"normal", variant, 32);
    ini_get(L"ctx", L"", ctxs, 32);
    if (_wtoi(ctxs) >= 2048) _snwprintf(ctxarg, 48, L"--ctx %d", _wtoi(ctxs));
    ini_get(L"api_thinking", L"auto", ath, 16);
    ini_get(L"api_effort", L"auto", aef, 16);
    if (!wcscmp(ath, L"on") || !wcscmp(ath, L"off") || !wcscmp(ath, L"auto"))
        if (!wcscmp(aef, L"low") || !wcscmp(aef, L"high") || !wcscmp(aef, L"xhigh") || !wcscmp(aef, L"auto"))
            _snwprintf(apiarg, 96, L"--api-thinking %s --api-effort %s", ath, aef);
    {   /* each overlay that exists turns on its variant; the start variant needs its overlay */
        const int hu = unc[0] && exists(unc), hc = cyb[0] && exists(cyb), hn = nano[0] && is_dir(nano);
        const wchar_t *v = (hu && !wcscmp(variant, L"uncensored")) ? L"uncensored" : (hc && !wcscmp(variant, L"cyber")) ? L"cyber"
                         : (hn && !wcscmp(variant, L"nano")) ? L"nano" : L"normal";
        wchar_t a[MAX_PATH + 24] = L"", b[MAX_PATH + 24] = L"", c[MAX_PATH + 24] = L"";
        if (hu) _snwprintf(a, MAX_PATH + 24, L"--uncensored \"%s\"", unc);
        if (hc) _snwprintf(b, MAX_PATH + 24, L"--cyber \"%s\"", cyb);
        if (hn) _snwprintf(c, MAX_PATH + 24, L"--nano \"%s\"", nano);
        if (hu || hc || hn) _snwprintf(extra, 3 * MAX_PATH + 128, L"%s %s %s --variant %s", a, b, c, v);
    }

    /* the server's folder (engine\py\..) is its working folder: it finds bin\q4e.dll and work\ from there */
    wcsncpy(cwd, script, MAX_PATH);
    for (int k = 0; k < 2; k++) { wchar_t *s = wcsrchr(cwd, L'\\'); if (s) *s = 0; }

    static wchar_t cmd[8192];
    /* --ini: the server writes variant= and ctx= there after a change made from the GUI */
    _snwprintf(cmd, 8192, L"\"%s\" -u \"%s\" -m \"%s\" --port %d --workspace \"%s\" --ini \"%s\" %s %s %s %s",
               py, script, model, g_port, ws, g_ini, ctxarg, apiarg, extra, args);

    SECURITY_ATTRIBUTES sa = {sizeof sa, NULL, TRUE};
    HANDLE log = CreateFileW(g_log, GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, NULL);
    STARTUPINFOW si = {sizeof si};
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul;
    si.hStdOutput = si.hStdError = log;
    PROCESS_INFORMATION pi;
    SetEnvironmentVariableW(L"PYTHONIOENCODING", L"utf-8");
    SetEnvironmentVariableW(L"PADDOCK_TOKEN", g_wtoken);          /* the server answers only who has it */
    if (!CreateProcessW(py, cmd, NULL, NULL, TRUE, CREATE_NO_WINDOW | CREATE_SUSPENDED, NULL, cwd, &si, &pi)) {
        wchar_t m[1024];
        _snwprintf(m, 1024, L"Non riesco ad avviare il server:\n%s\n\nErrore %lu", cmd, GetLastError());
        fail(m);
    }
    /* the job takes the server and everything it starts down with this process */
    g_job = CreateJobObjectW(NULL, NULL);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION li = {0};
    li.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(g_job, JobObjectExtendedLimitInformation, &li, sizeof li);
    AssignProcessToJobObject(g_job, pi.hProcess);
    ResumeThread(pi.hThread);
    CloseHandle(pi.hThread);
    CloseHandle(log);
    CloseHandle(nul);
    g_server = pi.hProcess;
}

static int find_browser(wchar_t *out, DWORD n) {
    ini_get(L"browser", L"", out, n);
    if (out[0] && exists(out)) return 1;
    DWORD sz = n * sizeof(wchar_t);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\App Paths\\msedge.exe",
                     NULL, RRF_RT_REG_SZ, NULL, out, &sz) == ERROR_SUCCESS && exists(out)) return 1;
    const wchar_t *env[] = {L"ProgramFiles(x86)", L"ProgramFiles", L"LOCALAPPDATA"};
    for (int i = 0; i < 3; i++) {
        wchar_t base[MAX_PATH];
        if (!GetEnvironmentVariableW(env[i], base, MAX_PATH)) continue;
        _snwprintf(out, n, L"%s\\Microsoft\\Edge\\Application\\msedge.exe", base);
        if (exists(out)) return 1;
    }
    return 0;
}

static DWORD WINAPI wait_ui(LPVOID p) {
    WaitForSingleObject((HANDLE)p, INFINITE);
    PostMessageW(g_wnd, WM_UIEXIT, 0, (LPARAM)p);
    return 0;
}

/* The top-level window of the app window's process, to bring it to the front. */
static HWND g_found;
static BOOL CALLBACK find_win(HWND h, LPARAM pid) {
    DWORD p = 0;
    GetWindowThreadProcessId(h, &p);
    if (p == (DWORD)pid && IsWindowVisible(h) && GetWindow(h, GW_OWNER) == NULL) { g_found = h; return FALSE; }
    return TRUE;
}

static void tray_tip(const wchar_t *title, const wchar_t *text);
static void tray_status(const wchar_t *tip);
static HFONT font(const wchar_t *face, int px, int weight);
static int ui_alive(void) { return g_ui && WaitForSingleObject(g_ui, 0) == WAIT_TIMEOUT; }

/* Opens the GUI in its own app window, or brings it to the front if it is open. */
static void open_ui(void) {
    if (g_native) { appwin_show(); return; }
    if (ui_alive()) {
        g_found = NULL;
        EnumWindows(find_win, (LPARAM)GetProcessId(g_ui));
        if (g_found) {
            if (IsIconic(g_found)) ShowWindow(g_found, SW_RESTORE);
            SetForegroundWindow(g_found);
            return;
        }
    }
    wchar_t br[MAX_PATH], prof[MAX_PATH], la[MAX_PATH], url[160];
    _snwprintf(url, 160, g_wtoken[0] ? L"%s?k=%s" : L"%s", g_url, g_wtoken);
    if (find_browser(br, MAX_PATH)) {
        GetEnvironmentVariableW(L"LOCALAPPDATA", la, MAX_PATH);
        _snwprintf(prof, MAX_PATH, L"%s\\paddock\\window", la);
        static wchar_t cmd[2048];
        _snwprintf(cmd, 2048, L"\"%s\" --app=%s --user-data-dir=\"%s\" --no-first-run --no-default-browser-check "
                              L"--window-size=1320,880 --disable-features=msEdgeSidebarV2,EdgeCollections", br, url, prof);
        STARTUPINFOW si = {sizeof si};
        PROCESS_INFORMATION pi;
        if (CreateProcessW(br, cmd, NULL, NULL, FALSE, 0, NULL, NULL, &si, &pi)) {
            CloseHandle(pi.hThread);
            if (g_ui) CloseHandle(g_ui);
            g_ui = pi.hProcess;
            g_uit = GetTickCount();
            HANDLE dup;
            DuplicateHandle(GetCurrentProcess(), g_ui, GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS);
            CloseHandle(CreateThread(NULL, 0, wait_ui, dup, 0, NULL));
            return;
        }
    }
    ShellExecuteW(NULL, L"open", url, NULL, NULL, SW_SHOWNORMAL);
}

/* ---------- the native window ---------- */
static void app_hidden(void) {
    if (g_manual) { PostQuitMessage(0); return; }        /* a window on a server started by hand: just close */
    if (!g_quitting && !g_hinted) {
        g_hinted = 1;
        tray_tip(L"paddock \u00e8 ancora acceso",
                 L"Il motore resta pronto qui. Clic sull'icona per riaprire, tasto destro per cambiare modello o uscire.");
    }
}

static void app_error(const wchar_t *msg) {
    /* WebView2 is missing or broken: the GUI opens in Edge instead, as before */
    g_native = 0;
    wchar_t m[700];
    _snwprintf(m, 700, L"%s\n\npaddock si apre in una finestra di Microsoft Edge.", msg);
    MessageBoxW(NULL, m, L"paddock", MB_ICONWARNING | MB_OK);
    if (g_ready || g_manual) open_ui();
}

static void app_create(HINSTANCE inst) {
    wchar_t la[MAX_PATH], data[MAX_PATH], dbg[16];
    GetEnvironmentVariableW(L"LOCALAPPDATA", la, MAX_PATH);
    _snwprintf(data, MAX_PATH, L"%s\\paddock\\webview", la);
    if (!g_debug) { ini_get(L"debug_port", L"", dbg, 16); g_debug = _wtoi(dbg); }
    appwin_opts o = {0};
    o.url = g_url;
    o.token = g_wtoken[0] ? g_wtoken : NULL;
    o.data_dir = data;
    o.ini = g_ini;
    o.debug_port = g_debug;
    o.icon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    o.icon_small = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON),
                                     GetSystemMetrics(SM_CYSMICON), 0);
    o.on_hidden = app_hidden;
    o.on_error = app_error;
    g_native = appwin_create(&o);
}

/* Watches one server process (p: its generation; the handle is duplicated, so a restart can close g_server). */
static HANDLE g_watched[2];
static DWORD WINAPI watch_server(LPVOID p) {
    const int gen = (int)(INT_PTR)p;
    HANDLE h = g_watched[gen & 1];
    for (;;) {
        if (gen != g_gen) { CloseHandle(h); return 0; }
        if (WaitForSingleObject(h, 0) == WAIT_OBJECT_0) { PostMessageW(g_wnd, WM_FAILED, gen, 0); CloseHandle(h); return 0; }
        if (health()) { PostMessageW(g_wnd, WM_READY, gen, 0); break; }
        Sleep(700);
    }
    WaitForSingleObject(h, INFINITE);          /* stopped from the GUI, or crashed, or restarted */
    PostMessageW(g_wnd, WM_GONE, gen, 0);
    CloseHandle(h);
    return 0;
}

static void watch(void) {
    DuplicateHandle(GetCurrentProcess(), g_server, GetCurrentProcess(), &g_watched[g_gen & 1], 0, FALSE, DUPLICATE_SAME_ACCESS);
    CloseHandle(CreateThread(NULL, 0, watch_server, (LPVOID)(INT_PTR)g_gen, 0, NULL));
}

/* ---------- tray ---------- */
static void tray_tip(const wchar_t *title, const wchar_t *text) {
    g_nid.uFlags = NIF_INFO;
    wcsncpy(g_nid.szInfoTitle, title, 63);
    wcsncpy(g_nid.szInfo, text, 255);
    g_nid.dwInfoFlags = NIIF_USER | NIIF_LARGE_ICON;
    g_nid.hBalloonIcon = g_icon;
    Shell_NotifyIconW(NIM_MODIFY, &g_nid);
}

static void tray_status(const wchar_t *tip) {
    g_nid.uFlags = NIF_TIP | NIF_SHOWTIP;
    wcsncpy(g_nid.szTip, tip, 127);
    Shell_NotifyIconW(NIM_MODIFY, &g_nid);
}

static void tray_add(void) {
    g_nid.cbSize = sizeof g_nid;
    g_nid.hWnd = g_wnd;
    g_nid.uID = 1;
    g_nid.uFlags = NIF_ICON | NIF_MESSAGE | NIF_TIP | NIF_SHOWTIP;
    g_nid.uCallbackMessage = WM_TRAY;
    g_nid.hIcon = g_icon_small;
    wcscpy(g_nid.szTip, L"paddock: avvio del motore\u2026");
    Shell_NotifyIconW(NIM_ADD, &g_nid);
    g_nid.uVersion = NOTIFYICON_VERSION_4;
    Shell_NotifyIconW(NIM_SETVERSION, &g_nid);
}

static DWORD WINAPI switch_variant(LPVOID p) {
    const char *v = (const char *)p;
    char body[64], out[1024];
    _snprintf(body, sizeof body, "{\"variant\":\"%s\"}", v);
    int code = http("POST", "/api/variant", body, out, sizeof out, 300000);
    const int which = !strcmp(v, "uncensored") ? 1 : !strcmp(v, "cyber") ? 2 : 0;
    if (code == 200) WritePrivateProfileStringW(APP, L"variant", which == 1 ? L"uncensored" : which == 2 ? L"cyber" : L"normal", g_ini);
    PostMessageW(g_wnd, WM_VARIANT, code == 200, which);
    return 0;
}

static void tray_menu(void) {
    char info[65536];
    int avail = 0, cavail = 0, cur = ID_NORMAL;
    if (g_ready && http("GET", "/api/info", NULL, info, sizeof info, 2000) == 200) {
        avail = strstr(info, "\"uncensored_available\": true") != NULL;
        cavail = strstr(info, "\"cyber_available\": true") != NULL;
        if (strstr(info, "\"variant\": \"uncensored\"")) cur = ID_UNCENSORED;
        else if (strstr(info, "\"variant\": \"cyber\"")) cur = ID_CYBER;
    }
    HMENU m = CreatePopupMenu();
    AppendMenuW(m, MF_STRING | (g_ready ? 0 : MF_GRAYED), ID_OPEN, L"Apri paddock");
    AppendMenuW(m, MF_SEPARATOR, 0, NULL);
    const UINT ok = (g_ready && !g_switching) ? 0 : MF_GRAYED;
    AppendMenuW(m, MF_STRING | ok | ((avail || cavail) ? 0 : MF_GRAYED), ID_NORMAL, L"Modello normale");
    AppendMenuW(m, MF_STRING | ok | (avail ? 0 : MF_GRAYED), ID_UNCENSORED,
                avail ? L"Modello uncensored" : L"Modello uncensored (manca l'overlay in paddock.ini)");
    AppendMenuW(m, MF_STRING | ok | (cavail ? 0 : MF_GRAYED), ID_CYBER,
                cavail ? L"Modello cyber" : L"Modello cyber (manca l'overlay in paddock.ini)");
    CheckMenuRadioItem(m, ID_NORMAL, ID_CYBER, cur, MF_BYCOMMAND);
    AppendMenuW(m, MF_SEPARATOR, 0, NULL);
    AppendMenuW(m, MF_STRING, ID_QUIT, L"Esci e spegni il motore");
    SetMenuDefaultItem(m, ID_OPEN, FALSE);
    POINT pt;
    GetCursorPos(&pt);
    SetForegroundWindow(g_wnd);
    int cmd = TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY, pt.x, pt.y, 0, g_wnd, NULL);
    DestroyMenu(m);
    if (cmd == ID_OPEN) open_ui();
    else if ((cmd == ID_NORMAL || cmd == ID_UNCENSORED || cmd == ID_CYBER) && cmd != cur) {
        g_switching = 1;
        tray_status(L"paddock: cambio del modello\u2026");
        tray_tip(L"Cambio del modello", L"Ricarico il motore con l'altra variante: circa un minuto. "
                                        L"Le chat in corso finiscono prima.");
        CloseHandle(CreateThread(NULL, 0, switch_variant, cmd == ID_UNCENSORED ? "uncensored" : cmd == ID_CYBER ? "cyber" : "normal", 0, NULL));
    } else if (cmd == ID_QUIT) {
        g_quitting = 1;
        DestroyWindow(g_wnd);
    }
}

#ifdef PADDOCK_SERVER
/* ---------- paddock_server: the tray menu and its tools ---------- */
static const char *THINKS[] = {"auto", "on", "off"};
static const wchar_t *THINK_L[] = {L"Come chiede il client", L"Sempre", L"Mai"};
static const char *EFFORTS[] = {"auto", "low", "high", "xhigh"};
static const wchar_t *EFFORT_L[] = {L"Come chiede il client", L"Basso", L"Alto", L"Molto alto"};
static const int CTXS[] = {8192, 16384, 32768, 65536};

/* The string value of "key" in a flat JSON text (no escapes needed for what is read here). */
static int json_str(const char *js, const char *key, char *out, int n) {
    char pat[64];
    _snprintf(pat, sizeof pat, "\"%s\": \"", key);
    const char *p = strstr(js, pat);
    out[0] = 0;
    if (!p) return 0;
    p += strlen(pat);
    int i = 0;
    while (*p && *p != '"' && i < n - 1) out[i++] = *p++;
    out[i] = 0;
    return 1;
}

static long json_int(const char *js, const char *key, long def) {
    char pat[64];
    _snprintf(pat, sizeof pat, "\"%s\": ", key);
    const char *p = strstr(js, pat);
    return p ? atol(p + strlen(pat)) : def;
}

static void copy_text(const wchar_t *t) {
    if (!OpenClipboard(g_wnd)) return;
    EmptyClipboard();
    size_t n = (wcslen(t) + 1) * sizeof(wchar_t);
    HGLOBAL h = GlobalAlloc(GMEM_MOVEABLE, n);
    if (h) {
        memcpy(GlobalLock(h), t, n);
        GlobalUnlock(h);
        if (!SetClipboardData(CF_UNICODETEXT, h)) GlobalFree(h);
    }
    CloseClipboard();
}

#define RUN_KEY L"Software\\Microsoft\\Windows\\CurrentVersion\\Run"
static int autostart_on(void) {
    return RegGetValueW(HKEY_CURRENT_USER, RUN_KEY, L"paddock_server", RRF_RT_REG_SZ, NULL, NULL, NULL) == ERROR_SUCCESS;
}

static void autostart_set(int on) {
    HKEY k;
    if (RegOpenKeyExW(HKEY_CURRENT_USER, RUN_KEY, 0, KEY_SET_VALUE, &k) != ERROR_SUCCESS) return;
    if (on) {
        wchar_t exe[MAX_PATH], v[MAX_PATH + 4];
        GetModuleFileNameW(NULL, exe, MAX_PATH);
        _snwprintf(v, MAX_PATH + 4, L"\"%s\"", exe);
        RegSetValueExW(k, L"paddock_server", 0, REG_SZ, (const BYTE *)v, (DWORD)((wcslen(v) + 1) * sizeof(wchar_t)));
    } else {
        RegDeleteValueW(k, L"paddock_server");
    }
    RegCloseKey(k);
}

/* The key file lets paddock.exe open its window on this engine. */
static void key_write(void) {
    FILE *f = _wfopen(g_keyfile, L"wb");
    if (f) { fputs(g_token, f); fclose(f); }
}

/* Stops the engine and starts it again (another model file, or a fresh start). */
static void restart_server(void) {
    g_ready = 0;
    g_gen++;                           /* the old watcher's messages are stale from now */
    if (g_job) { TerminateJobObject(g_job, 0); CloseHandle(g_job); g_job = NULL; }
    if (g_server) { WaitForSingleObject(g_server, 15000); CloseHandle(g_server); g_server = NULL; }
    g_t0 = GetTickCount();
    tray_status(L"paddock server: avvio del motore\u2026");
    start_server();
    watch();
}

/* ----- the log window: the end of server.log, followed live ----- */
static HWND g_logw, g_loged;
static HFONT g_fmono;
static long long g_logsz = -1;

static void log_refresh(int force) {
    FILE *f = _wfopen(g_log, L"rb");
    if (!f) return;
    _fseeki64(f, 0, SEEK_END);
    long long sz = _ftelli64(f);
    if (!force && sz == g_logsz) { fclose(f); return; }
    g_logsz = sz;
    static char buf[256 * 1024];
    long long from = sz > (long long)sizeof buf - 1 ? sz - (long long)sizeof buf + 1 : 0;
    _fseeki64(f, from, SEEK_SET);
    size_t r = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    buf[r] = 0;
    char *start = buf;
    if (from) { char *nl = strchr(buf, '\n'); if (nl) start = nl + 1; }     /* from a whole line */
    /* the edit control wants CRLF */
    static char crlf[512 * 1024];
    size_t j = 0;
    for (char *p = start; *p && j < sizeof crlf - 2; p++) {
        if (*p == '\n' && (p == start || p[-1] != '\r')) crlf[j++] = '\r';
        crlf[j++] = *p;
    }
    crlf[j] = 0;
    static wchar_t w[512 * 1024];
    MultiByteToWideChar(CP_UTF8, 0, crlf, -1, w, (int)(sizeof w / sizeof w[0]));
    /* keep the reader's place unless they are at the end */
    SCROLLINFO si = {sizeof si, SIF_ALL};
    GetScrollInfo(g_loged, SB_VERT, &si);
    const int at_end = si.nPos + (int)si.nPage >= si.nMax - 1;
    const int first = (int)SendMessageW(g_loged, EM_GETFIRSTVISIBLELINE, 0, 0);
    SetWindowTextW(g_loged, w);
    if (at_end || force) SendMessageW(g_loged, WM_VSCROLL, SB_BOTTOM, 0);
    else SendMessageW(g_loged, EM_LINESCROLL, 0, first);
}

static LRESULT CALLBACK logproc(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_SIZE: MoveWindow(g_loged, 0, 0, LOWORD(l), HIWORD(l), TRUE); return 0;
    case WM_TIMER: log_refresh(0); return 0;
    case WM_CTLCOLORSTATIC: {
        HDC dc = (HDC)w;
        SetTextColor(dc, RGB(220, 220, 224));
        SetBkColor(dc, RGB(18, 18, 20));
        static HBRUSH br;
        if (!br) br = CreateSolidBrush(RGB(18, 18, 20));
        return (LRESULT)br;
    }
    case WM_CLOSE: KillTimer(h, 1); DestroyWindow(h); return 0;
    case WM_DESTROY: g_logw = NULL; g_logsz = -1; return 0;
    }
    return DefWindowProcW(h, m, w, l);
}

static void show_log(void) {
    if (g_logw) { ShowWindow(g_logw, SW_RESTORE); SetForegroundWindow(g_logw); return; }
    static int reg;
    if (!reg) {
        WNDCLASSW wc = {0};
        wc.lpfnWndProc = logproc;
        wc.hInstance = g_inst;
        wc.hIcon = LoadIconW(g_inst, MAKEINTRESOURCEW(1));
        wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
        wc.lpszClassName = L"paddock-log";
        RegisterClassW(&wc);
        reg = 1;
    }
    if (!g_fmono) g_fmono = font(L"Cascadia Mono", S(13), FW_NORMAL);
    wchar_t title[MAX_PATH + 32];
    _snwprintf(title, MAX_PATH + 32, L"paddock server: log (%s)", g_log);
    g_logw = CreateWindowExW(0, L"paddock-log", title, WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, S(980), S(600),
                             NULL, NULL, g_inst, NULL);
    g_loged = CreateWindowExW(0, L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_HSCROLL | ES_MULTILINE |
                              ES_READONLY | ES_AUTOVSCROLL | ES_AUTOHSCROLL, 0, 0, 10, 10, g_logw, NULL, g_inst, NULL);
    SendMessageW(g_loged, WM_SETFONT, (WPARAM)g_fmono, TRUE);
    SendMessageW(g_loged, EM_SETLIMITTEXT, 0, 0);
    RECT rc;
    GetClientRect(g_logw, &rc);
    MoveWindow(g_loged, 0, 0, rc.right, rc.bottom, TRUE);
    ShowWindow(g_logw, SW_SHOW);
    SetForegroundWindow(g_logw);
    log_refresh(1);
    SetTimer(g_logw, 1, 1000, NULL);
}

static DWORD WINAPI switch_ctx(LPVOID p) {
    const int n = (int)(INT_PTR)p;
    char body[64], out[1024];
    _snprintf(body, sizeof body, "{\"ctx\":%d}", n);
    int code = http("POST", "/api/ctx", body, out, sizeof out, 300000);
    PostMessageW(g_wnd, WM_CTXDONE, code == 200, n);
    return 0;
}

static void server_menu(void) {
    static char info[65536], stats[4096];
    char model[256] = "", variant[32] = "normal", th[16] = "auto", ef[16] = "auto";
    long ctx = 0, par = 0, decoding = 0;
    int avail = 0, cavail = 0, have = 0;
    if (g_ready && http("GET", "/api/info", NULL, info, sizeof info, 2000) == 200) {
        have = 1;
        json_str(info, "model", model, sizeof model);
        json_str(info, "variant", variant, sizeof variant);
        json_str(info, "api_thinking", th, sizeof th);
        json_str(info, "api_effort", ef, sizeof ef);
        ctx = json_int(info, "ctx", 0);
        par = json_int(info, "parallel", 0);
        avail = strstr(info, "\"uncensored_available\": true") != NULL;
        cavail = strstr(info, "\"cyber_available\": true") != NULL;
        if (http("GET", "/stats", NULL, stats, sizeof stats, 2000) == 200) decoding = json_int(stats, "decoding", 0);
    }
    const UINT ok = (have && !g_switching) ? 0 : MF_GRAYED;
    wchar_t line[400], wmodel[256];
    MultiByteToWideChar(CP_UTF8, 0, model, -1, wmodel, 256);
    HMENU m = CreatePopupMenu();
    if (have) {
        _snwprintf(line, 400, L"%s \u00b7 %s", wmodel, !strcmp(variant, "uncensored") ? L"uncensored" : !strcmp(variant, "cyber") ? L"cyber" : L"normale");
        AppendMenuW(m, MF_STRING | MF_GRAYED, 0, line);
        _snwprintf(line, 400, L"%sv1  \u00b7  contesto %ld  \u00b7  %ld in scrittura su %ld posti", g_url, ctx, decoding, par ? par : 1);
        AppendMenuW(m, MF_STRING | MF_GRAYED, 0, line);
    } else {
        _snwprintf(line, 400, g_switching ? L"Ricarico il motore\u2026" : L"Avvio del motore\u2026 %lu s", (GetTickCount() - g_t0) / 1000);
        AppendMenuW(m, MF_STRING | MF_GRAYED, 0, line);
    }
    AppendMenuW(m, MF_SEPARATOR, 0, NULL);

    HMENU mm = CreatePopupMenu();
    AppendMenuW(mm, MF_STRING | ok | ((avail || cavail) ? 0 : MF_GRAYED), ID_NORMAL, L"Normale");
    AppendMenuW(mm, MF_STRING | ok | (avail ? 0 : MF_GRAYED), ID_UNCENSORED, avail ? L"Uncensored" : L"Uncensored (manca l'overlay in paddock.ini)");
    AppendMenuW(mm, MF_STRING | ok | (cavail ? 0 : MF_GRAYED), ID_CYBER, cavail ? L"Cyber" : L"Cyber (manca l'overlay in paddock.ini)");
    if (have) CheckMenuRadioItem(mm, ID_NORMAL, ID_CYBER, !strcmp(variant, "uncensored") ? ID_UNCENSORED : !strcmp(variant, "cyber") ? ID_CYBER : ID_NORMAL, MF_BYCOMMAND);
    AppendMenuW(mm, MF_SEPARATOR, 0, NULL);
    AppendMenuW(mm, MF_STRING | (g_switching ? MF_GRAYED : 0), ID_PICKMODEL, L"Scegli un altro file GGUF\u2026");
    AppendMenuW(m, MF_POPUP, (UINT_PTR)mm, L"Modello");

    HMENU tm = CreatePopupMenu();
    for (int i = 0; i < 3; i++) AppendMenuW(tm, MF_STRING | ok, ID_THINK0 + i, THINK_L[i]);
    int ti = 0;
    for (int i = 0; i < 3; i++) if (!strcmp(th, THINKS[i])) ti = i;
    if (have) CheckMenuRadioItem(tm, ID_THINK0, ID_THINK0 + 2, ID_THINK0 + ti, MF_BYCOMMAND);
    AppendMenuW(m, MF_POPUP, (UINT_PTR)tm, L"Thinking");

    HMENU em = CreatePopupMenu();
    int ei = 0;
    for (int i = 0; i < 4; i++) if (!strcmp(ef, EFFORTS[i])) ei = i;
    for (int i = 0; i < 4; i++) AppendMenuW(em, MF_STRING | ok | (ti == 2 ? MF_GRAYED : 0), ID_EFFORT0 + i, EFFORT_L[i]);
    if (have) CheckMenuRadioItem(em, ID_EFFORT0, ID_EFFORT0 + 3, ID_EFFORT0 + ei, MF_BYCOMMAND);
    AppendMenuW(m, MF_POPUP, (UINT_PTR)em, L"Effort");

    HMENU cm = CreatePopupMenu();
    for (int i = 0; i < 4; i++) {
        _snwprintf(line, 400, L"%d token", CTXS[i]);
        AppendMenuW(cm, MF_STRING | ok, ID_CTX0 + i, line);
        if (have && CTXS[i] == ctx) CheckMenuRadioItem(cm, ID_CTX0, ID_CTX0 + 3, ID_CTX0 + i, MF_BYCOMMAND);
    }
    AppendMenuW(m, MF_POPUP, (UINT_PTR)cm, L"Contesto");
    AppendMenuW(m, MF_SEPARATOR, 0, NULL);
    AppendMenuW(m, MF_STRING, ID_LOG, L"Vedi il log");
    AppendMenuW(m, MF_STRING, ID_COPYAPI, L"Copia l'indirizzo dell'API");
    AppendMenuW(m, MF_STRING, ID_COPYCLAUDE, L"Copia il comando per Claude Code");
    wchar_t app[MAX_PATH];
    _snwprintf(app, MAX_PATH, L"%s\\paddock.exe", g_dir);
    AppendMenuW(m, MF_STRING | ((have && exists(app)) ? 0 : MF_GRAYED), ID_OPENAPP, L"Apri l'interfaccia di paddock");
    AppendMenuW(m, MF_SEPARATOR, 0, NULL);
    AppendMenuW(m, MF_STRING | (autostart_on() ? MF_CHECKED : 0), ID_AUTOSTART, L"Avvia con Windows");
    AppendMenuW(m, MF_STRING | (g_switching ? MF_GRAYED : 0), ID_RESTART, L"Riavvia il motore");
    AppendMenuW(m, MF_STRING, ID_QUIT, L"Esci e spegni il motore");

    POINT pt;
    GetCursorPos(&pt);
    SetForegroundWindow(g_wnd);
    int cmd = TrackPopupMenu(m, TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY, pt.x, pt.y, 0, g_wnd, NULL);
    DestroyMenu(m);           /* the submenus go with it */
    if (!cmd) return;
    const int cur = !strcmp(variant, "uncensored") ? ID_UNCENSORED : !strcmp(variant, "cyber") ? ID_CYBER : ID_NORMAL;
    if ((cmd == ID_NORMAL || cmd == ID_UNCENSORED || cmd == ID_CYBER) && cmd != cur) {
        g_switching = 1;
        tray_status(L"paddock server: cambio del modello\u2026");
        tray_tip(L"Cambio del modello", L"Ricarico il motore con l'altra variante: circa un minuto. Le richieste in corso finiscono prima.");
        CloseHandle(CreateThread(NULL, 0, switch_variant, cmd == ID_UNCENSORED ? "uncensored" : cmd == ID_CYBER ? "cyber" : "normal", 0, NULL));
    } else if (cmd == ID_PICKMODEL) {
        wchar_t model[MAX_PATH];
        if (pick_file(model, MAX_PATH)) {
            tray_tip(L"Cambio del file del modello", L"Riavvio il motore con il nuovo file.");
            restart_server();
        }
    } else if (cmd >= ID_THINK0 && cmd < ID_THINK0 + 3 || cmd >= ID_EFFORT0 && cmd < ID_EFFORT0 + 4) {
        char body[96];
        const char *t = cmd < ID_EFFORT0 ? THINKS[cmd - ID_THINK0] : th, *e = cmd >= ID_EFFORT0 ? EFFORTS[cmd - ID_EFFORT0] : ef;
        _snprintf(body, sizeof body, "{\"thinking\":\"%s\",\"effort\":\"%s\"}", t, e);
        if (http("POST", "/api/defaults", body, NULL, 0, 5000) != 200)
            tray_tip(L"Impostazione non riuscita", L"Il server non l'ha accettata: guarda il log.");
    } else if (cmd >= ID_CTX0 && cmd < ID_CTX0 + 4 && CTXS[cmd - ID_CTX0] != ctx) {
        g_switching = 1;
        tray_status(L"paddock server: cambio del contesto\u2026");
        tray_tip(L"Cambio del contesto", L"Ricarico il motore con il nuovo contesto: circa un minuto.");
        CloseHandle(CreateThread(NULL, 0, switch_ctx, (LPVOID)(INT_PTR)CTXS[cmd - ID_CTX0], 0, NULL));
    } else if (cmd == ID_LOG) {
        show_log();
    } else if (cmd == ID_COPYAPI) {
        wchar_t t[96];
        _snwprintf(t, 96, L"%sv1", g_url);
        copy_text(t);
        tray_tip(L"Indirizzo copiato", t);
    } else if (cmd == ID_COPYCLAUDE) {
        wchar_t t[400];
        _snwprintf(t, 400, L"$env:ANTHROPIC_BASE_URL=\"http://127.0.0.1:%d\"; $env:ANTHROPIC_AUTH_TOKEN=\"paddock\"; "
                           L"$env:ANTHROPIC_MODEL=\"qwen4\"; $env:ANTHROPIC_SMALL_FAST_MODEL=\"qwen4\"; "
                           L"$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=\"1\"; claude", g_port);
        copy_text(t);
        tray_tip(L"Comando copiato", L"Incollalo in PowerShell: Claude Code parte usando paddock.");
    } else if (cmd == ID_OPENAPP) {
        ShellExecuteW(NULL, L"open", app, NULL, g_dir, SW_SHOWNORMAL);
    } else if (cmd == ID_AUTOSTART) {
        autostart_set(!autostart_on());
    } else if (cmd == ID_RESTART) {
        restart_server();
    } else if (cmd == ID_QUIT) {
        g_quitting = 1;
        DestroyWindow(g_wnd);
    }
}

#endif

/* ---------- the loading window ---------- */
#define C_BG     RGB(14, 14, 16)
#define C_TEXT   RGB(240, 240, 240)
#define C_MUTED  RGB(150, 150, 156)
#define C_LINE   RGB(44, 44, 48)
#define C_ACCENT RGB(225, 6, 0)

static RECT close_rect(void) { RECT r = {WIN_W - S(40), S(10), WIN_W - S(12), S(38)}; return r; }

static void paint(HWND h) {
    PAINTSTRUCT ps;
    HDC wdc = BeginPaint(h, &ps);
    HDC dc = CreateCompatibleDC(wdc);
    HBITMAP bm = CreateCompatibleBitmap(wdc, WIN_W, WIN_H);
    HGDIOBJ obm = SelectObject(dc, bm);
    RECT all = {0, 0, WIN_W, WIN_H};
    HBRUSH bg = CreateSolidBrush(C_BG);
    FillRect(dc, &all, bg);
    DeleteObject(bg);
    SetBkMode(dc, TRANSPARENT);

    if (g_icon) DrawIconEx(dc, S(30), S(31), g_icon, S(48), S(48), 0, NULL, DI_NORMAL);
    SelectObject(dc, g_ftitle);
    SetTextColor(dc, C_TEXT);
    RECT rt = {S(90), S(30), WIN_W - S(50), S(80)};
    DrawTextW(dc, L"paddock", -1, &rt, DT_LEFT | DT_VCENTER | DT_SINGLELINE);

    RECT cr = close_rect();
    SelectObject(dc, g_ftext);
    SetTextColor(dc, C_MUTED);
    DrawTextW(dc, L"\u2715", -1, &cr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);

    wchar_t line1[160], line2[200];
    DWORD s = (GetTickCount() - g_t0) / 1000;
    _snwprintf(line1, 160, L"Avvio del motore di inferenza\u2026   %lu s", s);
    wcscpy(line2, L"Carica gli esperti in RAM e riempie la cache in VRAM: di solito 40-70 secondi.");
    SelectObject(dc, g_ftext);
    SetTextColor(dc, C_TEXT);
    RECT r1 = {S(32), S(100), WIN_W - S(32), S(126)};
    DrawTextW(dc, line1, -1, &r1, DT_LEFT | DT_SINGLELINE | DT_VCENTER);
    SelectObject(dc, g_fsmall);
    SetTextColor(dc, C_MUTED);
    RECT r2 = {S(32), S(128), WIN_W - S(32), S(172)};
    DrawTextW(dc, line2, -1, &r2, DT_LEFT | DT_WORDBREAK);

    RECT track = {S(32), S(186), WIN_W - S(32), S(190)};       /* indeterminate progress bar */
    HBRUSH tb = CreateSolidBrush(C_LINE);
    FillRect(dc, &track, tb); DeleteObject(tb);
    int tw = track.right - track.left, seg = tw / 4;
    int x = track.left + ((g_frame * S(6)) % (tw + seg)) - seg;
    RECT bar = {x < track.left ? track.left : x, track.top, x + seg > track.right ? track.right : x + seg, track.bottom};
    if (bar.right > bar.left) { HBRUSH ab = CreateSolidBrush(C_ACCENT); FillRect(dc, &bar, ab); DeleteObject(ab); }

    BitBlt(wdc, 0, 0, WIN_W, WIN_H, dc, 0, 0, SRCCOPY);
    SelectObject(dc, obm); DeleteObject(bm); DeleteDC(dc);
    EndPaint(h, &ps);
}

static LRESULT CALLBACK wndproc(HWND h, UINT m, WPARAM w, LPARAM l) {
    switch (m) {
    case WM_PAINT: paint(h); return 0;
    case WM_ERASEBKGND: return 1;
    case WM_TIMER: g_frame++; InvalidateRect(h, NULL, FALSE); return 0;
    case WM_NCHITTEST: {
        POINT p = {(short)LOWORD(l), (short)HIWORD(l)};
        ScreenToClient(h, &p);
        RECT cr = close_rect();
        return PtInRect(&cr, p) ? HTCLIENT : HTCAPTION;      /* drag the window anywhere */
    }
    case WM_LBUTTONUP: {
        POINT p = {(short)LOWORD(l), (short)HIWORD(l)};
        RECT cr = close_rect();
        if (PtInRect(&cr, p)) { g_quitting = 1; DestroyWindow(h); }
        return 0;
    }
    case WM_TRAY:
        switch (LOWORD(l)) {
#ifdef PADDOCK_SERVER
        case WM_LBUTTONUP: case NIN_SELECT: case NIN_KEYSELECT: case WM_CONTEXTMENU: case WM_RBUTTONUP:
            server_menu();             /* no window of its own: every click opens the menu */
            break;
#else
        case WM_LBUTTONUP: case WM_LBUTTONDBLCLK: case NIN_SELECT: case NIN_KEYSELECT:
            if (g_ready) open_ui(); else { ShowWindow(h, SW_SHOW); SetForegroundWindow(h); }
            break;
        case WM_CONTEXTMENU: case WM_RBUTTONUP:
            tray_menu();
            break;
#endif
        }
        return 0;
    case WM_SHOWUI:
#ifdef PADDOCK_SERVER
        server_menu();
#else
        if (g_ready) open_ui(); else { ShowWindow(h, SW_SHOW); SetForegroundWindow(h); }
#endif
        return 0;
    case WM_READY:
        if ((int)w != g_gen) return 0;
        g_ready = 1;
        g_phase = 1;
        KillTimer(h, 1);
        ShowWindow(h, SW_HIDE);
#ifdef PADDOCK_SERVER
        {
            wchar_t t[128];
            _snwprintf(t, 128, L"paddock server: acceso su %sv1", g_url);
            tray_status(t);
            _snwprintf(t, 128, L"L'API risponde su %sv1. Clic sull'icona per modello, thinking, log e altro.", g_url);
            tray_tip(L"paddock server è acceso", t);
        }
#else
        tray_status(L"paddock: motore acceso");
        open_ui();
#endif
        return 0;
    case WM_CTXDONE:
        g_switching = 0;
        tray_status(L"paddock: motore acceso");
        tray_tip(w ? L"Contesto cambiato" : L"Cambio non riuscito",
                 w ? L"Il motore è pronto con il nuovo contesto." : L"Il motore non ha cambiato contesto: guarda il log.");
        return 0;
    case WM_UIEXIT:
        /* The app window was closed: paddock stays in the tray, with the engine on. (If the browser quit within
           seconds, it handed the window over to a browser instance that was already open: nothing to do.) */
        CloseHandle((HANDLE)l);
        if (!g_quitting && !g_hinted && GetTickCount() - g_uit > 5000) {
            g_hinted = 1;
            tray_tip(L"paddock \u00e8 ancora acceso",
                     L"Il motore resta pronto qui. Clic sull'icona per riaprire, tasto destro per cambiare modello o uscire.");
        }
        return 0;
    case WM_VARIANT:
        g_switching = 0;
        tray_status(L"paddock: motore acceso");
        tray_tip(w ? L"Modello cambiato" : L"Cambio non riuscito",
                 w ? (l == 1 ? L"Ora risponde la variante uncensored." : l == 2 ? L"Ora risponde la variante cyber." : L"Ora risponde la variante normale.")
                   : L"Il motore non ha cambiato variante: guarda il log in %USERPROFILE%\\.paddock\\server.log.");
        return 0;
    case WM_GONE:
        /* the server exited after it was ready: the GUI's "spegni", or a crash */
        if ((int)w != g_gen) return 0;              /* the engine stopped by a restart */
#ifdef PADDOCK_SERVER
        if (!g_quitting) {
            static wchar_t tail[1700], msg[2200];
            log_tail(tail, 1700);
            _snwprintf(msg, 2200, L"Il motore si \u00e8 fermato.\n\nUltime righe di %s:\n\n%s", g_log, tail);
            MessageBoxW(NULL, msg, L"paddock server", MB_ICONERROR | MB_OK);
            g_quitting = 1;
            DestroyWindow(h);
        }
        return 0;
#endif
        if (!g_quitting) {
            if (ui_alive()) TerminateProcess(g_ui, 0);
            g_quitting = 1;
            appwin_destroy();
            DestroyWindow(h);
        }
        return 0;
    case WM_FAILED: {
        if ((int)w != g_gen) return 0;
        static wchar_t tail[1700], msg[2200];
        log_tail(tail, 1700);
        _snwprintf(msg, 2200, L"Il motore si \u00e8 fermato durante l'avvio.\n\nUltime righe di %s:\n\n%s", g_log, tail);
        ShowWindow(h, SW_HIDE);
        MessageBoxW(NULL, msg, L"paddock", MB_ICONERROR | MB_OK);
        g_quitting = 1;
        DestroyWindow(h);
        return 0;
    }
    case WM_DESTROY:
        Shell_NotifyIconW(NIM_DELETE, &g_nid);
        if (g_keyfile[0]) DeleteFileW(g_keyfile);
        appwin_destroy();
        if (ui_alive()) TerminateProcess(g_ui, 0);           /* the app window goes with the engine */
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, m, w, l);
}

static HFONT font(const wchar_t *face, int px, int weight) {
    return CreateFontW(-px, 0, 0, 0, weight, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                       CLEARTYPE_QUALITY, DEFAULT_PITCH, face);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE prev, PWSTR cmdline, int show) {
    (void)prev; (void)show;
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    CoInitializeEx(NULL, COINIT_APARTMENTTHREADED);
    int attach = 0;
    {   /* --debug [PORT]: the DevTools Protocol for tools/appctl.py. --attach PORT: only a window on a server that
           is already running (no tray, no second-instance check), for development */
        int argc = 0;
        wchar_t **argv = CommandLineToArgvW(cmdline && *cmdline ? cmdline : L"x", &argc);
        for (int i = 0; argv && i < argc; i++) {
            if (!wcscmp(argv[i], L"--debug")) g_debug = (i + 1 < argc && _wtoi(argv[i + 1]) > 0) ? _wtoi(argv[i + 1]) : 9333;
            if (!wcscmp(argv[i], L"--attach") && i + 1 < argc) attach = _wtoi(argv[i + 1]);
        }
        if (argv) LocalFree(argv);
    }
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);

    /* a second paddock.exe: ask the first one to show its window */
    g_inst = inst;
    HANDLE mtx = attach ? NULL : CreateMutexW(NULL, TRUE, MUTEX);
    if (!attach && GetLastError() == ERROR_ALREADY_EXISTS) {
        HWND other = FindWindowW(CLASS, NULL);
        if (other) {
            DWORD pid = 0;
            GetWindowThreadProcessId(other, &pid);
            AllowSetForegroundWindow(pid);
            PostMessageW(other, WM_SHOWUI, 0, 0);
        }
        return 0;
    }

    GetModuleFileNameW(NULL, g_dir, MAX_PATH);
    *wcsrchr(g_dir, L'\\') = 0;
    _snwprintf(g_ini, MAX_PATH, L"%s\\paddock.ini", g_dir);
    first_run_ini();
    wchar_t v[64];
    ini_get(L"port", L"8080", v, 64);
    g_port = attach > 0 ? attach : _wtoi(v) > 0 ? _wtoi(v) : 8080;
    _snwprintf(g_url, 64, L"http://127.0.0.1:%d/", g_port);
    wchar_t home[MAX_PATH], pd[MAX_PATH];
    GetEnvironmentVariableW(L"USERPROFILE", home, MAX_PATH);
    _snwprintf(pd, MAX_PATH, L"%s\\.paddock", home);
    CreateDirectoryW(pd, NULL);
    _snwprintf(g_log, MAX_PATH, L"%s\\server.log", pd);
    wchar_t keyfile[MAX_PATH];
    _snwprintf(keyfile, MAX_PATH, L"%s\\server.key", pd);

#ifdef PADDOCK_SERVER
    if (health()) {
        wchar_t m[300];
        _snwprintf(m, 300, L"Sulla porta %d risponde gi\u00e0 un motore paddock (forse paddock.exe): "
                           L"chiudilo prima di avviare paddock server, oppure cambia port= in paddock.ini.", g_port);
        MessageBoxW(NULL, m, L"paddock server", MB_ICONINFORMATION | MB_OK);
        return 0;
    }
#endif
    if (attach || health()) {  /* a server started by hand, or by paddock_server: just open a window on it */
        g_manual = 1;
        FILE *kf = _wfopen(keyfile, L"rb");              /* paddock_server's key, when it is that one */
        if (kf) {
            size_t r = fread(g_token, 1, sizeof g_token - 1, kf);
            fclose(kf);
            g_token[r] = 0;
            for (char *c = g_token; *c; c++) if (*c == '\r' || *c == '\n') { *c = 0; break; }
            MultiByteToWideChar(CP_ACP, 0, g_token, -1, g_wtoken, 64);
            /* a stale key (paddock_server crashed) is harmless: the server checks it */
        }
        app_create(inst);
        open_ui();
        if (g_native) {
            MSG msg;
            while (GetMessageW(&msg, NULL, 0, 0) > 0) { TranslateMessage(&msg); DispatchMessageW(&msg); }
            appwin_destroy();
        }
        return 0;
    }

    {   /* a new key at every start */
        unsigned char rnd[24];
        BCryptGenRandom(NULL, rnd, sizeof rnd, BCRYPT_USE_SYSTEM_PREFERRED_RNG);
        for (int i = 0; i < 24; i++) _snprintf(g_token + 2 * i, 3, "%02x", rnd[i]);
        MultiByteToWideChar(CP_ACP, 0, g_token, -1, g_wtoken, 64);
    }
#ifdef PADDOCK_SERVER
    wcscpy(g_keyfile, keyfile);
    key_write();
#endif

    g_t0 = GetTickCount();
    g_sc = GetDpiForSystem() / 96.0;
    g_icon = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, S(48), S(48), 0);
    g_icon_small = (HICON)LoadImageW(inst, MAKEINTRESOURCEW(1), IMAGE_ICON, GetSystemMetrics(SM_CXSMICON),
                                     GetSystemMetrics(SM_CYSMICON), 0);
    g_ftitle = font(L"Segoe UI", S(30), FW_BOLD);
    g_ftext = font(L"Segoe UI", S(16), FW_NORMAL);
    g_fsmall = font(L"Segoe UI", S(13), FW_NORMAL);
    WNDCLASSW wc = {0};
    wc.style = CS_DROPSHADOW;
    wc.lpfnWndProc = wndproc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hCursor = LoadCursorW(NULL, IDC_ARROW);
    wc.lpszClassName = CLASS;
    RegisterClassW(&wc);
    RECT wa;
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &wa, 0);
    g_wnd = CreateWindowExW(WS_EX_APPWINDOW, wc.lpszClassName, L"paddock", WS_POPUP | WS_SYSMENU | WS_MINIMIZEBOX,
                            wa.left + (wa.right - wa.left - WIN_W) / 2, wa.top + (wa.bottom - wa.top - WIN_H) / 2,
                            WIN_W, WIN_H, NULL, NULL, inst, NULL);
    SendMessageW(g_wnd, WM_SETICON, ICON_BIG, (LPARAM)wc.hIcon);
    SendMessageW(g_wnd, WM_SETICON, ICON_SMALL, (LPARAM)g_icon_small);
#ifdef PADDOCK_SERVER
    tray_add();                /* no loading window: the tray says what it is doing */
    tray_tip(L"paddock server si avvia", L"Carico il modello: di solito 40-70 secondi. Clic sull'icona per il log.");
    start_server();
#else
    ShowWindow(g_wnd, SW_SHOW);
    UpdateWindow(g_wnd);
    tray_add();

    start_server();
    app_create(inst);          /* WebView2 starts while the model loads: the window is ready when the engine is */
    SetTimer(g_wnd, 1, 33, NULL);
#endif
    watch();

    MSG msg;
    while (GetMessageW(&msg, NULL, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    /* leaving: closing the job stops the server and its children */
    if (g_job) CloseHandle(g_job);
    if (mtx) CloseHandle(mtx);
    return 0;
}
