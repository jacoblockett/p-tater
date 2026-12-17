#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <wchar.h>

static const wchar_t *kPythonGui = L"C:\\Users\\jacob\\.conda\\envs\\p-tater\\pythonw.exe";
static const wchar_t *kPythonConsole = L"C:\\Users\\jacob\\.conda\\envs\\p-tater\\python.exe";
static const wchar_t *kMutexName = L"Local\\PTaterDictationSingleInstance";

static void get_exe_dir(wchar_t *out, DWORD cap) {
    DWORD len = GetModuleFileNameW(NULL, out, cap);
    if (len == 0 || len >= cap) {
        wcscpy_s(out, cap, L".");
        return;
    }
    for (DWORD i = len; i > 0; --i) {
        if (out[i - 1] == L'\\' || out[i - 1] == L'/') {
            out[i - 1] = L'\0';
            break;
        }
    }
}

static void build_quoted_args(wchar_t *dst, size_t cap, int argc, wchar_t **argv) {
    dst[0] = L'\0';
    for (int i = 1; i < argc; ++i) {
        wcscat_s(dst, cap, L" \"");
        wcscat_s(dst, cap, argv[i]);
        wcscat_s(dst, cap, L"\"");
    }
}

static int is_already_running(void) {
    HANDLE existing = OpenMutexW(SYNCHRONIZE, FALSE, kMutexName);
    if (existing != NULL) {
        CloseHandle(existing);
        return 1;
    }
    return 0;
}

static int run_launcher(int argc, wchar_t **argv) {
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");

#ifndef PTATER_CONSOLE
    if (is_already_running()) {
        return 0;
    }
#else
    if (argc <= 1 && is_already_running()) {
        fwprintf(stderr, L"P-Tater is already running.\n");
        return 0;
    }
#endif

    wchar_t exe_dir[MAX_PATH];
    get_exe_dir(exe_dir, MAX_PATH);
    SetCurrentDirectoryW(exe_dir);

    wchar_t extra_args[4096];
    build_quoted_args(extra_args, 4096, argc, argv);

#ifdef PTATER_CONSOLE
    const wchar_t *py_exe = kPythonConsole;
#else
    const wchar_t *py_exe = kPythonGui;
#endif

    wchar_t cmdline[8192];
    swprintf_s(cmdline, 8192, L"\"%ls\" -m ptater%ls", py_exe, extra_args);

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);

    BOOL ok = CreateProcessW(
        py_exe,
        cmdline,
        NULL,
        NULL,
        TRUE,
        0,
        NULL,
        exe_dir,
        &si,
        &pi
    );

    if (!ok) {
        DWORD err = GetLastError();
#ifdef PTATER_CONSOLE
        fwprintf(stderr, L"Failed to start P-Tater (%lu). Python: %ls\n", err, py_exe);
#else
        wchar_t msg[512];
        swprintf_s(msg, 512, L"Failed to start P-Tater (error %lu).\nExpected Python at:\n%ls", err, py_exe);
        MessageBoxW(NULL, msg, L"P-Tater Launch Error", MB_OK | MB_ICONERROR);
#endif
        return 1;
    }

    DWORD exit_code = 0;
#ifdef PTATER_CONSOLE
    WaitForSingleObject(pi.hProcess, INFINITE);
    GetExitCodeProcess(pi.hProcess, &exit_code);
#endif

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int)exit_code;
}

#ifdef PTATER_CONSOLE
int main(void) {
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    int rc = run_launcher(argc, argv);
    if (argv) LocalFree(argv);
    return rc;
}
#else
int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, LPSTR lpCmdLine, int nCmdShow) {
    (void)hInstance;
    (void)hPrevInstance;
    (void)lpCmdLine;
    (void)nCmdShow;
    int argc = 0;
    wchar_t **argv = CommandLineToArgvW(GetCommandLineW(), &argc);
    int rc = run_launcher(argc, argv);
    if (argv) LocalFree(argv);
    return rc;
}
#endif
