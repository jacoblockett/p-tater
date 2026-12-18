#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include <windows.h>
#include <shellapi.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>

#ifdef PTATER_CONSOLE
static const wchar_t *kPyTargetName = L"python.exe";
#else
static const wchar_t *kPyTargetName = L"pythonw.exe";
#endif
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

static int file_exists_w(const wchar_t *path) {
    if (!path || !path[0]) {
        return 0;
    }
    DWORD attrs = GetFileAttributesW(path);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

static void adjust_python_variant(wchar_t *path, DWORD cap) {
    size_t len = wcslen(path);
#ifdef PTATER_CONSOLE
    const wchar_t *from_suffix = L"pythonw.exe";
    const wchar_t *to_suffix = L"python.exe";
#else
    const wchar_t *from_suffix = L"python.exe";
    const wchar_t *to_suffix = L"pythonw.exe";
#endif
    size_t from_len = wcslen(from_suffix);
    size_t to_len = wcslen(to_suffix);
    if (len > from_len && len < 2048) {
        size_t prefix_len = len - from_len;
        if (prefix_len + to_len < 2048 && _wcsicmp(path + prefix_len, from_suffix) == 0) {
            wchar_t candidate[2048];
            if (wcscpy_s(candidate, 2048, path) != 0) {
                return;
            }
            if (wcscpy_s(candidate + prefix_len, 2048 - prefix_len, to_suffix) != 0) {
                return;
            }
            if (file_exists_w(candidate)) {
                wcscpy_s(path, cap, candidate);
            }
        }
    }
}

static int try_candidate_path(const wchar_t *raw_path, wchar_t *out, DWORD cap) {
    if (!raw_path || !raw_path[0]) {
        return 0;
    }
    wchar_t candidate[2048];
    if (wcscpy_s(candidate, 2048, raw_path) != 0) {
        return 0;
    }
    adjust_python_variant(candidate, 2048);
    if (file_exists_w(candidate)) {
        return wcscpy_s(out, cap, candidate) == 0;
    }
    return 0;
}

static int read_python_path_file(const wchar_t *exe_dir, wchar_t *out, DWORD cap) {
    wchar_t cfg_path[2048];
    if (swprintf_s(cfg_path, 2048, L"%ls\\python_path.txt", exe_dir) < 0) {
        return 0;
    }
    HANDLE fh = CreateFileW(cfg_path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) {
        return 0;
    }

    char buf[2048];
    DWORD read_bytes = 0;
    BOOL ok = ReadFile(fh, buf, sizeof(buf) - 1, &read_bytes, NULL);
    CloseHandle(fh);
    if (!ok || read_bytes == 0) {
        return 0;
    }
    buf[read_bytes] = '\0';

    char *start = buf;
    if ((unsigned char)start[0] == 0xEF && (unsigned char)start[1] == 0xBB && (unsigned char)start[2] == 0xBF) {
        start += 3;
    }
    while (*start == ' ' || *start == '\t' || *start == '\r' || *start == '\n') {
        ++start;
    }
    char *end = start;
    while (*end && *end != '\r' && *end != '\n') {
        ++end;
    }
    while (end > start && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '"')) {
        --end;
    }
    if (*start == '"') {
        ++start;
    }
    *end = '\0';
    if (!*start) {
        return 0;
    }

    wchar_t wpath[2048];
    int conv = MultiByteToWideChar(CP_UTF8, 0, start, -1, wpath, 2048);
    if (conv <= 0) {
        return 0;
    }
    return try_candidate_path(wpath, out, cap);
}

static int resolve_python_exe(const wchar_t *exe_dir, wchar_t *out, DWORD cap) {
    wchar_t probe[2048];

    // 1. Explicit environment override
    DWORD env_len = GetEnvironmentVariableW(L"PTATER_PYTHON", probe, 2048);
    if (env_len > 0 && env_len < 2048 && try_candidate_path(probe, out, cap)) {
        return 1;
    }

    // 2. Installed python_path.txt next to P-Tater.exe
    if (read_python_path_file(exe_dir, out, cap)) {
        return 1;
    }

    // 3. Local .venv or venv next to P-Tater.exe
    const wchar_t *venv_dirs[] = {L".venv", L"venv"};
    for (int i = 0; i < 2; ++i) {
        if (swprintf_s(probe, 2048, L"%ls\\%ls\\Scripts\\%ls", exe_dir, venv_dirs[i], kPyTargetName) >= 0
            && try_candidate_path(probe, out, cap)) {
            return 1;
        }
        if (swprintf_s(probe, 2048, L"%ls\\%ls\\Scripts\\python.exe", exe_dir, venv_dirs[i]) >= 0
            && try_candidate_path(probe, out, cap)) {
            return 1;
        }
    }

    // 4. Active CONDA_PREFIX or standard p-tater Conda locations
    env_len = GetEnvironmentVariableW(L"CONDA_PREFIX", probe, 1900);
    if (env_len > 0 && env_len < 1900) {
        wchar_t conda_py[2048];
        if (swprintf_s(conda_py, 2048, L"%ls\\%ls", probe, kPyTargetName) >= 0
            && try_candidate_path(conda_py, out, cap)) {
            return 1;
        }
    }

    wchar_t user_profile[1024];
    DWORD up_len = GetEnvironmentVariableW(L"USERPROFILE", user_profile, 1024);
    if (up_len > 0 && up_len < 1024) {
        const wchar_t *conda_subpaths[] = {
            L".conda\\envs\\p-tater",
            L"miniconda3\\envs\\p-tater",
            L"anaconda3\\envs\\p-tater",
        };
        for (int i = 0; i < 3; ++i) {
            if (swprintf_s(probe, 2048, L"%ls\\%ls\\%ls", user_profile, conda_subpaths[i], kPyTargetName) >= 0
                && try_candidate_path(probe, out, cap)) {
                return 1;
            }
        }
    }

    // 5. System PATH lookup
    if (SearchPathW(NULL, kPyTargetName, NULL, cap, out, NULL) > 0) {
        return 1;
    }
    if (SearchPathW(NULL, L"python.exe", NULL, cap, out, NULL) > 0) {
        adjust_python_variant(out, cap);
        return 1;
    }

    return 0;
}

static int append_wchar(wchar_t *dst, size_t cap, size_t *pos, wchar_t ch) {
    if (*pos + 1 >= cap) {
        return 0;
    }
    dst[*pos] = ch;
    (*pos)++;
    dst[*pos] = L'\0';
    return 1;
}

static int build_quoted_args(wchar_t *dst, size_t cap, int argc, wchar_t **argv) {
    size_t pos = 0;
    if (cap == 0) {
        return 0;
    }
    dst[0] = L'\0';
    for (int i = 1; i < argc; ++i) {
        const wchar_t *arg = argv[i] ? argv[i] : L"";
        if (!append_wchar(dst, cap, &pos, L' ') || !append_wchar(dst, cap, &pos, L'"')) {
            return 0;
        }
        size_t j = 0;
        while (arg[j] != L'\0') {
            size_t bs = 0;
            while (arg[j] == L'\\') {
                ++bs;
                ++j;
            }
            if (arg[j] == L'\0') {
                for (size_t k = 0; k < bs * 2; ++k) {
                    if (!append_wchar(dst, cap, &pos, L'\\')) {
                        return 0;
                    }
                }
                break;
            } else if (arg[j] == L'"') {
                for (size_t k = 0; k < bs * 2 + 1; ++k) {
                    if (!append_wchar(dst, cap, &pos, L'\\')) {
                        return 0;
                    }
                }
                if (!append_wchar(dst, cap, &pos, L'"')) {
                    return 0;
                }
                ++j;
            } else {
                for (size_t k = 0; k < bs; ++k) {
                    if (!append_wchar(dst, cap, &pos, L'\\')) {
                        return 0;
                    }
                }
                if (!append_wchar(dst, cap, &pos, arg[j])) {
                    return 0;
                }
                ++j;
            }
        }
        if (!append_wchar(dst, cap, &pos, L'"')) {
            return 0;
        }
    }
    return 1;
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

    wchar_t exe_dir[1024];
    get_exe_dir(exe_dir, 1024);
    SetCurrentDirectoryW(exe_dir);

    wchar_t py_exe[2048];
    if (!resolve_python_exe(exe_dir, py_exe, 2048)) {
#ifdef PTATER_CONSOLE
        fwprintf(stderr, L"Python environment for P-Tater was not found.\nCreate the p-tater Conda environment or .venv, set PTATER_PYTHON, or add python_path.txt next to P-Tater.exe.\n");
#else
        MessageBoxW(
            NULL,
            L"Could not locate a Python environment for P-Tater.\n\nSet PTATER_PYTHON, create a local .venv or p-tater Conda environment, or place python_path.txt next to P-Tater.exe.",
            L"P-Tater Launch Error",
            MB_OK | MB_ICONERROR
        );
#endif
        return 1;
    }

    wchar_t extra_args[4096];
    if (!build_quoted_args(extra_args, 4096, argc, argv)) {
#ifdef PTATER_CONSOLE
        fwprintf(stderr, L"Command line arguments exceed launcher buffer limit.\n");
#else
        MessageBoxW(NULL, L"Command line arguments exceed launcher buffer limit.", L"P-Tater Launch Error", MB_OK | MB_ICONERROR);
#endif
        return 1;
    }

    wchar_t cmdline[8192];
    if (swprintf_s(cmdline, 8192, L"\"%ls\" -m ptater%ls", py_exe, extra_args) < 0) {
#ifdef PTATER_CONSOLE
        fwprintf(stderr, L"Command line exceeds maximum launcher length.\n");
#else
        MessageBoxW(NULL, L"Command line exceeds maximum launcher length.", L"P-Tater Launch Error", MB_OK | MB_ICONERROR);
#endif
        return 1;
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);

#ifdef PTATER_CONSOLE
    BOOL inherit_handles = TRUE;
#else
    BOOL inherit_handles = FALSE;
#endif

    BOOL ok = CreateProcessW(
        py_exe,
        cmdline,
        NULL,
        NULL,
        inherit_handles,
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
        wchar_t msg[2560];
        if (swprintf_s(msg, 2560, L"Failed to start P-Tater (error %lu).\nResolved Python:\n%ls", err, py_exe) < 0) {
            wcscpy_s(msg, 2560, L"Failed to start P-Tater.");
        }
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
