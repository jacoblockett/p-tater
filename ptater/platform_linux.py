"""Linux display-server (Wayland and X11) targeting, clipboard, and paste helpers."""

from __future__ import annotations

import atexit
from collections.abc import Callable, Mapping
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Any


def detect_display_server(env: Mapping[str, str] | None = None) -> str:
    """Detect whether the current Linux desktop session runs Wayland or X11."""
    source = env if env is not None else os.environ
    session_type = str(source.get("XDG_SESSION_TYPE") or "").strip().lower()
    if session_type in ("wayland", "x11"):
        return session_type
    if source.get("WAYLAND_DISPLAY"):
        return "wayland"
    if source.get("DISPLAY"):
        return "x11"
    return "unknown"


def _has_x11_fallback(env: Mapping[str, str] | None = None) -> bool:
    source = env if env is not None else os.environ
    return bool(source.get("DISPLAY"))


def build_clipboard_read_cmd(
    session_type: str,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: Mapping[str, str] | None = None,
) -> list[str] | None:
    """Build the command to read plain text from the desktop clipboard."""
    if session_type == "wayland":
        if which_fn("wl-paste"):
            return ["wl-paste", "--no-newline", "--type", "text/plain"]
        if not _has_x11_fallback(env):
            return None
    if which_fn("xclip"):
        return ["xclip", "-selection", "clipboard", "-o"]
    if which_fn("xsel"):
        return ["xsel", "--clipboard", "--output"]
    return None


def build_clipboard_write_cmd(
    session_type: str,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: Mapping[str, str] | None = None,
) -> list[str] | None:
    """Build the command to write plain text to the desktop clipboard."""
    if session_type == "wayland":
        if which_fn("wl-copy"):
            return ["wl-copy"]
        if not _has_x11_fallback(env):
            return None
    if which_fn("xclip"):
        return ["xclip", "-selection", "clipboard", "-i"]
    if which_fn("xsel"):
        return ["xsel", "--clipboard", "--input"]
    return None


def build_paste_cmds(
    session_type: str,
    *,
    is_terminal: bool = False,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: Mapping[str, str] | None = None,
) -> list[list[str]]:
    """Return ordered keystroke simulation commands for Ctrl+V (or Ctrl+Shift+V in terminals)."""
    ydotool_cmd = (
        ["ydotool", "key", "29:1", "42:1", "47:1", "47:0", "42:0", "29:0"]
        if is_terminal
        else ["ydotool", "key", "29:1", "47:1", "47:0", "29:0"]
    )
    wtype_cmd = (
        ["wtype", "-M", "ctrl", "-M", "shift", "-k", "v", "-m", "shift", "-m", "ctrl"]
        if is_terminal
        else ["wtype", "-M", "ctrl", "-k", "v", "-m", "ctrl"]
    )
    xdotool_cmd = ["xdotool", "key", "--clearmodifiers", "ctrl+shift+v" if is_terminal else "ctrl+v"]

    cmds: list[list[str]] = []
    if session_type == "wayland":
        if which_fn("ydotool"):
            cmds.append(ydotool_cmd)
        if which_fn("wtype"):
            cmds.append(wtype_cmd)
        if _has_x11_fallback(env) and which_fn("xdotool"):
            cmds.append(xdotool_cmd)
        return cmds

    if which_fn("xdotool"):
        cmds.append(xdotool_cmd)
    if which_fn("ydotool"):
        cmds.append(ydotool_cmd)
    return cmds


def build_paste_cmd(
    session_type: str,
    *,
    is_terminal: bool = False,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: Mapping[str, str] | None = None,
) -> list[str] | None:
    """Return the highest-priority keystroke simulation command for Ctrl+V."""
    cmds = build_paste_cmds(
        session_type,
        is_terminal=is_terminal,
        which_fn=which_fn,
        env=env,
    )
    return cmds[0] if cmds else None


def _can_connect_unix_socket(sock_path: str) -> bool:
    if not hasattr(socket, "AF_UNIX"):
        return False
    try:
        if not Path(sock_path).is_socket():
            return False
    except OSError:
        return False
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(0.15)
        sock.connect(sock_path)
        return True
    except OSError:
        return False
    finally:
        try:
            sock.close()
        except OSError:
            pass


def is_ydotoold_running(env: Mapping[str, str] | None = None) -> bool:
    """Check if the ydotoold daemon or its socket is live and accepting connections."""
    source = env if env is not None else os.environ
    socket_candidates: list[str] = []
    if source.get("YDOTOOL_SOCKET"):
        socket_candidates.append(str(source["YDOTOOL_SOCKET"]))
    if hasattr(os, "getuid"):
        socket_candidates.append(f"/run/user/{os.getuid()}/.ydotool_socket")
    socket_candidates.append("/tmp/.ydotool_socket")
    for sock in socket_candidates:
        if _can_connect_unix_socket(sock):
            return True
    if shutil.which("pgrep"):
        try:
            proc = subprocess.run(
                ["pgrep", "-x", "ydotoold"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=0.5,
                check=False,
            )
            return proc.returncode == 0
        except Exception:
            pass
    return False


def _has_readable_evdev_input() -> bool:
    try:
        import evdev
    except ImportError:
        return False
    try:
        for dev_path in evdev.list_devices():
            try:
                dev = evdev.InputDevice(dev_path)
            except OSError:
                continue
            try:
                caps = dev.capabilities(verbose=False)
                if set(caps.get(1, ())) & {29, 97, 30}:
                    return True
            finally:
                dev.close()
    except OSError:
        return False
    return False


def probe_linux_tools(
    which_fn: Callable[[str], str | None] = shutil.which,
    env: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Inspect Linux session type and available clipboard, paste, window, and evdev tools."""
    session = detect_display_server(env)
    read_cmd = build_clipboard_read_cmd(session, which_fn=which_fn, env=env)
    write_cmd = build_clipboard_write_cmd(session, which_fn=which_fn, env=env)
    paste_cmd = build_paste_cmd(session, which_fn=which_fn, env=env)
    window_tool = "xdotool" if (session == "x11" and which_fn("xdotool")) else None

    try:
        import evdev  # noqa: F401
        evdev_available = True
    except ImportError:
        evdev_available = False

    return {
        "session_type": session,
        "clipboard_read_tool": read_cmd[0] if read_cmd else None,
        "clipboard_write_tool": write_cmd[0] if write_cmd else None,
        "paste_tool": paste_cmd[0] if paste_cmd else None,
        "window_tool": window_tool,
        "evdev_available": evdev_available,
        "input_readable": _has_readable_evdev_input() if evdev_available else False,
        "ydotoold_running": is_ydotoold_running(env=env) if (paste_cmd and paste_cmd[0] == "ydotool") else None,
    }


def read_clipboard_text(
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Read clipboard text via wl-paste/xclip/xsel or Qt clipboard fallback."""
    session = detect_display_server(env)
    cmd = build_clipboard_read_cmd(session, which_fn=which_fn, env=env)
    if cmd is not None:
        try:
            proc = run_fn(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=1.0,
                check=False,
            )
            if proc.returncode == 0:
                return str(proc.stdout)
            return None
        except Exception:
            return None

    try:
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.instance() is not None:
            clip = QGuiApplication.clipboard()
            if clip is not None:
                return clip.text()
    except Exception:
        pass
    return None


_CLIPBOARD_PROCS: list[Any] = []


def _reap_clipboard_procs() -> None:
    still_alive: list[Any] = []
    for proc in _CLIPBOARD_PROCS:
        try:
            if proc.poll() is None:
                still_alive.append(proc)
        except Exception:
            pass
    _CLIPBOARD_PROCS[:] = still_alive


def reap_all_clipboard_procs() -> None:
    """Terminate and reap any lingering background clipboard helper processes on shutdown."""
    for proc in list(_CLIPBOARD_PROCS):
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=0.5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    _CLIPBOARD_PROCS.clear()


atexit.register(reap_all_clipboard_procs)


def write_clipboard_text(
    text: str,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    run_fn: Callable[..., Any] = subprocess.run,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Write text to the Linux clipboard cleanly without hanging on background clipboard forks."""
    session = detect_display_server(env)
    cmd = build_clipboard_write_cmd(session, which_fn=which_fn, env=env)
    if cmd is not None:
        try:
            if cmd[0] in ("wl-copy", "xclip"):
                _reap_clipboard_procs()
                proc = popen_fn(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    close_fds=True,
                )
                if proc.stdin is not None:
                    proc.stdin.write(text.encode("utf-8"))
                    proc.stdin.flush()
                    proc.stdin.close()
                time.sleep(0.03)
                rc = proc.poll()
                if rc is None:
                    _CLIPBOARD_PROCS.append(proc)
                return rc is None or rc == 0

            res = run_fn(
                cmd,
                input=text.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
                check=False,
            )
            return res.returncode == 0
        except Exception:
            return False

    try:
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.instance() is not None:
            clip = QGuiApplication.clipboard()
            if clip is not None:
                clip.setText(text)
                return True
    except Exception:
        pass
    return False


def paste_text_preserving_clipboard(
    text: str,
    *,
    is_terminal: bool = False,
    read_clip_fn: Callable[[], str | None] | None = None,
    write_clip_fn: Callable[[str], bool] | None = None,
    run_fn: Callable[..., Any] = subprocess.run,
    which_fn: Callable[[str], str | None] = shutil.which,
    env: Mapping[str, str] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> bool:
    """Save clipboard text, paste new text via ydotool/wtype/xdotool, and restore clipboard."""
    reader = read_clip_fn or (lambda: read_clipboard_text(which_fn=which_fn, run_fn=run_fn, env=env))
    writer = write_clip_fn or (lambda val: write_clipboard_text(val, which_fn=which_fn, run_fn=run_fn, env=env))

    session = detect_display_server(env)
    paste_cmds = build_paste_cmds(session, is_terminal=is_terminal, which_fn=which_fn, env=env)
    if not paste_cmds:
        return False

    prev_text = reader()
    if not writer(text):
        return False

    sleep_fn(0.03)
    ok = False
    for paste_cmd in paste_cmds:
        try:
            res = run_fn(
                paste_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            if getattr(res, "returncode", 1) == 0:
                ok = True
                break
        except Exception:
            continue

    sleep_fn(0.16)
    if prev_text is not None:
        writer(prev_text)
    return ok


def get_monitor_work_rect_for_window_rect(
    win_rect: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    """Return available monitor work area containing the center of an X11 window rect."""
    if win_rect is None:
        return None
    try:
        from PySide6.QtCore import QPoint
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.instance() is None:
            return None
        left, top, right, bottom = win_rect
        center = QPoint((left + right) // 2, (top + bottom) // 2)
        screen = QGuiApplication.screenAt(center) or QGuiApplication.primaryScreen()
        if screen is None:
            return None
        g = screen.availableGeometry()
        return (int(g.left()), int(g.top()), int(g.right()) + 1, int(g.bottom()) + 1)
    except Exception:
        return None


def get_cursor_monitor_work_rect() -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) of the monitor work area under the cursor via Qt."""
    try:
        from PySide6.QtGui import QCursor, QGuiApplication

        if QGuiApplication.instance() is None:
            return None
        pos = QCursor.pos()
        screen = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        if screen is None:
            return None
        g = screen.availableGeometry()
        return (int(g.left()), int(g.top()), int(g.right()) + 1, int(g.bottom()) + 1)
    except Exception:
        return None


def _run_xdotool_str(*args: str) -> str:
    try:
        proc = subprocess.run(
            ["xdotool", *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=0.5,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def get_window_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) for an X11 window id when xdotool is available."""
    if hwnd <= 1 or not shutil.which("xdotool"):
        return None
    out = _run_xdotool_str("getwindowgeometry", "--shell", str(hwnd))
    if not out:
        return None
    vals: dict[str, int] = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                vals[k.strip()] = int(v.strip())
            except ValueError:
                pass
    if all(k in vals for k in ("X", "Y", "WIDTH", "HEIGHT")):
        x, y, w, h = vals["X"], vals["Y"], vals["WIDTH"], vals["HEIGHT"]
        return (x, y, x + w, y + h)
    return None


def get_monitor_work_rect(hwnd: int) -> tuple[int, int, int, int] | None:
    if hwnd > 1 and detect_display_server() == "x11":
        win_rect = get_window_rect(hwnd)
        work = get_monitor_work_rect_for_window_rect(win_rect)
        if work is not None:
            return work
    return get_cursor_monitor_work_rect()


def _proc_name_for_pid(pid_str: str) -> str:
    if not pid_str.isdigit():
        return ""
    comm = Path(f"/proc/{pid_str}/comm")
    try:
        if comm.is_file():
            return comm.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    return ""


def _find_sway_focused(node: dict[str, Any]) -> dict[str, Any] | None:
    if node.get("focused") and (node.get("app_id") or node.get("window_properties")):
        return node
    for child in node.get("nodes") or ():
        if isinstance(child, dict):
            found = _find_sway_focused(child)
            if found is not None:
                return found
    for child in node.get("floating_nodes") or ():
        if isinstance(child, dict):
            found = _find_sway_focused(child)
            if found is not None:
                return found
    return None


def _probe_wayland_active_window() -> tuple[str, str] | None:
    """Query Hyprland or Sway IPC for the focused Wayland window app class and title."""
    try:
        if os.environ.get("HYPRLAND_INSTANCE_SIGNATURE") and shutil.which("hyprctl"):
            proc = subprocess.run(
                ["hyprctl", "activewindow", "-j"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=0.25,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout)
                if isinstance(data, dict):
                    proc_name = str(data.get("class") or data.get("initialClass") or "").strip()
                    title = str(data.get("title") or "").strip()
                    if proc_name:
                        return proc_name, title
        elif os.environ.get("SWAYSOCK") and shutil.which("swaymsg"):
            proc = subprocess.run(
                ["swaymsg", "-t", "get_tree"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=0.25,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                tree = json.loads(proc.stdout)
                if isinstance(tree, dict):
                    node = _find_sway_focused(tree)
                    if node is not None:
                        props = node.get("window_properties") or {}
                        proc_name = str(node.get("app_id") or props.get("class") or "").strip()
                        title = str(node.get("name") or "").strip()
                        if proc_name:
                            return proc_name, title
    except Exception:
        pass
    return None


def capture_focused_target(
    snapshot_cls: type[Any],
    friendly_name_fn: Callable[[str], str],
    terminal_procs: frozenset[str],
):
    """Capture active window metadata on X11 via xdotool or Wayland compositor probe/sentinel."""
    del terminal_procs
    session = detect_display_server()
    monitor_rect = get_cursor_monitor_work_rect()

    if session == "x11" and shutil.which("xdotool"):
        wid_str = _run_xdotool_str("getactivewindow")
        if wid_str.isdigit():
            wid = int(wid_str)
            title = _run_xdotool_str("getwindowname", wid_str)
            pid_str = _run_xdotool_str("getwindowpid", wid_str)
            proc_name = _proc_name_for_pid(pid_str)
            app_name = friendly_name_fn(proc_name) if proc_name else "Active Window"
            win_rect = get_window_rect(wid)
            win_monitor_rect = get_monitor_work_rect_for_window_rect(win_rect) or monitor_rect
            return snapshot_cls(
                hwnd=wid,
                process_name=proc_name,
                app_name=app_name,
                window_title=title,
                monitor_work_rect=win_monitor_rect,
                window_rect=win_rect,
                is_text_input=True,
            )

    if session == "wayland":
        wl_info = _probe_wayland_active_window()
        if wl_info is not None:
            proc_name, title = wl_info
            return snapshot_cls(
                hwnd=1,
                process_name=proc_name,
                app_name=friendly_name_fn(proc_name),
                window_title=title,
                monitor_work_rect=monitor_rect,
                is_text_input=True,
            )

    return snapshot_cls(
        hwnd=1,
        process_name="wayland" if session == "wayland" else "linux",
        app_name="Active Window",
        window_title="Current Wayland Focus" if session == "wayland" else "Current Focus",
        monitor_work_rect=monitor_rect,
        is_text_input=True,
    )


def read_char_before_caret(snapshot=None) -> str:
    del snapshot
    return ""


def read_text_before_caret(snapshot=None, max_chars: int = 220) -> str:
    del snapshot, max_chars
    return ""


def is_target_alive(snapshot) -> bool:
    if snapshot is None or not snapshot.hwnd:
        return False
    if snapshot.hwnd == 1:
        return True
    if detect_display_server() == "x11" and shutil.which("xdotool"):
        return bool(_run_xdotool_str("getwindowpid", str(snapshot.hwnd)))
    return True


def refocus_target(snapshot) -> bool:
    if not is_target_alive(snapshot):
        return False
    if snapshot.hwnd == 1:
        return True
    if detect_display_server() == "x11" and shutil.which("xdotool"):
        try:
            proc = subprocess.run(
                ["xdotool", "windowactivate", "--sync", str(snapshot.hwnd)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.0,
                check=False,
            )
            time.sleep(0.05)
            return proc.returncode == 0
        except Exception:
            return False
    return True
