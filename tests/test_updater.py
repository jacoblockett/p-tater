"""Unit and UI tests for P-Tater hybrid thin-code and installer auto-updater."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import zipfile

import pytest

from ptater.config import AppConfig, load_config, save_config
from ptater.updater import (
    StagedUpdate,
    UpdateCandidate,
    get_boot_state_path,
    get_override_backup_dir,
    get_override_dir,
    get_staged_meta_path,
    is_newer_version,
    load_staged_update,
    mark_boot_healthy,
    parse_version,
    promote_staged_thin_update,
    select_update_from_manifest,
    stage_update,
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _make_thin_zip(zip_path: Path, version: str = "0.3.0", extra_member: tuple[str, bytes] | None = None) -> str:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ptater/__init__.py", f'__version__ = "{version}"\n')
        if extra_member is not None:
            zf.writestr(extra_member[0], extra_member[1])
    return _sha256_bytes(zip_path.read_bytes())


def test_version_parsing_and_comparison() -> None:
    assert parse_version("v0.2.1") == (0, 2, 1)
    assert parse_version("1.4") == (1, 4)
    assert is_newer_version("0.3.0", "0.2.0") is True
    assert is_newer_version("v0.2.1", "0.2") is True
    assert is_newer_version("0.2.0", "0.2.0") is False
    assert is_newer_version("0.1.9", "0.2.0") is False


def test_select_update_prefers_thin_and_falls_back_to_installer() -> None:
    thin_sha = "a" * 64
    inst_sha = "b" * 64
    manifest = {
        "version": "0.3.0",
        "min_runtime_version": "0.2.0",
        "thin": {"asset": "ptater-app-v0.3.0.zip", "sha256": thin_sha},
        "windows_installer": {"asset": "P-Tater-Setup-v0.3.0.exe", "sha256": inst_sha},
    }
    assets = [
        {
            "name": "ptater-app-v0.3.0.zip",
            "browser_download_url": "https://github.com/jacoblockett/p-tater/releases/download/v0.3.0/ptater-app-v0.3.0.zip",
        },
        {
            "name": "P-Tater-Setup-v0.3.0.exe",
            "browser_download_url": "https://github.com/jacoblockett/p-tater/releases/download/v0.3.0/P-Tater-Setup-v0.3.0.exe",
        },
    ]

    thin = select_update_from_manifest(
        manifest, assets, current_version="0.2.0", base_runtime_version="0.2.0", platform_name="win32"
    )
    assert thin is not None
    assert thin.kind == "thin"
    assert thin.version == "0.3.0"

    # Older base runtime automatically falls back to full installer
    inst = select_update_from_manifest(
        manifest, assets, current_version="0.2.0", base_runtime_version="0.1.0", platform_name="win32"
    )
    assert inst is not None
    assert inst.kind == "installer"

    # Rolled-back version is skipped so app never loops into a crashing update
    assert (
        select_update_from_manifest(
            manifest,
            assets,
            current_version="0.2.0",
            base_runtime_version="0.2.0",
            rolled_back_version="0.3.0",
        )
        is None
    )

    # Same or older version returns None
    assert (
        select_update_from_manifest(
            manifest, assets, current_version="0.3.0", base_runtime_version="0.2.0"
        )
        is None
    )


def test_stage_update_verifies_hash_and_blocks_zip_slip(tmp_path: Path) -> None:
    app_data = tmp_path / "appdata"
    good_zip = tmp_path / "good.zip"
    good_sha = _make_thin_zip(good_zip, "0.3.0")

    cand = UpdateCandidate(
        version="0.3.0",
        kind="thin",
        asset_name="ptater-app-v0.3.0.zip",
        download_url="https://github.com/jacoblockett/p-tater/releases/download/v0.3.0/ptater-app-v0.3.0.zip",
        sha256=good_sha,
        min_runtime_version="0.2.0",
    )

    # Bad hash raises and leaves no staged metadata
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        stage_update(
            cand,
            download_fn=lambda _url, dest: dest.write_bytes(b"corrupted"),
            app_data_dir=app_data,
        )
    assert not get_staged_meta_path(app_data).exists()

    # Zip-slip traversal rejected even with matching hash
    evil_zip = tmp_path / "evil.zip"
    evil_sha = _make_thin_zip(evil_zip, "0.3.0", extra_member=("../../evil.py", b"bad"))
    evil_cand = UpdateCandidate(
        version="0.3.0",
        kind="thin",
        asset_name="ptater-app-v0.3.0.zip",
        download_url=cand.download_url,
        sha256=evil_sha,
        min_runtime_version="0.2.0",
    )
    with pytest.raises(ValueError, match="Unsafe path"):
        stage_update(
            evil_cand,
            download_fn=lambda _url, dest: dest.write_bytes(evil_zip.read_bytes()),
            app_data_dir=app_data,
        )

    # Valid zip stages cleanly and reloads
    staged = stage_update(
        cand,
        download_fn=lambda _url, dest: dest.write_bytes(good_zip.read_bytes()),
        app_data_dir=app_data,
    )
    assert staged.kind == "thin"
    assert (staged.staged_path / "ptater" / "__init__.py").is_file()
    reloaded = load_staged_update(current_version="0.2.0", app_data_dir=app_data)
    assert reloaded is not None
    assert reloaded.version == "0.3.0"


def test_promote_boot_rollback_and_healthy_cleanup(tmp_path: Path) -> None:
    app_data = tmp_path / "appdata"
    override = get_override_dir(app_data)
    (override / "ptater").mkdir(parents=True)
    (override / "ptater" / "__init__.py").write_text('__version__ = "0.2.0"\n', encoding="utf-8")

    src_zip = tmp_path / "v030.zip"
    sha = _make_thin_zip(src_zip, "0.3.0")
    cand = UpdateCandidate(
        version="0.3.0",
        kind="thin",
        asset_name="ptater-app-v0.3.0.zip",
        download_url="https://github.com/jacoblockett/p-tater/releases/download/v0.3.0/ptater-app-v0.3.0.zip",
        sha256=sha,
        min_runtime_version="0.2.0",
    )
    staged = stage_update(
        cand,
        download_fn=lambda _url, dest: dest.write_bytes(src_zip.read_bytes()),
        app_data_dir=app_data,
    )
    promote_staged_thin_update(staged, app_data_dir=app_data)
    assert '0.3.0' in (override / "ptater" / "__init__.py").read_text(encoding="utf-8")
    assert '0.2.0' in (get_override_backup_dir(app_data) / "ptater" / "__init__.py").read_text(encoding="utf-8")

    # Simulate ptater_entry.py boot attempt tracking & automatic rollback on second failure
    entry_path = Path(__file__).resolve().parent.parent / "packaging" / "ptater_entry.py"
    spec = importlib.util.spec_from_file_location("ptater_entry_rollback_test", entry_path)
    assert spec is not None and spec.loader is not None
    entry_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry_mod)

    # First retry increments attempts 1 -> 2
    entry_mod._handle_staged_override_and_rollback(app_data)
    st1 = json.loads(get_boot_state_path(app_data).read_text(encoding="utf-8"))
    assert st1["attempts"] == 2

    # Second failed boot automatically rolls back to 0.2.0
    entry_mod._handle_staged_override_and_rollback(app_data)
    st2 = json.loads(get_boot_state_path(app_data).read_text(encoding="utf-8"))
    assert st2["status"] == "rolled_back"
    assert st2["rolled_back_version"] == "0.3.0"
    assert '0.2.0' in (override / "ptater" / "__init__.py").read_text(encoding="utf-8")

    # Pending boot marked healthy cleans up pending state and backup
    get_boot_state_path(app_data).write_text(json.dumps({"status": "pending", "version": "0.3.1", "attempts": 1}), encoding="utf-8")
    backup = get_override_backup_dir(app_data)
    backup.mkdir(parents=True, exist_ok=True)
    mark_boot_healthy(app_data)
    assert not get_boot_state_path(app_data).exists()
    assert not backup.exists()


def test_auto_update_config_tray_badge_and_settings_ui(monkeypatch, tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    import ptater.app as app_mod

    cfg_path = tmp_path / "config.json"
    assert AppConfig().auto_update is True
    save_config(AppConfig(auto_update=False), cfg_path)
    assert load_config(cfg_path).auto_update is False

    qt_app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(app_mod, "save_config", lambda _cfg: None)
    monkeypatch.setattr("ptater.ui.settings_dialog.list_input_devices", lambda: [])

    show_msg = MagicMock()
    with (
        patch.object(app_mod.GlobalHotkeyListener, "start", lambda self: None),
        patch.object(app_mod.GlobalHotkeyListener, "stop", lambda self: None),
        patch.object(QSystemTrayIcon, "show", lambda self: None),
        patch.object(QSystemTrayIcon, "showMessage", show_msg),
    ):
        ctrl = app_mod.PTaterApp(qt_app)
        try:
            ctrl._startup_state = "ready"
            assert ctrl._update_action.isVisible() is False

            # Auto check skips when auto_update is False or when active
            run_mock = MagicMock()
            monkeypatch.setattr(ctrl, "_run_update_check", run_mock)
            ctrl._config.auto_update = False
            ctrl._maybe_auto_check_updates()
            run_mock.assert_not_called()

            ctrl._config.auto_update = True
            ctrl._state = "listening"
            ctrl._maybe_auto_check_updates()
            run_mock.assert_not_called()

            # When staged update arrives: warning badge + Restart to Update action visible
            ctrl._state = "idle"
            staged = StagedUpdate(version="0.3.0", kind="thin", staged_path=tmp_path, sha256="a" * 64)
            ctrl._on_update_state("Update v0.3.0 ready", False, staged)
            assert ctrl._update_action.isVisible() is True
            assert ctrl._update_action.isEnabled() is True
            assert "Restart to Update" in ctrl._update_action.text()
            assert "0.3.0" in ctrl._update_action.text()
            assert ctrl._tray_menu.actions()[-1].text().startswith("v")

            # While active, Restart to Update is disabled and refuses to run
            ctrl._state = "listening"
            ctrl._update_tray_visuals()
            assert ctrl._update_action.isEnabled() is False
            ctrl._restart_to_update()
            assert ctrl._pending_relaunch is None

            # Settings dialog shows Automatic Updates toggle & button states
            ctrl._state = "idle"
            ctrl._open_settings()
            dlg = ctrl._settings_dialog
            assert dlg is not None
            assert dlg._auto_update.isChecked() is True
            dlg.set_update_status("Checking...", checking=True)
            assert dlg._check_updates_btn.isEnabled() is False
            dlg.set_update_status("Update v0.3.0 ready", checking=False, ready_version="0.3.0")
            assert dlg._check_updates_btn.isEnabled() is True
            assert dlg._check_updates_btn._text == "Restart to Update"
            dlg.close()

            show_msg.assert_not_called()
        finally:
            ctrl._idle_timer.stop()
            ctrl._update_timer.stop()
            ctrl._vram_monitor.stop()
            ctrl._overlay.close()


def test_build_release_assets_creates_thin_zip_and_manifest(tmp_path: Path) -> None:
    builder_path = Path(__file__).resolve().parent.parent / "packaging" / "build_release_assets.py"
    spec = importlib.util.spec_from_file_location("ptater_build_release_assets", builder_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    repo_root = Path(__file__).resolve().parent.parent
    thin_zip, manifest_path = mod.build_release_assets(repo_root=repo_root, out_dir=tmp_path)
    assert thin_zip.is_file()
    assert thin_zip.stat().st_size > 10_000
    assert thin_zip.stat().st_size < 5_000_000

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["thin"]["asset"] == thin_zip.name
    assert manifest["thin"]["sha256"] == _sha256_bytes(thin_zip.read_bytes())
    with zipfile.ZipFile(thin_zip, "r") as zf:
        names = set(zf.namelist())
        assert "ptater/__init__.py" in names
        assert "ptater/updater.py" in names
