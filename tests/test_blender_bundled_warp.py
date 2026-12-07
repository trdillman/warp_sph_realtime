"""Blender's own bundled Warp (Blender 5.2 ships Warp 1.18.0) is used as is; no Blender, no GPU, no network."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from test_warp_source import make_folder, snapshot  # noqa: E402  (tests dir is on sys.path under pytest)

from warp_sph_realtime import warp_installer as installer
from warp_sph_realtime import warp_runtime


class BundledWarpTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name).resolve()
        self.blender = base / "Blender 5.2"
        self.site = self.blender / "5.2" / "python" / "lib" / "site-packages"
        self.owned = base / "ext" / ".local"
        self.old_warp = sys.modules.pop("warp", None)
        self.old_path = list(sys.path)
        self.addCleanup(self._restore)
        for name, value in {
            "_blender_install_dir": lambda: self.blender,
            "_default_install_target": lambda create=False: self.owned,
            "_user_site_root": lambda: None,
            "_user_site_warp_path": lambda: None,
            "_blender_extensions_dir": lambda: None,
            "_online_access_block_reason": lambda: None,
            "_read_source_preference": lambda: installer.WarpSource(),
        }.items():
            patcher = mock.patch.object(installer, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _restore(self):
        sys.path[:] = self.old_path
        sys.modules.pop("warp", None)
        warp_runtime._self_test_passed = False
        if self.old_warp is not None:
            sys.modules["warp"] = self.old_warp

    def bundle(self, version):
        make_folder(self.site, version=version)
        sys.path.insert(0, str(self.site))  # Blender puts its own site-packages on sys.path
        return self.site

    def test_supported_bundled_warp_is_used_read_only(self):
        site = self.bundle("1.18.0")
        before = snapshot(site)
        source = installer.active_source()
        self.assertTrue(source.bundled and source.is_folder)
        self.assertEqual(source.folder.resolve(), site.resolve())
        self.assertIsNone(installer.foreign_warp_block_reason())
        state = warp_runtime.status()
        self.assertTrue(state.available, state.message)
        self.assertIn("Blender's own copy", state.message)
        self.assertEqual(state.version, "1.18.0")
        self.assertIn("Blender's own Warp", installer.describe_source())
        path_before = list(sys.path)
        wp = warp_runtime.require_cuda_runtime()
        self.assertEqual(wp.__version__, "1.18.0")
        self.assertEqual(sys.path, path_before)  # Blender's site-packages is never added or removed
        self.assertEqual(snapshot(site), before)
        self.assertFalse(self.owned.exists())

    def test_install_has_nothing_to_do(self):
        self.bundle("1.19.0")
        result = installer.install_warp()
        self.assertTrue(result.success and result.already_installed, result.message)
        self.assertIn("Blender's own Warp 1.19.0", result.message)
        self.assertFalse(self.owned.exists())

    def test_unsupported_bundled_version_is_still_refused(self):
        self.bundle("1.17.0")
        self.assertFalse(installer.active_source().bundled)
        blocked = installer.foreign_warp_block_reason()
        self.assertIn("does not own", blocked)
        with self.assertRaisesRegex(RuntimeError, "does not own"):
            warp_runtime.require_cuda_runtime()

    def test_warp_outside_the_blender_install_is_still_refused(self):
        elsewhere = make_folder(Path(self.temp.name) / "elsewhere", version="1.18.0")
        sys.path.insert(0, str(elsewhere))
        self.assertFalse(installer.active_source().bundled)
        self.assertIn("does not own", installer.foreign_warp_block_reason())

    def test_warp_in_blenders_managed_extension_wheels_counts_as_blenders_own(self):
        extensions = Path(self.temp.name) / "user" / "extensions"
        managed = make_folder(extensions / ".local" / "lib" / "python3.13" / "site-packages", version="1.18.0")
        sys.path.insert(0, str(managed))
        with mock.patch.object(installer, "_blender_extensions_dir", lambda: extensions):
            source = installer.active_source()
            self.assertTrue(source.bundled)
            self.assertEqual(source.folder.resolve(), managed.resolve())
            self.assertIsNone(installer.foreign_warp_block_reason())

    def test_warp_in_the_addons_own_extension_directory_is_not_blenders_own(self):
        extensions = Path(self.temp.name) / "user" / "extensions"
        elsewhere = make_folder(extensions / ".user" / "repo" / "id" / ".local", version="1.18.0")
        sys.path.insert(0, str(elsewhere))
        with mock.patch.object(installer, "_blender_extensions_dir", lambda: extensions):
            self.assertFalse(installer.active_source().bundled)

    def test_chosen_folder_wins_over_bundled(self):
        self.bundle("1.18.0")
        chosen = make_folder(Path(self.temp.name) / "chosen", version="1.19.0")
        with mock.patch.object(installer, "_read_source_preference",
                               lambda: installer.WarpSource(installer.SOURCE_FOLDER, chosen)):
            source = installer.active_source()
        self.assertFalse(source.bundled)
        self.assertEqual(source.folder, chosen)

    def test_chosen_folder_is_refused_when_blenders_warp_is_loaded_first(self):
        self.bundle("1.18.0")
        chosen = make_folder(Path(self.temp.name) / "chosen2", version="1.19.0")
        with mock.patch.object(installer, "_read_source_preference",
                               lambda: installer.WarpSource(installer.SOURCE_FOLDER, chosen)):
            blocked = installer.foreign_warp_block_reason()
            self.assertIn("not the Warp folder you chose", blocked)
            with self.assertRaisesRegex(RuntimeError, "not the Warp folder you chose"):
                warp_runtime.require_cuda_runtime()

    def test_install_reports_success_only_when_no_foreign_warp_would_win(self):
        self.bundle("1.18.0")
        with mock.patch.object(installer, "foreign_warp_block_reason", lambda: "a user-site Warp wins"):
            result = installer.install_warp()
        self.assertFalse(result.success)
        self.assertIn("user-site", result.message)

    def test_wheel_source_does_not_switch_to_bundled(self):
        self.bundle("1.18.0")
        with mock.patch.object(installer, "_read_source_preference",
                               lambda: installer.WarpSource(installer.SOURCE_WHEEL)):
            self.assertFalse(installer.active_source().bundled)


if __name__ == "__main__":
    unittest.main()
