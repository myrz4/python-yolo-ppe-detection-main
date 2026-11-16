import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import ppe_launcher


class LauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_menu_contains_each_mode(self):
        window = ppe_launcher.Launcher()
        self.assertEqual([button.text() for button in window.buttons],
                         [label for _, label in ppe_launcher.MODES])
        window.close()

    def test_rtsp_url_is_passed_to_mode_without_extra_arguments(self):
        module = Mock()
        with patch.dict(os.environ, {ppe_launcher.RTSP_ENV: "rtsp://camera/stream"}), \
                patch.object(ppe_launcher.importlib, "import_module", return_value=module), \
                patch.object(sys, "argv", ["launcher", "--mode", "02_rtsp_ppe_detection"]):
            ppe_launcher.run_mode("02_rtsp_ppe_detection")
            self.assertEqual(module.RTSP_URL, "rtsp://camera/stream")
            self.assertNotIn(ppe_launcher.RTSP_ENV, os.environ)
            self.assertEqual(sys.argv, ["02_rtsp_ppe_detection"])
            module.main.assert_called_once_with()

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            ppe_launcher.run_mode("not_a_mode")

    def test_mode_logging_restores_streams_when_mode_exits(self):
        stdout, stderr = sys.stdout, sys.stderr
        old_directory = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "data").mkdir()
                with patch.object(ppe_launcher, "workspace_root", return_value=root), \
                        patch.object(ppe_launcher, "run_mode", side_effect=SystemExit(0)), \
                        patch.object(sys, "argv", ["launcher", "--mode", "03_roi_ppe_detection"]):
                    with self.assertRaises(SystemExit):
                        ppe_launcher.main()
                self.assertIs(sys.stdout, stdout)
                self.assertIs(sys.stderr, stderr)
                os.chdir(old_directory)
        finally:
            os.chdir(old_directory)

    def test_inference_check_reports_failures(self):
        stdout, stderr = sys.stdout, sys.stderr
        old_directory = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                with patch.object(ppe_launcher, "workspace_root", return_value=root), \
                        patch.object(ppe_launcher, "check_inference",
                                     side_effect=RuntimeError("operator unavailable")), \
                        patch.object(sys, "argv", ["launcher", "--check-inference"]):
                    with self.assertRaisesRegex(RuntimeError, "operator unavailable"):
                        ppe_launcher.main()
                self.assertIn("operator unavailable",
                              (root / "data" / "inference-check.log").read_text())
                self.assertIs(sys.stdout, stdout)
                self.assertIs(sys.stderr, stderr)
                os.chdir(old_directory)
        finally:
            os.chdir(old_directory)

    def test_frozen_workspace_is_outside_application_folder(self):
        executable = str(Path("example") / "PPE_Detection" / "PPE_Detection.exe")
        with patch.object(sys, "executable", executable), \
                patch.object(sys, "frozen", True, create=True):
            self.assertEqual(ppe_launcher.workspace_root(), Path(executable).resolve().parent.parent)


if __name__ == "__main__":
    unittest.main()
