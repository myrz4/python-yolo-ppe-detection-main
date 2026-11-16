"""Desktop home screen for the existing PPE tools."""

import importlib
import os
from pathlib import Path
import sys
import traceback

from PySide6.QtCore import QProcess, QProcessEnvironment
from PySide6.QtWidgets import (
    QApplication, QInputDialog, QLabel, QMainWindow, QMessageBox,
    QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)


MODES = (
    ("01_webcam_ppe_detection", "Basic webcam detection"),
    ("02_rtsp_ppe_detection", "Basic RTSP detection"),
    ("03_roi_ppe_detection", "ROI detection"),
    ("04_roi_alert_ppe_detection", "ROI detection with alerts"),
    ("05_roi_telegram_ppe_detection", "ROI detection with Telegram"),
    ("06_roi_telegram_logging_ppe_detection", "Full detection: Telegram and logging"),
    ("06_roi_email_logging_ppe_detection", "Full detection: email and logging"),
    ("07_ppe_reports_dashboard", "Reports dashboard"),
    ("08_capture_dataset_images", "Dataset image capture"),
)
MODE_NAMES = {name for name, _ in MODES}
RTSP_ENV = "PPE_LAUNCHER_RTSP_URL"


def workspace_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent.parent
    return Path(__file__).resolve().parent


def run_mode(name, check_only=False):
    if name not in MODE_NAMES:
        raise ValueError(f"Unknown mode: {name}")
    module = importlib.import_module(name)
    if check_only:
        return
    if name == "02_rtsp_ppe_detection":
        module.RTSP_URL = os.environ.pop(RTSP_ENV)
    sys.argv = [name]
    module.main()


def check_inference():
    import numpy as np
    import torch
    import torchvision
    from ultralytics import YOLO

    boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    scores = torch.tensor([0.9, 0.8])
    if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("TorchVision NMS returned an unexpected result")
    results = YOLO("models/best.pt").predict(
        source=np.zeros((640, 640, 3), dtype=np.uint8), verbose=False, device="cpu"
    )
    if len(results) != 1:
        raise RuntimeError("Inference did not return one result")
    print("TorchVision NMS and model inference passed.")


class Launcher(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PPE Detection System")
        self.resize(650, 720)
        self.process = None
        self.buttons = []
        self.log_path = workspace_root() / "data" / "launcher.log"

        container = QWidget()
        layout = QVBoxLayout(container)
        title = QLabel("<h1>PPE Detection System</h1>")
        layout.addWidget(title)
        layout.addWidget(QLabel("Choose a mode. Close its window to return to this menu."))

        for name, label in MODES:
            button = QPushButton(label)
            button.clicked.connect(lambda checked=False, mode=name: self.start_mode(mode))
            layout.addWidget(button)
            self.buttons.append(button)

        self.status = QLabel("Ready")
        layout.addWidget(self.status)
        layout.addWidget(QLabel("Last mode output:"))
        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(1000)
        layout.addWidget(self.output)
        self.setCentralWidget(container)

    def start_mode(self, name):
        env = QProcessEnvironment.systemEnvironment()
        if name == "02_rtsp_ppe_detection":
            url, ok = QInputDialog.getText(self, "RTSP stream", "Enter the RTSP stream URL:")
            if not ok:
                return
            if not url.strip():
                QMessageBox.warning(self, "RTSP stream", "Enter an RTSP stream URL.")
                return
            env.insert(RTSP_ENV, url.strip())

        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("", encoding="utf-8")
        except OSError as exc:
            QMessageBox.critical(self, "Cannot start mode", f"Cannot prepare log file:\n{exc}")
            return

        process = QProcess(self)
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(workspace_root()))
        process.errorOccurred.connect(self.process_error)
        process.finished.connect(self.mode_finished)
        self.process = process
        self.output.clear()
        self.status.setText(f"Starting: {name}")
        for button in self.buttons:
            button.setEnabled(False)
        args = ["--mode", name]
        if not getattr(sys, "frozen", False):
            args.insert(0, str(Path(__file__).resolve()))
        process.start(sys.executable, args)

    def process_error(self, error):
        if self.process is not None and error == QProcess.ProcessError.FailedToStart:
            message = self.process.errorString()
            self.status.setText("Failed to start")
            for button in self.buttons:
                button.setEnabled(True)
            self.process = None
            QMessageBox.critical(self, "Cannot start mode", message)

    def mode_finished(self, exit_code, exit_status):
        try:
            self.output.setPlainText(self.log_path.read_text(encoding="utf-8", errors="replace"))
        except OSError as exc:
            self.output.setPlainText(f"Could not read mode output: {exc}")
        if exit_code != 0 or exit_status != QProcess.ExitStatus.NormalExit:
            self.status.setText("Mode failed. See output below.")
        else:
            self.status.setText("Mode closed. See output below for any messages.")
        for button in self.buttons:
            button.setEnabled(True)
        self.process = None

    def closeEvent(self, event):
        if self.process is not None:
            QMessageBox.information(self, "Mode still running", "Close the active mode before closing the launcher.")
            event.ignore()
        else:
            event.accept()


def main():
    os.chdir(workspace_root())
    if sys.argv[1:] == ["--check-inference"]:
        log_path = workspace_root() / "data" / "inference-check.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            stdout, stderr = sys.stdout, sys.stderr
            try:
                sys.stdout = log
                sys.stderr = log
                check_inference()
            except Exception:
                traceback.print_exc()
                raise
            finally:
                sys.stdout, sys.stderr = stdout, stderr
        return
    if len(sys.argv) == 3 and sys.argv[1] in ("--mode", "--check-mode"):
        if sys.argv[1] == "--check-mode":
            run_mode(sys.argv[2], check_only=True)
            return
        log_path = workspace_root() / "data" / "launcher.log"
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            stdout, stderr = sys.stdout, sys.stderr
            try:
                sys.stdout = log
                sys.stderr = log
                run_mode(sys.argv[2])
            except Exception:
                traceback.print_exc()
                raise
            finally:
                sys.stdout, sys.stderr = stdout, stderr
        return
    if len(sys.argv) != 1:
        raise ValueError("Invalid launcher arguments")
    app = QApplication(sys.argv)
    window = Launcher()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
