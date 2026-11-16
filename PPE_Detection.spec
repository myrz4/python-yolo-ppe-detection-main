import os

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs


os.environ["YOLO_AUTOINSTALL"] = "false"
ultralytics_data, ultralytics_binaries, ultralytics_hidden = collect_all("ultralytics")
torchvision_binaries = collect_dynamic_libs(
    "torchvision", search_patterns=["*.pyd", "*.so", "*.dll", "*.dylib"]
)
mode_modules = [
    "01_webcam_ppe_detection",
    "02_rtsp_ppe_detection",
    "03_roi_ppe_detection",
    "04_roi_alert_ppe_detection",
    "05_roi_telegram_ppe_detection",
    "06_roi_telegram_logging_ppe_detection",
    "06_roi_email_logging_ppe_detection",
    "07_ppe_reports_dashboard",
    "08_capture_dataset_images",
]

a = Analysis(
    ["ppe_launcher.py"],
    datas=ultralytics_data + [
        ("pass.mp3", "."),
        ("fail.mp3", "."),
        ("technipfmc.webp", "."),
    ],
    binaries=ultralytics_binaries + torchvision_binaries,
    hiddenimports=ultralytics_hidden + mode_modules,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PPE_Detection",
    console=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    name="PPE_Detection",
)
