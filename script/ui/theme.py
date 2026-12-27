from __future__ import annotations

import os
from pathlib import Path

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QColor, QFont, QFontDatabase
from PyQt5.QtWidgets import QLabel, QPushButton

try:
    import qtawesome as qta
except (ImportError, RuntimeError):
    qta = None

ACCENT = "#45d4c5"
MUTED = "#91a6bc"
SAFETY_COLORS = {"green": "#48dbab", "yellow": "#f5bc55", "red": "#ff737d"}
SAFETY_NAMES = {"green": "绿灯", "yellow": "黄灯", "red": "红灯"}

_STYLE = """
QWidget {color:#e2ebf5; font-family:"Microsoft YaHei UI","Segoe UI"; font-size:14px;}
QMainWindow, QWidget#root, QStatusBar {background:#0b121c;}
QFrame#header, QFrame#toolbar, QFrame#side {background:#121e2c; border:none;}
QFrame#header {border-bottom:1px solid #29394b;}
QFrame#toolbar {background:#101a27; border-bottom:1px solid #26374a;}
QStatusBar {border-top:1px solid #2a394a; padding:0 10px;}
QStatusBar::item {border:0;}
QFrame#side {border:1px solid #2a3b4f; border-radius:9px;}
QFrame#block {background:#172637; border:1px solid #2b3e51; border-radius:8px;}
QLabel {background:transparent; border:none;}
QLabel#brand {font-family:"Segoe UI"; font-size:23px; font-weight:bold; color:#f3f9ff;}
QLabel#heading {font-size:15px; font-weight:bold; color:#edf6ff;}
QLabel#muted {color:#93a9bf; font-size:13px;}
QLabel#subtle {color:#829ab1; font-size:12px;}
QLabel#mark {background:#15383d; color:#65dfcf; padding:5px 10px; border-radius:5px; font-size:13px;}
QFrame#rule {max-width:1px; min-width:1px; background:#304256; border:0;}
QPushButton, QComboBox, QDoubleSpinBox {background:#1b2c3f; color:#e3edf6;
 border:1px solid #32465d; border-radius:6px; min-height:32px; padding:1px 11px;}
QPushButton {font-weight:500;}
QPushButton:hover, QComboBox:hover, QDoubleSpinBox:hover {background:#243b50; border-color:#4a7289;}
QPushButton:pressed {background:#274654;}
QPushButton:disabled,QDoubleSpinBox:disabled,QComboBox:disabled {color:#6e8298; background:#172434; border-color:#253548;}
QPushButton:checked {background:#164047; color:#5de5d6; border:1px solid #2d8984;}
QPushButton#primary {background:#46d5c3; color:#07262b; border:1px solid #46d5c3; font-weight:bold;}
QPushButton#primary:hover {background:#70ebda;}
QPushButton#primary:disabled {background:#22444a; border-color:#27474f; color:#73a6a9;}
QPushButton#link {border:0; background:transparent;color:#a8bccf;}
QPushButton#link:hover {background:#26394b;color:white;}
QPushButton#link:disabled {color:#63788d;}
QPushButton#step {background:transparent; color:#8198af; border:1px solid transparent; padding:3px 13px;}
QPushButton#step:hover {color:#e0f5fa;background:#1e3144;}
QPushButton#step[past="true"] {color:#aee2dc;}
QPushButton#step:checked {color:#62ebd8; background:#15383e; border-color:#26615f; font-weight:bold;}
QComboBox {padding-right:25px;}
QComboBox::drop-down {border:none; width:22px;}
QComboBox QAbstractItemView {background:#182739; color:white; selection-background-color:#225257;}
QDoubleSpinBox {padding:1px 4px 1px 7px;}
QTabWidget::pane {border:none; background:#121e2c;}
QTabBar {background:#121e2c;}
QTabBar::tab {background:#121e2c; border:0; border-bottom:2px solid #27394c; color:#91a8c0;
 min-height:44px; padding:0 10px; font-size:14px;}
QTabBar::tab:hover {color:#f3faff;}
QTabBar#panelTabs::tab:selected {border-bottom:2px solid #49d7c6; background:#152b37; color:#60e5d4; font-weight:bold;}
QScrollArea, QScrollArea > QWidget > QWidget {border:none; background:#121e2c;}
QTableWidget {background:#111d2b; alternate-background-color:#162436; color:#dce7f3;
 border:1px solid #2b3b50; border-radius:6px; gridline-color:#243548; font-size:13px; outline:none;}
QTableWidget::item {padding:0px; border:0; border-bottom:1px solid #213144;}
QTableWidget::item:selected {background:#1c454e;color:white;}
QTableWidget::item:hover {background:#21384a;}
QHeaderView {background:#203145; border:none;}
QHeaderView#columns::section {background:#203145;color:#b9cfe3;font-size:12px; padding:4px 0px;
 border:0; border-bottom:1px solid #33465b;}
QProgressBar {background:#26394d; border:none;border-radius:3px; min-height:6px;max-height:6px;}
QProgressBar::chunk {border-radius:3px;background:#44d3c0;}
QSplitter::handle {background:transparent;}
QToolTip {color:white; background:#1a2a3c; border:1px solid #40647c; padding:5px;}
"""


def apply_theme(app):
    # Qt 5's offscreen platform on Windows may list only icon fonts. Register
    # the installed UI fonts for this process, without copying font files.
    if app.platformName() == "offscreen" and os.name == "nt":
        folder = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf"):
            path = folder / name
            if path.is_file():
                QFontDatabase.addApplicationFont(str(path))
    app.setFont(QFont("Microsoft YaHei UI", 10))
    try:
        import qdarktheme
        base = qdarktheme.load_stylesheet("dark")
    except (ImportError, RuntimeError, AttributeError):
        app.setStyle("Fusion")
        base = ""
    app.setStyleSheet(base + "\n" + _STYLE)
    return "qdarktheme" if base else "builtin"


def icon(name, color=MUTED):
    if qta is not None:
        try:
            return qta.icon("fa5s." + name, color=color, color_disabled="#62778d")
        except Exception:
            pass
    return None


def button(text, symbol=None, *, role="", tip=""):
    widget = QPushButton(text)
    widget.setObjectName(role)
    widget.setCursor(Qt.PointingHandCursor)
    if tip:
        widget.setToolTip(tip)
    image = icon(symbol, "#092d30" if role == "primary" else "#a7bfd3") if symbol else None
    if image:
        widget.setIcon(image)
        widget.setIconSize(QSize(15, 15))
    return widget


def label(text, role="muted"):
    widget = QLabel(text)
    widget.setObjectName(role)
    widget.setTextFormat(Qt.PlainText)
    return widget


def badge(text, color):
    widget = label(text, "")
    widget.setAlignment(Qt.AlignCenter)
    widget.setStyleSheet(
        f"color:{color};background:{QColor(color).darker(420).name()};"
        "border-radius:5px;padding:5px 9px;font-weight:bold;font-size:13px;")
    return widget
