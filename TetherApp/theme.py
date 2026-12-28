"""Colour themes. Add an entry to THEMES to create a new one."""
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

THEMES = {
    "dark":  dict(bg="#171a21", panel="#222631", text="#e3e6ee", line="#383e4d", accent="#4ea1ff"),
    "light": dict(bg="#f4f6fa", panel="#ffffff", text="#1f2430", line="#d5dae5", accent="#2563eb"),
    "black": dict(bg="#000000", panel="#0e0e10", text="#f2f2f2", line="#2a2a2e", accent="#00d1b2"),
    "ocean": dict(bg="#0b1f2e", panel="#12324a", text="#e0f2ff", line="#24516f", accent="#38d9c5"),
    "plum":  dict(bg="#1e1428", panel="#2c1e3b", text="#f3e8ff", line="#4a3560", accent="#c084fc"),
}


def hud_palette(colour):
    """Build a full, readable palette from one HUD colour."""
    base = QColor(colour)
    hue = max(base.hslHueF(), 0.0)
    sat = base.hslSaturationF()

    def shade(saturation, lightness):
        return QColor.fromHslF(hue, saturation * sat, lightness).name()

    return dict(bg=shade(0.45, 0.07), panel=shade(0.4, 0.12), line=shade(0.45, 0.28),
                text=shade(0.35, 0.93), accent=QColor.fromHslF(hue, sat, 0.62).name())


def apply_theme(palette):
    QApplication.instance().setStyleSheet("""
        QWidget {{ background: {bg}; color: {text}; font-size: 13px; }}
        QLineEdit, QPlainTextEdit, QTableWidget, QComboBox {{ background: {panel};
            border: 1px solid {line}; border-radius: 6px; padding: 4px; }}
        QLineEdit:focus {{ border: 1px solid {accent}; }}
        QPushButton {{ background: {accent}; color: {bg}; border: none;
            border-radius: 6px; padding: 8px 14px; font-weight: bold; }}
        QGroupBox {{ border: 1px solid {line}; border-radius: 8px; margin-top: 14px;
            padding-top: 8px; }}
        QGroupBox::title {{ subcontrol-origin: margin; left: 10px; color: {accent};
            font-weight: bold; }}
        QHeaderView::section {{ background: {panel}; border: none; padding: 6px; }}
        QTabBar::tab {{ padding: 8px 18px; border-bottom: 2px solid {line}; }}
        QTabBar::tab:selected {{ color: {accent}; border-bottom: 2px solid {accent}; }}
        QTabWidget::pane {{ border: none; }}
    """.format(**palette))
