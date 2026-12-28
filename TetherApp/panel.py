from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QLineEdit,
                               QScrollArea, QVBoxLayout, QWidget)

from settings import GROUPS


class SettingsPanel(QScrollArea):
    def __init__(self):
        super().__init__(widgetResizable=True)
        body = QWidget()
        layout = QVBoxLayout(body)
        self.inputs = {}
        for title, fields in GROUPS.items():
            box = QGroupBox(title)
            form = QFormLayout(box)
            for name, label, default, *choices in fields:
                if choices:
                    widget = QComboBox()
                    widget.addItems(choices[0])
                    widget.setCurrentText(default)
                else:
                    widget = QLineEdit(default)
                self.inputs[name] = widget
                form.addRow(label, widget)
            layout.addWidget(box)
        layout.addStretch()
        self.setWidget(body)
        self.inputs["orbit_type"].currentTextChanged.connect(self.update_inclination)
        self.update_inclination(self.inputs["orbit_type"].currentText())

    def update_inclination(self, orbit_type):
        box = self.inputs["inclination_deg"]
        box.setEnabled(orbit_type == "custom")
        box.setPlaceholderText("required" if orbit_type == "custom" else "automatic (SSO)")

    def values(self):
        return {name: (w.currentText() if isinstance(w, QComboBox) else w.text()).strip()
                for name, w in self.inputs.items()}

    def set(self, name, value):
        widget = self.inputs[name]
        if not isinstance(widget, QComboBox):
            widget.setText(value)
        elif widget.findText(value) >= 0:
            widget.setCurrentText(value)
        else:
            raise ValueError(f"{name} has no option '{value}'")
