from PyQt5.QtWidgets import (
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QDialogButtonBox,
)

class OrbitInputDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Add Orbit")

        layout = QVBoxLayout()
        self.setLayout(layout)

        # Create input fields for each keplerian element
        self.inputs = {}
        fields = ["Semi-Major Axis", "Eccentricity", "Inclination", "RAAN", "Argument of Periapsis", "True Anomaly"]
        
        for field in fields:
            row = QHBoxLayout()
            row.addWidget(QLabel(field))
            input_field = QLineEdit()
            row.addWidget(input_field)
            layout.addLayout(row)
            self.inputs[field] = input_field

        # OK and Cancel buttons
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_values(self):
        values = [self.inputs[field].text() for field in self.inputs]
        if all(values):
            return [float(value) for value in values]
        else:
            return None