from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QVBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
    QSizePolicy,
)

class OrbitListItemWidget(QWidget):
    size_changed = pyqtSignal()
    remove_requested = pyqtSignal()
    edit_requested = pyqtSignal()

    def __init__(self, orbit_info):
        super(OrbitListItemWidget, self).__init__()
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)

        self.name, self.keplerian_elements, self.colour, *_ = orbit_info

        # Set a verttical layourt. Top row will be label, colour, and buttons, bottom row will be the keplerian elements
        self.layout = QVBoxLayout()

        # Create top row
        self.label_row = QHBoxLayout()

        self.colour_label = QLabel()
        self.colour_label.setFixedSize(20, 20)
        self.colour_label.setStyleSheet(f"background-color: {self.colour};")

        self.label = QLabel(self.name)

        self.edit_button = QPushButton("Edit")
        self.remove_button = QPushButton("Remove")        
        self.edit_button.setVisible(False)
        self.remove_button.setVisible(False)
        self.edit_button.clicked.connect(self.edit_requested.emit)
        self.remove_button.clicked.connect(self.remove_requested.emit)

        # Add them all to the label row and add the label row to the main layout
        self.label_row.addWidget(self.colour_label)
        self.label_row.addWidget(self.label)
        self.label_row.addWidget(self.edit_button)
        self.label_row.addWidget(self.remove_button)
    
        self.layout.addLayout(self.label_row)

        # Create the bottom row which is just a list of the keplerian elements
        self.keplerian_label = QLabel(
            f"Semi-Major Axis: {self.keplerian_elements[0]} \n"
            f"Eccentricity: {self.keplerian_elements[1]} \n"
            f"Inclination: {self.keplerian_elements[2]} \n"
            f"Right Ascension: {self.keplerian_elements[3]} \n"
            f"Argument of Periapsis: {self.keplerian_elements[4]} \n"
            f"True Anomaly: {self.keplerian_elements[5]}"
        )
        self.keplerian_label.setVisible(False)

        self.layout.addWidget(self.keplerian_label)

        # Set the main layout of the widget
        self.setLayout(self.layout)

    def enterEvent(self, event):
        # Change the background color of the widget when the mouse enters
        self.setStyleSheet("background-color: lightgray;")
        self.edit_button.setVisible(True)
        self.remove_button.setVisible(True)

    def leaveEvent(self, event):
        # Change the background color of the widget back to normal when the mouse leaves
        self.setStyleSheet("background-color: none;")
        self.edit_button.setVisible(False)
        self.remove_button.setVisible(False)

    def mousePressEvent(self, event):
        # Change the background color of the widget when it is clicked
        self.keplerian_label.setVisible(not self.keplerian_label.isVisible())
        self.adjustSize()
        self.parentWidget().adjustSize()
        self.size_changed.emit()