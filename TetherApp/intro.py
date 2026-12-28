from PySide6.QtWidgets import QComboBox, QDialog, QLabel, QPushButton, QVBoxLayout

from theme import THEMES

TEXT = """<h1>TetherMissionOrbitInterface</h1>
<p>Explore the orbit and space environment of an electrodynamic tether mission.</p>
<ol><li>Set the orbit, start time and bias sweep frequency on the left.</li>
<li>Press <b>Run</b>, or open the <b>Dev console</b> and type <b>run</b>.</li>
<li>Drag the time slider to move the satellite.</li>
<li>Hover over a graph to read values. Tick boxes show or hide graphs.</li></ol>
<p>Choose a theme:</p>"""


class Intro(QDialog):
    def __init__(self, current, on_theme):
        super().__init__()
        self.setWindowTitle("Welcome")
        self.setMinimumWidth(480)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 20, 28, 24)
        layout.addWidget(QLabel(TEXT, wordWrap=True))
        picker = QComboBox()
        picker.addItems(THEMES)
        picker.setCurrentText(current)
        picker.currentTextChanged.connect(on_theme)
        layout.addWidget(picker)
        start = QPushButton("Get started")
        start.clicked.connect(self.accept)
        layout.addWidget(start)
