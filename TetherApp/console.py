from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLineEdit, QPlainTextEdit, QVBoxLayout, QWidget


class DevConsole(QWidget):
    entered = Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Dev console")
        self.resize(700, 420)
        layout = QVBoxLayout(self)
        self.output = QPlainTextEdit(readOnly=True)
        self.line = QLineEdit(placeholderText="> type a command, e.g. help")
        self.line.returnPressed.connect(self.submit)
        layout.addWidget(self.output)
        layout.addWidget(self.line)

    def submit(self):
        text = self.line.text()
        self.line.clear()
        self.entered.emit(text)

    def write(self, text):
        self.output.appendPlainText(text)
