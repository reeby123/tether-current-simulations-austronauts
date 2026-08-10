from PyQt5 import QtWidgets, QtGui
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QColorDialog,
    QInputDialog,
    QListWidget,
    QListWidgetItem,
    QWidget,
    QSplitter,
    QDialog,
)
from .VispyRenderer import VispyRenderer
from .OrbitListItemWidget import OrbitListItemWidget
from .OrbitInputDialog import OrbitInputDialog

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self,initial_orbits):
        super().__init__()

        self.initial_orbits = initial_orbits

        self.setup_window()

    def setup_window(self):
        # Setup the QT window
        self.setWindowTitle("Orbit Simulation")

        # Set the layout of the window
        self.splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(self.splitter)

        # Add widgets to the window (adds them to the HBox in the order they are called)
        self.setup_OrbitList()
        self.setup_VispyRenderer()

    def setup_VispyRenderer(self):
        # Create the VispyRenderer and set it as the central widget
        self.renderer = VispyRenderer(self.initial_orbits)
        self.splitter.addWidget(self.renderer.canvas.native)

    def setup_OrbitList(self):
        self.OrbitListWidget = QWidget()
        layout = QVBoxLayout()

        # Create a list widget to display the orbits
        self.OrbitList = QListWidget()
        layout.addWidget(self.OrbitList)

        # Populates the list with the initial orbits
        for i in range(len(self.initial_orbits)):
            # Add an item to the list with a custom widget
            self.addListItem(self.initial_orbits[i])

        self.add_orbit_button = QPushButton("Add Orbit")
        self.add_orbit_button.clicked.connect(self.add_orbit_pushed)
        layout.addWidget(self.add_orbit_button)

        self.OrbitListWidget.setLayout(layout)
        self.splitter.addWidget(self.OrbitListWidget)

    def open_add_orbit_dialog(self):
        dialog = OrbitInputDialog(parent=self)
        if dialog.exec_() == QDialog.Accepted:
            # Get values
            keplerian_elements = dialog.get_values()
            # Check if good values returned
            if not keplerian_elements:
                return None
            colour = QColorDialog.getColor().name()
            name, ok = QInputDialog.getText(self, "Orbit Name", "Enter a name for the new orbit:")
            if ok:
                new_orbit = (name, keplerian_elements, colour)
                return new_orbit
            else:
                return None
        else:
            return None

    def add_orbit_pushed(self):
        # Add an orbit to the renderer
        new_orbit = self.open_add_orbit_dialog()
        if new_orbit:
            self.renderer.add_orbit_keplerian(new_orbit)
            self.addListItem(new_orbit)

    def add_orbit_manual_points(self, name, points, colour, init_orbit):
        self.renderer.add_orbit_points(name, points, colour)
        self.addListItem((name, init_orbit, colour))

    def remove_orbit(self, ListItem):
        # Remove the orbit from the renderer
        index = self.OrbitList.row(ListItem)
        self.renderer.remove_orbit(index)
        self.OrbitList.takeItem(index)

    def edit_orbit(self, ListItem):
        # Edit the orbit in the renderer (remove the old one and add a new one with the same name but new keplerian elements and colour)
        pass

    def addListItem(self, orbit_info):
        item = QListWidgetItem(self.OrbitList)
        item_widget = OrbitListItemWidget(orbit_info)
        item.setSizeHint(item_widget.sizeHint())
        self.OrbitList.addItem(item)
        self.OrbitList.setItemWidget(item, item_widget)

        # Connect required signals
        item_widget.size_changed.connect(lambda *args, i=item, w=item_widget: i.setSizeHint(w.sizeHint()))
        item_widget.remove_requested.connect(lambda *args, i=item: self.remove_orbit(i))
        item_widget.edit_requested.connect(lambda *args, i=item: self.edit_orbit(i))