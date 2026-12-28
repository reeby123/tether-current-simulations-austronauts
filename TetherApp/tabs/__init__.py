"""Add a tab: write a QWidget with title, set_result, set_index; list it in TABS."""
from .orbit3d import OrbitTab
from .environment import EnvironmentTab

TABS = [OrbitTab, EnvironmentTab]
