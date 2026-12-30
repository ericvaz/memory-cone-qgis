from qgis.core import QgsApplication
from qgis.PyQt.QtCore import Qt
from qgis.PyQt.QtGui import QIcon

from .provider import ICON, MemoryConeProvider


class MemoryConePlugin:
    def __init__(self, iface):
        self.iface = iface
        self.provider = self.action = self.panel = None

    def initProcessing(self):
        self.provider = MemoryConeProvider()
        QgsApplication.processingRegistry().addProvider(self.provider)

    def initGui(self):
        self.initProcessing()
        from .panel import MemoryConePanel
        self.panel = MemoryConePanel(self.iface)
        self.iface.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.panel)
        self.panel.hide()
        self.action = self.panel.toggleViewAction()
        self.action.setText("Memory Cone panel")
        self.action.setIcon(QIcon(ICON))
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu("Memory Cone", self.action)

    def unload(self):
        if self.action is not None:
            self.iface.removePluginMenu("Memory Cone", self.action)
            self.iface.removeToolBarIcon(self.action)
        if self.panel is not None:
            self.panel.shut_down()
            self.iface.removeDockWidget(self.panel)
            self.panel.deleteLater()
            self.panel = self.action = None
        if self.provider is not None:
            QgsApplication.processingRegistry().removeProvider(self.provider)
            self.provider = None
