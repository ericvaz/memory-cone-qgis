import os

from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon

from .algorithms.build_cube import BuildCube
from .algorithms.cone import ContagionCone
from .algorithms.memory_map import MemoryMap
from .algorithms.memoryless import MemorylessMaps
from .algorithms.predict_entries import PredictEntries
from .algorithms.reversion import ReversionTest

ICON = os.path.join(os.path.dirname(__file__), "icon.svg")


class MemoryConeProvider(QgsProcessingProvider):
    def id(self):
        return "memorycone"

    def name(self):
        return "Memory Cone"

    def icon(self):
        return QIcon(ICON)

    def loadAlgorithms(self):
        for alg in (BuildCube, MemoryMap, ReversionTest, ContagionCone, PredictEntries, MemorylessMaps):
            self.addAlgorithm(alg())
