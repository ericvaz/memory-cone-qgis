"""Runs every tool and the panel on small synthetic maps, inside the Python of a QGIS installation."""
import os
import sys
import tempfile
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
for folder in ("/usr/share/qgis/python/plugins", os.environ.get("QGIS_PLUGINS", "")):
    if os.path.isdir(folder):
        sys.path.insert(0, folder)

import numpy as np  # noqa: E402
from osgeo import gdal, osr  # noqa: E402
from qgis.core import Qgis, QgsApplication, QgsProcessingFeedback, QgsProject, QgsVectorLayer  # noqa: E402
from qgis.PyQt.QtCore import QEventLoop, QTimer  # noqa: E402

gdal.UseExceptions()
work = tempfile.mkdtemp()
app = QgsApplication([], True, work, "desktop")
app.initQgis()
QgsApplication.qgisSettingsDirPath = staticmethod(lambda: work + "/")
print("QGIS", Qgis.version())

import processing  # noqa: E402
from processing.core.Processing import Processing  # noqa: E402

from memory_cone.panel import MemoryConePanel  # noqa: E402
from memory_cone.provider import MemoryConeProvider  # noqa: E402

Processing.initialize()
provider = MemoryConeProvider()
assert app.processingRegistry().addProvider(provider)


def maps(folder, n=240, years=range(2005, 2017), seed=5):
    """Blocky two-class land with a strip of water, in which land that held class 1 returns to it more often."""
    os.makedirs(folder, exist_ok=True)
    rng, srs, paths = np.random.default_rng(seed), osr.SpatialReference(), []
    srs.ImportFromEPSG(3035)
    state = rng.random((n // 6, n // 6)) < 0.3
    held = state.copy()
    for yr in years:
        a = np.kron(np.where(state, 1, 2), np.ones((6, 6), int)).astype(np.uint8)
        a[:, :12], a[:6] = 3, 0
        path = os.path.join(folder, "land_{}.tif".format(yr))
        ds = gdal.GetDriverByName("GTiff").Create(path, n, n, 1, gdal.GDT_Byte)
        ds.SetGeoTransform((3e6, 30, 0, 2e6, 0, -30))
        ds.SetProjection(srs.ExportToWkt())
        ds.GetRasterBand(1).SetNoDataValue(0)
        ds.GetRasterBand(1).WriteArray(a)
        ds = None
        paths.append(path)
        held |= state
        u = rng.random(state.shape)
        state = np.where(state, u > 0.12, u < np.where(held, 0.2, 0.05))
    return paths


paths = maps(os.path.join(work, "maps"))
out = lambda name: os.path.join(work, name)
LEGEND = "built: 1\nopen: 2\nwater: 3"
series = {"RASTERS": paths, "YEARS": "", "PRESET": 0, "LEGEND": LEGEND}
run = lambda name, **p: processing.run("memorycone:" + name, p)

cube = run("buildcube", **series, AREA=3, OUTPUT=out("cube.gpkg"))["OUTPUT"]
layer = QgsVectorLayer(cube, "cube", "ogr")
names = [f.name() for f in layer.fields()]
assert layer.featureCount() > 500 and "built_2005" in names and "water_2016" in names
for f in layer.getFeatures():
    total = sum(f["{}_2010".format(c)] for c in ("built", "open", "water"))
    assert abs(total - 1) < 1e-9
    assert abs(f.geometry().area() - 30000) < 1

test = dict(CUBE=cube, CLASS="built", EXCLUDE="water", REPLICATES=50, BLOCK=1500)
run("memorymap", CUBE=cube, CLASS="built", OUTPUT=out("memory.gpkg"))
assert QgsVectorLayer(out("memory.gpkg"), "m", "ogr").featureCount() == layer.featureCount()
print(run("reversion", **test, OUTPUT=out("rev.gpkg"), REPORT=out("rev.html"))["SUMMARY"])
print(run("cone", **test, OUTPUT=out("cone.gpkg"), REPORT=out("cone.html"))["SUMMARY"])
print(run("predict", CUBE=cube, CLASS="built", EXCLUDE="water", OUTPUT=out("p.gpkg"), REPORT=out("p.html"))["SUMMARY"])
for name in ("rev", "cone", "p"):
    with open(out(name + ".html"), encoding="utf-8") as f:
        assert "<svg" in f.read()
folder = run("memoryless", **series, FOLDER=out("null"))["FOLDER"]
assert len([f for f in os.listdir(folder) if f.endswith(".tif")]) == len(paths)

messages = []


class Listen(QgsProcessingFeedback):
    def reportError(self, text, fatalError=False):
        messages.append(text)


try:
    processing.run("memorycone:buildcube", {**series, "YEARS": "2005-2007", "OUTPUT": "memory:"}, feedback=Listen())
    raise SystemExit("A wrong number of years was accepted.")
except Exception as err:
    assert "12 maps but 3 years" in " ".join(messages + [str(err)])


class Iface:
    def mainWindow(self):
        return None


def wait(panel, limit=90):
    start, loop, timer = time.time(), QEventLoop(), QTimer()
    timer.timeout.connect(lambda: loop.quit() if panel.go.isEnabled() or time.time() - start > limit else None)
    timer.start(50)
    (getattr(loop, "exec", None) or loop.exec_)()
    assert panel.go.isEnabled(), "The panel did not finish."


panel = MemoryConePanel(Iface())
panel.run()
assert "Add the land-cover maps" in panel.results.toPlainText()
panel.add_maps(paths[::-1])
assert panel.table.item(0, 1).text() == "2005"
panel.legend.setPlainText(LEGEND)
assert panel.target.currentText() == "built" and panel.exclude.currentText() == "water"
panel.area.setValue(3)
panel.replicates.setValue(50)
panel.checks["predict"].setChecked(True)
panel.folder.setFilePath(work)
panel.run()
wait(panel)
print(panel.results.toPlainText())
assert len(QgsProject.instance().mapLayers()) == 5
panel.target.setCurrentText("open")
panel.run()
assert panel.steps == 4, "The cube should be used again."
panel.cancel()
wait(panel)
assert "Cancelled" in panel.results.toPlainText()
print("All QGIS checks passed.")
sys.stdout.flush()
os._exit(0)                                            # skip the slow teardown of a windowless QGIS
