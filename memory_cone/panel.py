"""The Memory Cone panel: add rasters, choose a class, run, and read the results in QGIS."""
import datetime
import os
import tempfile
from html import escape

import numpy as np
from osgeo import gdal
from qgis.core import (QgsApplication, QgsProcessingAlgRunnerTask, QgsProcessingContext, QgsProcessingFeedback,
                       QgsProject, QgsRasterLayer, QgsVectorLayer)
from qgis.gui import QgsDockWidget, QgsFileWidget
from qgis.PyQt.QtCore import Qt, QUrl
from qgis.PyQt.QtGui import QDesktopServices
from qgis.PyQt.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                                 QFrame, QGroupBox, QHBoxLayout, QHeaderView, QLabel, QPlainTextEdit, QProgressBar,
                                 QPushButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QTextBrowser,
                                 QVBoxLayout, QWidget)

from .algorithms import style
from .core import legends

ANALYSES = [("memorymap", "Map the memory of this class", True),
            ("reversion", "Test whether land returns to it", True),
            ("cone", "Measure how it spreads (contagion cone)", True),
            ("predict", "Predict where it appears next (10 maps or more)", False)]
MAX_LISTED = 40


class Feedback(QgsProcessingFeedback):
    """Keeps the messages of a run so that the panel can show them."""

    def __init__(self):
        super().__init__(False)
        self.warnings, self.errors = [], []

    def pushWarning(self, text):
        self.warnings.append(text)
        super().pushWarning(text)

    def reportError(self, text, fatalError=False):
        self.errors.append(text)
        super().reportError(text, fatalError)


class MemoryConePanel(QgsDockWidget):
    def __init__(self, iface):
        super().__init__("Memory Cone", iface.mainWindow() if iface is not None else None)
        self.setObjectName("MemoryConePanel")
        self.task = self.feedback = self.context = None
        self.queue, self.steps, self.done, self.cube, self.cube_key = [], 0, 0, None, None
        self.had_water = False
        self._build()
        self._legend_changed()

    # layout

    def _build(self):
        body = QWidget()
        v = QVBoxLayout(body)

        maps = QGroupBox("1. Land-cover maps, one per year")
        g = QVBoxLayout(maps)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Map", "Year"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(130)
        g.addWidget(self.table)
        row = QHBoxLayout()
        for text, slot in (("Add files...", self._add_files), ("Add from project", self._add_layers),
                           ("Remove", self._remove)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        g.addLayout(row)
        v.addWidget(maps)

        classes = QGroupBox("2. Classes")
        form = QFormLayout(classes)
        self.preset = QComboBox()
        self.preset.addItems([legends.CUSTOM] + list(legends.PRESETS))
        self.preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        form.addRow("Legend", self.preset)
        self.legend = QPlainTextEdit()
        self.legend.setPlaceholderText("One class per line, for example\nartificial: 1-8\nagriculture: 9-15, 18")
        self.legend.setMaximumHeight(100)
        self.legend.textChanged.connect(self._legend_changed)
        form.addRow(self.legend)
        b = QPushButton("List the values in the first map")
        b.clicked.connect(self._list_values)
        form.addRow(b)
        self.target, self.exclude = QComboBox(), QComboBox()
        for w in (self.target, self.exclude):
            w.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        form.addRow("Class to study", self.target)
        form.addRow("Leave out", self.exclude)
        self.exclude.setToolTip("Hexagons that are ever more than a quarter this class are left out. "
                                "Water is the usual choice, because shorelines flicker.")
        v.addWidget(classes)

        what = QGroupBox("3. Analysis")
        g = QVBoxLayout(what)
        self.checks = {}
        for key, text, on in ANALYSES:
            self.checks[key] = QCheckBox(text)
            self.checks[key].setChecked(on)
            g.addWidget(self.checks[key])
        form = QFormLayout()
        self.area = QDoubleSpinBox()
        self.area.setRange(0.01, 1e6)
        self.area.setValue(10.5)
        self.area.setSuffix(" ha")
        self.area.setToolTip("10.5 ha is close to an H3 hexagon at resolution 9.")
        form.addRow("Hexagon area", self.area)
        self.lo, self.hi = QSpinBox(), QSpinBox()
        self.lo.setRange(1, 50)
        self.hi.setRange(1, 50)
        self.lo.setValue(3)
        self.hi.setValue(7)
        row = QHBoxLayout()
        for w in (self.lo, QLabel("to"), self.hi, QLabel("maps ago")):
            row.addWidget(w)
        form.addRow("Held the class", row)
        self.replicates = QSpinBox()
        self.replicates.setRange(0, 10000)
        self.replicates.setValue(500)
        self.replicates.setToolTip("Bootstrap replicates for the intervals. Use 1,000 or more for results you report.")
        form.addRow("Replicates", self.replicates)
        self.folder = QgsFileWidget()
        self.folder.setStorageMode(QgsFileWidget.StorageMode.GetDirectory)
        self.folder.lineEdit().setPlaceholderText("Temporary folder")
        form.addRow("Save in", self.folder)
        g.addLayout(form)
        v.addWidget(what)
        v.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        # Without this QGIS opens the panel too narrow and cuts off its right side.
        scroll.setMinimumWidth(body.minimumSizeHint().width() + scroll.verticalScrollBar().sizeHint().width())

        # Run, progress and results stay in view below the settings, which scroll.
        whole = QWidget()
        v = QVBoxLayout(whole)
        v.setContentsMargins(0, 0, 0, 6)
        v.addWidget(scroll, 3)
        row = QHBoxLayout()
        self.go, self.stop = QPushButton("Run"), QPushButton("Cancel")
        self.go.clicked.connect(self.run)
        self.stop.clicked.connect(self.cancel)
        self.stop.setEnabled(False)
        row.addWidget(self.go)
        row.addWidget(self.stop)
        v.addLayout(row)
        self.bar = QProgressBar()
        self.bar.hide()
        v.addWidget(self.bar)
        self.results = QTextBrowser()
        self.results.setOpenLinks(False)
        self.results.anchorClicked.connect(QDesktopServices.openUrl)
        self.results.setMinimumHeight(110)
        self.results.setPlaceholderText("Results appear here.")
        v.addWidget(self.results, 1)
        self.setWidget(whole)

    # maps

    def add_maps(self, paths):
        have = {self.table.item(i, 0).data(Qt.ItemDataRole.UserRole) for i in range(self.table.rowCount())}
        for p in paths:
            if p in have:
                continue
            i = self.table.rowCount()
            self.table.insertRow(i)
            item = QTableWidgetItem(os.path.basename(p))
            item.setData(Qt.ItemDataRole.UserRole, p)
            item.setToolTip(p)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.table.setItem(i, 0, item)
            self.table.setItem(i, 1, QTableWidgetItem(""))
        years = legends.years_from_names([self.table.item(i, 0).text() for i in range(self.table.rowCount())])
        for i, y in enumerate(years or []):
            self.table.item(i, 1).setText(str(y))
        if years:
            self.table.sortItems(1)

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add land-cover maps", "",
                                                "Rasters (*.tif *.tiff *.img *.vrt *.asc);;All files (*)")
        self.add_maps(paths)

    def _add_layers(self):
        self.add_maps([lay.source() for lay in QgsProject.instance().mapLayers().values()
                       if isinstance(lay, QgsRasterLayer) and lay.providerType() == "gdal"])

    def _remove(self):
        for i in sorted({x.row() for x in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(i)

    def maps(self):
        """Paths and the years text. A single raster with a band per year may leave its year empty."""
        paths, years = [], []
        for i in range(self.table.rowCount()):
            paths.append(self.table.item(i, 0).data(Qt.ItemDataRole.UserRole))
            years.append(self.table.item(i, 1).text().strip())
        if not paths:
            raise ValueError("Add the land-cover maps first.")
        if len(paths) == 1:
            return paths, years[0]
        for p, y in zip(paths, years):
            if len(legends.parse_years(y) if y else []) != 1:
                raise ValueError("Type the year of {}.".format(os.path.basename(p)))
        return paths, ", ".join(years)

    # classes

    def _preset_changed(self, i):
        if i:
            self.legend.setPlainText(list(legends.PRESETS.values())[i - 1])
        self.legend.setReadOnly(i > 0)

    def _legend_changed(self):
        try:
            names = legends.parse(self.legend.toPlainText())[0]
        except ValueError:
            names = []
        keep, out = self.target.currentText(), self.exclude.currentText()
        self.target.clear()
        self.target.addItems(names)
        self.exclude.clear()
        self.exclude.addItems(["(nothing)"] + names)
        if keep in names:
            self.target.setCurrentText(keep)
        elif "semi_natural" in names:
            self.target.setCurrentText("semi_natural")
        if out in names:
            self.exclude.setCurrentText(out)
        elif "water" in names and not self.had_water:
            self.exclude.setCurrentText("water")
        self.had_water = "water" in names

    def _list_values(self):
        if not self.table.rowCount():
            return self._say("Add the land-cover maps first.")
        ds = gdal.Open(self.table.item(0, 0).data(Qt.ItemDataRole.UserRole))
        if ds is None:
            return self._say("The first map could not be opened.")
        band = ds.GetRasterBand(1)
        nodata, found = band.GetNoDataValue(), set()
        for y in range(0, ds.RasterYSize, 512):
            found.update(np.unique(band.ReadAsArray(0, y, ds.RasterXSize, min(512, ds.RasterYSize - y))).tolist())
            if len(found) > MAX_LISTED + 1:
                return self._say("The first map has more than {} values, so it does not look like a map of classes."
                                 .format(MAX_LISTED))
        values = sorted(int(x) for x in found if x == x and x != nodata and x >= 0)
        self.preset.setCurrentIndex(0)
        self.legend.setPlainText("\n".join("class_{0}: {0}".format(x) for x in values))
        self._say("Rename the classes, and join values that belong together, as in <i>forest: 41-43</i>.")

    # running

    def run(self):
        try:
            paths, years = self.maps()
            legend = self.legend.toPlainText()
            legends.parse(legend)
            target = self.target.currentText()
            exclude = self.exclude.currentText() if self.exclude.currentIndex() > 0 else ""
            chosen = [k for k, _, _ in ANALYSES if self.checks[k].isChecked()]
            if not chosen:
                raise ValueError("Choose at least one analysis.")
            if exclude == target:
                raise ValueError("The class to study cannot also be left out.")
            if self.hi.value() < self.lo.value():
                raise ValueError("The range of maps ago runs backwards.")
        except ValueError as err:
            return self._say(escape(str(err)))
        base = self.folder.filePath().strip() or tempfile.gettempdir()
        stamp = datetime.datetime.now().strftime("memory_cone_%Y%m%d_%H%M%S")
        self.out, i = os.path.join(base, stamp), 2
        while os.path.exists(self.out):
            self.out, i = os.path.join(base, "{}_{}".format(stamp, i)), i + 1
        try:
            os.makedirs(self.out)
        except OSError as err:
            return self._say("The output folder could not be made: {}".format(escape(str(err))))
        self.results.clear()
        self.group = None
        self.name = target.replace("_", " ")
        key = (tuple(paths), years, legend, self.area.value(),
               tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in paths))
        self.queue = []
        if key != self.cube_key or not (self.cube and os.path.exists(self.cube)):
            self.cube, self.next_key = os.path.join(self.out, "cube.gpkg"), key
            self.cube_key = None
            self.queue.append(("buildcube", {"RASTERS": paths, "YEARS": years, "PRESET": 0, "LEGEND": legend,
                                             "AREA": self.area.value(), "OUTPUT": self.cube}))
        file = lambda what, ext: os.path.join(self.out, "{}_{}.{}".format(target, what, ext))
        common = {"CUBE": self.cube, "CLASS": target}
        tests = {**common, "EXCLUDE": exclude, "REPLICATES": self.replicates.value()}
        jobs = {"memorymap": {**common, "OUTPUT": file("memory", "gpkg")},
                "reversion": {**tests, "FROM": self.lo.value(), "TO": self.hi.value(),
                              "OUTPUT": file("reversion", "gpkg"), "REPORT": file("reversion", "html")},
                "cone": {**tests, "OUTPUT": file("cone", "gpkg"), "REPORT": file("cone", "html")},
                "predict": {**common, "EXCLUDE": exclude, "OUTPUT": file("prediction", "gpkg"),
                            "REPORT": file("prediction", "html")}}
        self.queue += [(k, jobs[k]) for k in chosen]
        self.steps, self.done = len(self.queue), 0
        self.go.setEnabled(False)
        self.stop.setEnabled(True)
        self.bar.setValue(0)
        self.bar.show()
        self._next()

    def _next(self):
        if not self.queue:
            return self._finish("Saved in <a href='{}'>{}</a>".format(
                QUrl.fromLocalFile(self.out).toString(), escape(self.out)))
        self.current, params = self.queue.pop(0)
        alg = QgsApplication.processingRegistry().algorithmById("memorycone:" + self.current)
        self.bar.setFormat(alg.displayName().split(". ")[-1] + "  %p%")
        self.feedback, self.context = Feedback(), QgsProcessingContext()
        self.context.setProject(QgsProject.instance())
        self.feedback.progressChanged.connect(self._progress)
        ok, why = alg.checkParameterValues(params, self.context)
        if not ok:
            return self._finish("<b>Stopped.</b> " + escape(why))
        self.task = QgsProcessingAlgRunnerTask(alg, params, self.context, self.feedback)
        self.task.executed.connect(self._executed)
        QgsApplication.taskManager().addTask(self.task)

    def _progress(self, p):
        self.bar.setValue(int((100 * self.done + p) / max(self.steps, 1)))

    def _executed(self, ok, res):
        step, fb = self.current, self.feedback
        self.task = None
        for w in fb.warnings:
            self.results.append("<p><i>Note: {}</i></p>".format(escape(w)))
        if fb.isCanceled():
            return self._finish("Cancelled.")
        if not ok:
            why = " ".join(fb.errors) or "The step failed. The QGIS log has the details."
            title = dict((k, t) for k, t, _ in ANALYSES).get(step, "Build the space-time cube")
            self.results.append("<p><b>{}:</b> {}</p>".format(escape(title), escape(why)))
            if step == "buildcube":
                return self._finish("Nothing else was run.")
        elif step == "buildcube":
            self.cube_key = self.next_key
            self._load(self.cube, "Space-time cube", visible=False)
        else:
            text = "<p>{}".format(escape(res.get("SUMMARY", "")))
            if res.get("REPORT"):
                text += " <a href='{}'>Open the report</a>".format(QUrl.fromLocalFile(res["REPORT"]).toString())
            self.results.append(text + "</p>")
            title, kind = {"memorymap": ("Memory of {}", "status"), "reversion": ("Reversion table: {}", None),
                           "cone": ("Cone table: {}", None), "predict": ("Chance of new {}", "probability")}[step]
            self._load(res["OUTPUT"], title.format(self.name), kind)
        self.done += 1
        self._next()

    def _load(self, path, title, kind=None, visible=True):
        layer = QgsVectorLayer(path, title, "ogr")
        if not layer.isValid():
            self.results.append("<p>{} could not be loaded.</p>".format(escape(path)))
            return
        if kind:
            style.apply(layer, kind)
        project = QgsProject.instance()
        if self.group is None:
            self.group = project.layerTreeRoot().insertGroup(0, "Memory Cone: " + self.name)
        project.addMapLayer(layer, False)
        if kind:  # the newest map goes on top, and the one before it is switched off
            for node in self.group.findLayers():
                node.setItemVisibilityChecked(False)
            self.group.insertLayer(0, layer).setItemVisibilityChecked(visible)
        else:
            self.group.addLayer(layer).setItemVisibilityChecked(visible)

    def _finish(self, text):
        self.queue = []
        self.go.setEnabled(True)
        self.stop.setEnabled(False)
        self.bar.hide()
        self.results.append("<p>{}</p>".format(text))

    def cancel(self):
        """Ask the running step to stop. Cancelling the task itself is unsafe while it is still queued."""
        self.queue = []
        if self.feedback is not None:
            self.feedback.cancel()

    def shut_down(self):
        if self.task is not None:
            try:
                self.task.executed.disconnect(self._executed)
            except TypeError:
                pass
            self.cancel()

    def _say(self, text):
        self.results.setHtml("<p>{}</p>".format(text))
