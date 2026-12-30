"""What the algorithms share: reading rasters and cube layers, common parameters, tables."""
import os
import re

import numpy as np
from osgeo import gdal
from qgis.core import (Qgis, QgsFeature, QgsFeatureSink, QgsField, QgsFields, QgsGeometry, QgsPointXY,
                       QgsProcessingAlgorithm, QgsProcessingException, QgsProcessingParameterFeatureSource,
                       QgsProcessingParameterNumber, QgsProcessingParameterString, QgsUnitTypes, QgsWkbTypes)
from qgis.PyQt.QtCore import QMetaType
from qgis.PyQt.QtGui import QIcon

from ..core import cube, hexgrid, legends

ICON = os.path.join(os.path.dirname(os.path.dirname(__file__)), "icon.svg")
INT, DOUBLE, TEXT = QMetaType.Type.Int, QMetaType.Type.Double, QMetaType.Type.QString
WHOLE, REAL = Qgis.ProcessingNumberParameterType.Integer, Qgis.ProcessingNumberParameterType.Double
SHARE_FIELD = re.compile(r"^(.+)_(\d{4})$")


class Algorithm(QgsProcessingAlgorithm):
    NAME = TITLE = HELP = ""

    def createInstance(self):
        return type(self)()

    def name(self):
        return self.NAME

    def displayName(self):
        return self.TITLE

    def shortHelpString(self):
        return self.HELP

    def icon(self):
        return QIcon(ICON)

    def prepare_inputs(self, parameters, context, feedback):
        """Hook for algorithms that read project layers."""

    def prepareAlgorithm(self, parameters, context, feedback):
        try:
            self.prepare_inputs(parameters, context, feedback)
        except ValueError as err:
            feedback.reportError(str(err), True)       # QGIS drops the text of an exception raised here
            return False
        return True

    def processAlgorithm(self, parameters, context, feedback):
        try:
            return self.compute(parameters, context, feedback)
        except ValueError as err:                      # the engine explains bad input with ValueError
            raise QgsProcessingException(str(err))

    # parameters used by several algorithms

    def add_cube(self):
        self.addParameter(QgsProcessingParameterFeatureSource(
            "CUBE", "Space-time cube (hexagon layer)", [Qgis.ProcessingSourceType.VectorPolygon]))

    def add_class(self, title="Class to study"):
        self.addParameter(QgsProcessingParameterString("CLASS", title))

    def add_exclude(self):
        self.addParameter(QgsProcessingParameterString(
            "EXCLUDE", "Class whose hexagons are left out, such as water (optional)", optional=True))
        self.addParameter(QgsProcessingParameterNumber(
            "EXCLUDE_MAX", "Leave a hexagon out when that class ever exceeds this share", REAL, 0.25, False, 0, 1))

    def add_filter(self):
        self.addParameter(QgsProcessingParameterNumber(
            "WINDOW", "Flicker filter: running median, in maps (odd number)", WHOLE, 5, False, 1, 15))
        self.addParameter(QgsProcessingParameterNumber(
            "RUN", "Flicker filter: shortest stay that counts, in maps", WHOLE, 3, False, 1, 10))

    def add_bootstrap(self):
        self.addParameter(QgsProcessingParameterNumber(
            "BLOCK", "Bootstrap block side, in metres", REAL, 4000, False, 1))
        self.addParameter(QgsProcessingParameterNumber(
            "REPLICATES", "Bootstrap replicates (0 gives analytic intervals that treat rows as independent)",
            WHOLE, 1000, False, 0, 10000))

    def filter_settings(self, parameters, context):
        window = self.parameterAsInt(parameters, "WINDOW", context)
        if window % 2 == 0:
            raise ValueError("The running median needs an odd number of maps, such as 3 or 5.")
        return window, self.parameterAsInt(parameters, "RUN", context)

    def read_cube(self, parameters, context):
        return Cube(self.parameterAsSource(parameters, "CUBE", context))

    def exclusion(self, parameters, context, c):
        name = self.parameterAsString(parameters, "EXCLUDE", context).strip()
        return (c.class_index(name) if name else None), self.parameterAsDouble(parameters, "EXCLUDE_MAX", context)


class Cube:
    """A hexagon layer read back into arrays."""

    def __init__(self, source):
        if source is None:
            raise ValueError("The cube layer could not be read.")
        names = source.fields().names()
        if not {"q", "r"} <= set(names):
            raise ValueError("This layer is not a space-time cube. Make one with 'Build space-time cube' first.")
        classes, years = [], []
        for f in names:
            hit = SHARE_FIELD.match(f)
            if hit:
                if hit.group(1) not in classes:
                    classes.append(hit.group(1))
                years.append(int(hit.group(2)))
        self.classes, self.years = classes, sorted(set(years))
        want = ["{}_{}".format(c, y) for y in self.years for c in classes]
        missing = [f for f in want if f not in names]
        if missing or len(classes) < 2:
            raise ValueError("The cube layer lacks the share fields it needs ({}).".format(", ".join(missing[:5])))
        idx = [names.index(f) for f in ["q", "r"] + want]
        rows, self.geometry = [], []
        for feat in source.getFeatures():
            a = feat.attributes()
            rows.append([a[i] for i in idx])
            self.geometry.append(QgsGeometry(feat.geometry()))
        if not rows:
            raise ValueError("The cube layer is empty.")
        try:
            data = np.array(rows, dtype=float)
        except TypeError:
            raise ValueError("The cube layer has empty share values.")
        self.crs = source.sourceCrs()
        self.q, self.r = data[:, 0].astype(np.int64), data[:, 1].astype(np.int64)
        self.n, self.T, self.K = len(rows), len(self.years), len(classes)
        self.share = data[:, 2:].reshape(self.n, self.T, self.K).transpose(1, 0, 2)
        centre = [g.centroid().asPoint() for g in self.geometry]
        factor = metres_per_unit(self.crs)
        self.x = np.array([p.x() for p in centre]) * factor
        self.y = np.array([p.y() for p in centre]) * factor
        self.rings = hexgrid.ring_tables(self.q, self.r)
        self.core = hexgrid.core_mask(self.rings)
        step = np.diff(self.years)
        self.unit = "Years" if self.T > 1 and (step == 1).all() else "Maps"
        self.even = self.T < 2 or (step == step[0]).all()

    def class_index(self, name):
        s = legends.slug(name)
        if s not in self.classes:
            raise ValueError("The cube has no class '{}'. It has: {}.".format(name, ", ".join(self.classes)))
        return self.classes.index(s)

    def filtered(self, window, run, exclude=None, limit=0.25):
        """Filtered classes, smoothed shares and the core hexagons that stay in the analysis."""
        m, smooth = cube.flicker_filter(self.share, window, run)
        core = self.core.copy()
        if exclude is not None:
            core &= ~(smooth[:, :, exclude] > limit).any(0)
        if not core.any():
            raise ValueError("No hexagon has three complete rings of neighbours. Use smaller hexagons or a larger area.")
        return m, smooth, core

    def describe(self, feedback, core):
        feedback.pushInfo("{} hexagons, {} with three complete rings, {} maps from {} to {}.".format(
            self.n, int(core.sum()), self.T, self.years[0], self.years[-1]))
        if self.unit == "Maps":
            feedback.pushWarning("The maps are not one year apart, so every lag is counted in maps, not in years.")
        if not self.even:
            feedback.pushWarning("The gaps between maps are uneven, which makes the lags hard to interpret.")


def metres_per_unit(crs):
    return QgsUnitTypes.fromUnitToUnitFactor(crs.mapUnits(), Qgis.DistanceUnit.Meters)


class RasterSeries:
    """Land-cover maps on one grid: one single-band raster per year, or one raster with a band per year."""

    def __init__(self, layers, years_text):
        if not layers:
            raise ValueError("Add the land-cover rasters first.")
        self.crs = layers[0].crs()
        if not self.crs.isValid() or self.crs.isGeographic():
            raise ValueError("The rasters need a projected CRS, preferably equal-area, so that hexagons have a size "
                             "on the ground. Reproject them with nearest neighbour resampling first.")
        self.bands = []                                # (path, band)
        labels = []
        for lay in layers:
            path = lay.source()
            ds = gdal.Open(path)
            if ds is None:
                raise ValueError("'{}' could not be opened as a raster file.".format(lay.name()))
            shape, tf = (ds.RasterYSize, ds.RasterXSize), ds.GetGeoTransform()
            if not self.bands:
                self.shape, self.tf = shape, tf
            if shape != self.shape or not np.allclose(tf, self.tf, atol=abs(self.tf[1]) * 1e-3, rtol=0) \
                    or lay.crs() != self.crs:
                raise ValueError("'{}' is not on the same grid as '{}'. Align the rasters first (Raster > Align "
                                 "Rasters, nearest neighbour).".format(lay.name(), layers[0].name()))
            if ds.RasterCount > 1 and len(layers) > 1:
                raise ValueError("'{}' has several bands. Use single-band maps, or one raster with a band per year."
                                 .format(lay.name()))
            for b in range(1, ds.RasterCount + 1):
                self.bands.append((path, b))
                labels.append(os.path.basename(path) if len(layers) > 1 else ds.GetRasterBand(b).GetDescription())
        if years_text.strip():
            years = legends.parse_years(years_text)
        else:
            years = legends.years_from_names([lay.name() for lay in layers]) if len(layers) > 1 else None
            years = years or legends.years_from_names(labels)
            if years is None:
                raise ValueError("The years could not be read from the names. Type them, for example 2000-2019.")
        if len(years) != len(self.bands):
            raise ValueError("There are {} maps but {} years.".format(len(self.bands), len(years)))
        if len(set(years)) != len(years):
            raise ValueError("A year appears more than once.")
        order = np.argsort(years)
        self.years = [years[i] for i in order]
        self.bands = [self.bands[i] for i in order]
        if len(self.years) < 3:
            raise ValueError("At least three maps are needed.")
        self.open = [gdal.Open(p) for p, _ in self.bands]
        self.nodata = [ds.GetRasterBand(b).GetNoDataValue() for ds, (_, b) in zip(self.open, self.bands)]
        self.pixel_area = abs(self.tf[1] * self.tf[5] - self.tf[2] * self.tf[4])

    def blocks(self, rows=256):
        for y0 in range(0, self.shape[0], rows):
            yield y0, min(rows, self.shape[0] - y0)

    def read(self, i, y0, n, ranges):
        """Class index of one strip of map i."""
        values = self.open[i].GetRasterBand(self.bands[i][1]).ReadAsArray(0, y0, self.shape[1], n)
        if values is None:
            raise ValueError("The map for {} could not be read.".format(self.years[i]))
        return legends.classify(values, ranges, self.nodata[i])

    def centres(self, y0, n):
        c, r = np.meshgrid(np.arange(self.shape[1]) + 0.5, np.arange(y0, y0 + n) + 0.5)
        return self.tf[0] + c * self.tf[1] + r * self.tf[2], self.tf[3] + c * self.tf[4] + r * self.tf[5]


def fields(*specs):
    out = QgsFields()
    for name, kind in specs:
        out.append(QgsField(name, kind))
    return out


def plain(v):
    """A value QGIS can store: numpy scalars become Python ones and NaN becomes NULL."""
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


def write_rows(sink, fs, rows, geometry=None, feedback=None):
    for i, row in enumerate(rows):
        f = QgsFeature(fs)
        if geometry is not None:
            f.setGeometry(geometry[i])
        f.setAttributes([plain(v) for v in row])
        if not sink.addFeature(f, QgsFeatureSink.Flag.FastInsert):
            raise ValueError("A row could not be written to the output layer.")
        if feedback is not None and i % 500 == 0 and feedback.isCanceled():
            return


def finish(sink):
    """Write out what is still buffered. Before QGIS 3.42 this happens when the sink is released."""
    if hasattr(sink, "finalize"):
        sink.finalize()


def hexagon_geometry(q, r, size):
    return [QgsGeometry.fromPolygonXY([[QgsPointXY(*p) for p in ring]]) for ring in hexgrid.corners(q, r, size)]


def pretty(name):
    return name.replace("_", " ")


POLYGON, NO_GEOMETRY = QgsWkbTypes.Type.Polygon, QgsWkbTypes.Type.NoGeometry
