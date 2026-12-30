import numpy as np
from qgis.core import (Qgis, QgsProcessingParameterEnum, QgsProcessingParameterFeatureSink,
                       QgsProcessingParameterMultipleLayers, QgsProcessingParameterNumber,
                       QgsProcessingParameterString)

from ..core import hexgrid, legends
from ..core.cube import HexCounter
from . import common


def add_series(alg):
    """Raster, year and legend parameters."""
    alg.addParameter(QgsProcessingParameterMultipleLayers(
        "RASTERS", "Land-cover maps, one per year (or one raster with a band per year)", Qgis.ProcessingSourceType.Raster))
    alg.addParameter(QgsProcessingParameterString(
        "YEARS", "Years in the order of the maps, such as 2000-2019 (blank reads them from the names)", optional=True))
    alg.addParameter(QgsProcessingParameterEnum(
        "PRESET", "Class legend", [legends.CUSTOM] + list(legends.PRESETS), defaultValue=0))
    alg.addParameter(QgsProcessingParameterString(
        "LEGEND", "Custom legend: one class per line, as name: values", multiLine=True, optional=True))


def read_series(alg, parameters, context):
    """Called from prepareAlgorithm, because project layers belong to the main thread."""
    preset = alg.parameterAsEnum(parameters, "PRESET", context)
    text = list(legends.PRESETS.values())[preset - 1] if preset else alg.parameterAsString(parameters, "LEGEND", context)
    names, ranges = legends.parse(text)
    series = common.RasterSeries(alg.parameterAsLayerList(parameters, "RASTERS", context),
                                 alg.parameterAsString(parameters, "YEARS", context))
    return names, ranges, series


class BuildCube(common.Algorithm):
    NAME, TITLE = "buildcube", "1. Build space-time cube"
    HELP = ("Aggregates a series of land-cover rasters to hexagons. Each hexagon stores the share of its pixels in "
            "every class and year, which is what the other tools read.\n\n"
            "The rasters must share one grid and a projected CRS, preferably equal-area. The legend groups raster "
            "values into broad classes, one per line, for example\n\nartificial: 1-8\nagriculture: 9-15, 18\n\n"
            "Values outside the legend count as no data. A hexagon is kept when its valid pixels reach 90% of the "
            "median hexagon in every year. The default of 10.5 ha is close to an H3 hexagon at resolution 9.")

    def initAlgorithm(self, config=None):
        add_series(self)
        self.addParameter(QgsProcessingParameterNumber(
            "AREA", "Hexagon area, in hectares", common.REAL, 10.5, False, 0.0001))
        self.addParameter(QgsProcessingParameterFeatureSink(
            "OUTPUT", "Space-time cube", Qgis.ProcessingSourceType.VectorPolygon))

    def prepare_inputs(self, parameters, context, feedback):
        self.inputs = read_series(self, parameters, context)

    def compute(self, parameters, context, feedback):
        names, ranges, series = self.inputs
        area = self.parameterAsDouble(parameters, "AREA", context) * 1e4 / common.metres_per_unit(series.crs) ** 2
        pixels = area / series.pixel_area
        if pixels < 7:
            raise ValueError("A hexagon would hold only {:.1f} pixels. Use larger hexagons.".format(pixels))
        if pixels < 30:
            feedback.pushWarning("A hexagon holds about {:.0f} pixels, so its class shares are coarse.".format(pixels))
        size, T, K = hexgrid.size_from_area(area), len(series.years), len(names)
        feedback.pushInfo("Years: {}. About {:.0f} pixels in a hexagon.".format(
            ", ".join(map(str, series.years)), pixels))
        counter = HexCounter(size, T, K)
        for y0, n in series.blocks():
            if feedback.isCanceled():
                return {}
            maps = np.stack([series.read(i, y0, n, ranges).ravel() for i in range(T)])
            if (maps >= 0).any():
                x, y = series.centres(y0, n)
                counter.add(x.ravel(), y.ravel(), maps)
            feedback.setProgress(80 * (y0 + n) / series.shape[0])
        q, r, share, npx = counter.result()
        empty = [nm for k, nm in enumerate(names) if share[:, :, k].max() == 0]
        if empty:
            feedback.pushWarning("No pixels were found for: {}. Check the legend.".format(", ".join(empty)))

        fs = common.fields(("q", common.INT), ("r", common.INT), ("pixels", common.INT),
                           *[("{}_{}".format(nm, yr), common.DOUBLE) for yr in series.years for nm in names])
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, fs, common.POLYGON, series.crs)
        flat = share.transpose(1, 0, 2).reshape(len(q), T * K)
        rows = ([int(a), int(b), int(c)] + v.tolist() for a, b, c, v in zip(q, r, npx, flat))
        common.write_rows(sink, fs, rows, common.hexagon_geometry(q, r, size), feedback)
        common.finish(sink)
        feedback.pushInfo("{} hexagons written.".format(len(q)))
        return {"OUTPUT": dest, "HEXAGONS": len(q), "CLASSES": ",".join(names)}
