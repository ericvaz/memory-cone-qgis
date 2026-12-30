import os

import numpy as np
from osgeo import gdal
from qgis.core import QgsProcessingParameterFolderDestination, QgsProcessingParameterNumber

from . import common
from .build_cube import add_series, read_series


class MemorylessMaps(common.Algorithm):
    NAME, TITLE = "memoryless", "6. Simulate maps without memory"
    HELP = ("Makes a benchmark series in which nothing remembers. Starting from the first map, every pixel follows an "
            "independent first-order Markov chain with the average transition rates of the real series.\n\n"
            "Run the benchmark through the same cube and tests as the real maps. Aggregating pixels can create some "
            "apparent memory on its own, so what matters is how far the real ratios stand above these ones. The output "
            "folder also holds legend.txt, the legend to use with the simulated maps.")

    def initAlgorithm(self, config=None):
        add_series(self)
        self.addParameter(QgsProcessingParameterNumber("SEED", "Random seed", common.WHOLE, 2026, False, 0))
        self.addParameter(QgsProcessingParameterFolderDestination("FOLDER", "Folder for the simulated maps"))

    def prepare_inputs(self, parameters, context, feedback):
        self.inputs = read_series(self, parameters, context)

    def compute(self, parameters, context, feedback):
        names, ranges, series = self.inputs
        T, K = len(series.years), len(names)
        if K > 254:
            raise ValueError("The legend has too many classes.")
        folder = self.parameterAsString(parameters, "FOLDER", context)
        os.makedirs(folder, exist_ok=True)
        moves = np.zeros(K * K)
        for y0, n in series.blocks():
            if feedback.isCanceled():
                return {}
            now = series.read(0, y0, n, ranges)
            for t in range(1, T):
                new = series.read(t, y0, n, ranges)
                ok = (now >= 0) & (new >= 0)
                moves += np.bincount(now[ok] * K + new[ok], minlength=K * K)
                now = new
            feedback.setProgress(50 * (y0 + n) / series.shape[0])
        moves = moves.reshape(K, K)
        total = moves.sum(1, keepdims=True)
        rates = np.where(total > 0, moves / np.maximum(total, 1), np.eye(K))
        edge = np.cumsum(rates, axis=1)
        rng = np.random.default_rng(self.parameterAsInt(parameters, "SEED", context))
        paths = [os.path.join(folder, "memoryless_{}.tif".format(yr)) for yr in series.years]
        used = {os.path.realpath(p) for p, _ in series.bands}
        if used & {os.path.realpath(p) for p in paths}:
            raise ValueError("The output folder holds the input maps. Choose another folder.")
        out = []
        for path in paths:
            ds = gdal.GetDriverByName("GTiff").Create(path, series.shape[1], series.shape[0], 1, gdal.GDT_Byte,
                                                      ["COMPRESS=DEFLATE"])
            if ds is None:
                raise ValueError("Could not write to {}.".format(path))
            ds.SetGeoTransform(series.tf)
            ds.SetProjection(series.open[0].GetProjection())
            ds.GetRasterBand(1).SetNoDataValue(0)
            out.append(ds)
        for y0, n in series.blocks():
            if feedback.isCanceled():
                return {}
            now = series.read(0, y0, n, ranges)
            ok = now >= 0
            for t in range(T):
                if t:
                    u = rng.random(int(ok.sum()))
                    now[ok] = np.minimum((u[:, None] >= edge[now[ok]]).sum(1), K - 1)
                out[t].GetRasterBand(1).WriteArray((now + 1).astype(np.uint8), 0, y0)
            feedback.setProgress(50 + 50 * (y0 + n) / series.shape[0])
        for ds in out:
            ds.FlushCache()
        del out
        legend = "\n".join("{}: {}".format(nm, i + 1) for i, nm in enumerate(names))
        with open(os.path.join(folder, "legend.txt"), "w", encoding="utf-8") as f:
            f.write(legend + "\n")
        feedback.pushInfo("Legend for these maps:\n" + legend)
        return {"FOLDER": folder, "LEGEND": legend}
