import numpy as np
from qgis.core import (Qgis, QgsProcessingParameterFeatureSink, QgsProcessingParameterFileDestination,
                       QgsProcessingParameterNumber)

from ..core import report, tests_of_memory as tm
from . import common


class ContagionCone(common.Algorithm):
    NAME, TITLE = "cone", "4. Measure the contagion cone"
    HELP = ("Asks whether a hexagon is more likely to enter a class when a hexagon one, two or three rings away entered "
            "it 0, 1, 2 or more maps earlier. A cone appears when the ratios fall with distance at short lags and fade "
            "more slowly further out.\n\n"
            "Hexagons are compared within the same year and the same number of ring-1 neighbours already in the class. "
            "The second table also fixes the share of the class inside the hexagon.")

    def initAlgorithm(self, config=None):
        self.add_cube()
        self.add_class("Class that spreads")
        self.addParameter(QgsProcessingParameterNumber("LAGS", "Longest lag, in maps", common.WHOLE, 6, False, 0, 20))
        self.add_exclude()
        self.add_filter()
        self.add_bootstrap()
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Cone table", Qgis.ProcessingSourceType.Vector))
        self.addParameter(QgsProcessingParameterFileDestination("REPORT", "Cone report", "HTML files (*.html)"))

    def compute(self, parameters, context, feedback):
        c = self.read_cube(parameters, context)
        k = c.class_index(self.parameterAsString(parameters, "CLASS", context))
        window, run = self.filter_settings(parameters, context)
        exclude, limit = self.exclusion(parameters, context, c)
        if exclude == k:
            raise ValueError("The class that spreads is also the class left out.")
        m, smooth, core = c.filtered(window, run, exclude, limit)
        c.describe(feedback, core)
        lags = min(self.parameterAsInt(parameters, "LAGS", context), c.T - 3)
        rec, exposed = tm.cone_records(m, smooth, core, c.rings, k, lags)
        reps = self.parameterAsInt(parameters, "REPLICATES", context)
        blocks = np.zeros(c.n, dtype=np.int64)
        blocks[core] = tm.spatial_blocks(c.x[core], c.y[core], self.parameterAsDouble(parameters, "BLOCK", context))
        weights = tm.bootstrap_weights(int(blocks[core].max()) + 1, reps, 2026) if reps else None
        keys = {"neighbours fixed": tm.combine((rec["cnt"], 7), (rec["t"], c.T)),
                "pixel mix fixed": tm.combine((rec["cnt"], 7), (rec["sbin"], 6), (rec["t"], c.T))}
        grids, rows, step = {lab: {d: {} for d in c.rings} for lab in keys}, [], 0
        for lab, key in keys.items():
            for d in c.rings:
                for tau in range(lags + 1):
                    if feedback.isCanceled():
                        return {}
                    seen, e = rec["t"] >= tau, exposed[d, tau]
                    r = tm.risk_ratio(seen & e, seen & ~e, rec["y"], key, blocks[rec["hex"]], weights, feedback.isCanceled)
                    grids[lab][d][tau] = r
                    rows.append([c.classes[k], lab, d, tau, r["ratio"], r["low"], r["high"], r["exposed"],
                                 r["exposed_events"]])
                    step += 1
                    feedback.setProgress(100 * step / (2 * len(c.rings) * (lags + 1)))
        fs = common.fields(("class", common.TEXT), ("control", common.TEXT), ("ring", common.INT), ("lag", common.INT),
                           ("ratio", common.DOUBLE), ("low", common.DOUBLE), ("high", common.DOUBLE),
                           ("exposed", common.INT), ("entries", common.INT))
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, fs, common.NO_GEOMETRY)
        common.write_rows(sink, fs, rows)
        common.finish(sink)
        name, first = common.pretty(c.classes[k]), grids["neighbours fixed"][1][0]
        if np.isfinite(first["ratio"]) and np.isfinite(first["low"]):
            text = ("A hexagon beside one that has just become {} is {:.2f} times as likely to follow as comparable "
                    "hexagons (95% interval {:.2f} to {:.2f}).").format(name, first["ratio"], first["low"], first["high"])
            if first["low"] <= 1 <= first["high"]:
                text += " The interval includes 1, so this is no clear sign of contagion."
        else:
            text = "There are too few entries into {} to measure a cone.".format(name)
        body = "<p><strong>{}</strong></p>".format(text)
        for lab, title in (("neighbours fixed", "Ratios by ring and lag"), ("pixel mix fixed", "With the pixel mix fixed")):
            body += "<h2>{}</h2>{}{}".format(title, report.cone_chart(grids[lab], c.unit), report.table(
                ["ring"] + ["lag {}".format(t) for t in range(lags + 1)],
                [["ring {}".format(d)] + [report.ratio(grids[lab][d][t]) for t in range(lags + 1)] for d in c.rings]))
        body += "<p class='note'>Darker cells mean a stronger link. A ratio of 1 means none. {:,} hexagons, {} to {}.</p>" \
            .format(int(core.sum()), c.years[0], c.years[-1])
        path = self.parameterAsFileOutput(parameters, "REPORT", context)
        with open(path, "w", encoding="utf-8") as f:
            f.write(report.page("Contagion cone: " + name, body))
        feedback.pushInfo(text)
        return {"OUTPUT": dest, "REPORT": path, "SUMMARY": text}
