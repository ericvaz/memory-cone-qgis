import numpy as np
from qgis.core import (Qgis, QgsProcessingParameterFeatureSink, QgsProcessingParameterFileDestination,
                       QgsProcessingParameterNumber)

from ..core import predict, report
from . import common, style


class PredictEntries(common.Algorithm):
    NAME, TITLE = "predict", "5. Predict the next entries"
    HELP = ("Tests whether a hexagon's own history helps to predict where a class appears next, and maps the chance of "
            "entry after the last map.\n\n"
            "Two logistic models are trained on the early years and scored on held-out later years. The first reads the "
            "present composition of the hexagon and its rings, and the second adds the hexagon's own history. An entry "
            "counts when the class appears and stays for three maps. The figure of merit is hits divided by hits, misses "
            "and false alarms, with the quantity of change taken as known, so it scores where change is placed and not "
            "how much there is.\n\n"
            "The map uses the model with history, refitted on every confirmed year. The probability is the chance of a "
            "lasting entry at the next map. No roads, terrain, population or policy are included, so treat it as a "
            "baseline and not as a full land-use forecast. At least 10 maps are needed.")

    def initAlgorithm(self, config=None):
        self.add_cube()
        self.add_class("Class to predict")
        self.addParameter(QgsProcessingParameterNumber(
            "TEST", "Years held out for testing (fewer are used when the series is short)", common.WHOLE, 5, False, 1, 20))
        self.addParameter(QgsProcessingParameterNumber(
            "DELTA", "Delta, the rate at which memory fades", common.REAL, 0.2, False, 0.001, 1))
        self.add_exclude()
        self.addParameter(QgsProcessingParameterFeatureSink(
            "OUTPUT", "Predicted entries", Qgis.ProcessingSourceType.VectorPolygon))
        self.addParameter(QgsProcessingParameterFileDestination("REPORT", "Prediction report", "HTML files (*.html)"))

    def compute(self, parameters, context, feedback):
        c = self.read_cube(parameters, context)
        k = c.class_index(self.parameterAsString(parameters, "CLASS", context))
        exclude, limit = self.exclusion(parameters, context, c)
        if exclude == k:
            raise ValueError("The class to predict is also the class left out.")
        most = c.T - 2 * predict.PERSIST - 3
        if most < 1:
            raise ValueError("Prediction needs at least 10 maps, and this series has {}.".format(c.T))
        n_test = min(self.parameterAsInt(parameters, "TEST", context), most)
        pred = predict.Predictors(c.share, c.rings, c.core, k, exclude, limit,
                                  self.parameterAsDouble(parameters, "DELTA", context))
        c.describe(feedback, pred.core)
        res = predict.evaluate(pred, n_test)
        feedback.setProgress(50)
        p, events = predict.forecast(pred)
        feedback.setProgress(80)
        fs = common.fields(("q", common.INT), ("r", common.INT), ("class_now", common.TEXT), ("probability", common.DOUBLE),
                           ("rank_pct", common.DOUBLE), ("share", common.DOUBLE), ("memory_gap", common.DOUBLE))
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, fs, common.POLYGON, c.crs)
        at = np.flatnonzero(np.isfinite(p))
        rank = np.empty(at.size)
        rank[np.argsort(-p[at], kind="stable")] = 100 * np.arange(1, at.size + 1) / max(at.size, 1)
        now, gap = pred.raw[-1], pred.memory[-1] - c.share[-1, :, k]
        common.write_rows(sink, fs, ([c.q[i], c.r[i], c.classes[now[i]], p[i], rank[j], c.share[-1, i, k], gap[i]]
                                     for j, i in enumerate(at)), [c.geometry[i] for i in at], feedback)
        common.finish(sink)
        style.attach(context, dest, "probability")

        name, f = common.pretty(c.classes[k]), res["fom"]
        gain = 100 * (f["history"] / f["present"] - 1) if f["present"] > 0 else float("nan")
        if f["history"] > f["present"]:
            text = "On held-out years, the hexagon's own history raises the figure of merit for {} from {:.3f} to {:.3f}{}." \
                .format(name, f["present"], f["history"], " ({:+.0f}%)".format(gain) if np.isfinite(gain) else "")
        else:
            text = "On held-out years, the hexagon's own history does not improve the prediction of {}: the figure of " \
                   "merit is {:.3f} without it and {:.3f} with it.".format(name, f["present"], f["history"])
        if res["test_events"] < 200:
            text += " Only {} entries could be tested, so a difference this size may be chance.".format(res["test_events"])
        yr = c.years
        body = ("<p><strong>{}</strong></p><h2>Figure of merit on held-out years</h2>{}{}"
                "<p class='note'>Trained on forecasts from {} to {} and tested on forecasts from {} to {}. The map refits "
                "the model with history on all {:,} confirmed entries and covers the {:,} hexagons outside the class.</p>"
                ).format(text, report.bar_chart([("chance", f["random"]), ("present composition", f["present"]),
                                                 ("with own history", f["history"])]),
                         report.table(["model", "figure of merit"], [["chance", "{:.3f}".format(f["random"])],
                                      ["present composition", "{:.3f}".format(f["present"])],
                                      ["with own history", "{:.3f}".format(f["history"])]]),
                         yr[res["train"][0]], yr[res["train"][-1]], yr[res["test"][0]], yr[res["test"][-1]], events, at.size)
        path = self.parameterAsFileOutput(parameters, "REPORT", context)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(report.page("Predicting entries into " + name, body))
        feedback.pushInfo(text)
        return {"OUTPUT": dest, "REPORT": path, "SUMMARY": text}
