import numpy as np
from qgis.core import (Qgis, QgsProcessingParameterFeatureSink, QgsProcessingParameterFileDestination,
                       QgsProcessingParameterNumber)

from ..core import report, tests_of_memory as tm
from . import common

FEW = 30


def verdict(name, r, lo, hi, unit):
    if not np.isfinite(r["ratio"]):
        return "There are too few returns to {} to test for memory.".format(name)
    span = "{} to {} {}".format(lo, hi, unit.lower())
    text = ("Land that held {} {} earlier is {:.2f} times as likely to return to it as comparable land that did not "
            "(95% interval {:.2f} to {:.2f}).").format(name, span, r["ratio"], r["low"], r["high"])
    if not np.isfinite(r["low"]):
        text = "The ratio for {} is {:.2f}, but there are too few returns for an interval.".format(name, r["ratio"])
    elif r["low"] <= 1 <= r["high"]:
        text += " The interval includes 1, so this is no clear sign of memory."
    elif r["high"] < 1:
        text += " Such land is less likely to return, the opposite of memory."
    if r["exposed_events"] < FEW:
        text += " Only {} returns were seen, so read it with care.".format(r["exposed_events"])
    return text


def margin_note(r):
    if not np.isfinite(r["low"]):
        return ""
    text = " With the margin to the leading class fixed as well, the ratio is {:.2f} ({:.2f} to {:.2f}).".format(
        r["ratio"], r["low"], r["high"])
    if r["low"] <= 1:
        text += " The first ratio may then only reflect land that sits close to the threshold."
    return text


class ReversionTest(common.Algorithm):
    NAME, TITLE = "reversion", "3. Test for reversion"
    HELP = ("Asks whether land that once held a class is more likely to return to it than comparable land that did "
            "not.\n\n"
            "Hexagons are compared only within strata: the same target class, current class, number of neighbours in "
            "the target class and year, and then also the same share of the target class inside the hexagon (the pixel "
            "mix). A finer control fixes the margin instead, the gap in that year between the target class and the leading "
            "class, because land just below the threshold returns easily with or without a history. The last control keeps only hexagons that were outside the class in the first map and adds "
            "their shares, and those of rings 1 and 2, in that map. Ratios are Mantel-Haenszel risk ratios, and 1 means "
            "no memory. Intervals come from a spatial block bootstrap.\n\n"
            "The raw and filtered lines in the report show how much apparent memory is classification flicker.")

    def initAlgorithm(self, config=None):
        self.add_cube()
        self.add_class("Class to study (every class is tabulated)")
        self.addParameter(QgsProcessingParameterNumber("FROM", "Held at least this many maps ago", common.WHOLE, 3, False, 1))
        self.addParameter(QgsProcessingParameterNumber("TO", "Held at most this many maps ago", common.WHOLE, 7, False, 1))
        self.add_exclude()
        self.add_filter()
        self.add_bootstrap()
        self.addParameter(QgsProcessingParameterFeatureSink("OUTPUT", "Reversion table", Qgis.ProcessingSourceType.Vector))
        self.addParameter(QgsProcessingParameterFileDestination("REPORT", "Reversion report", "HTML files (*.html)"))

    def compute(self, parameters, context, feedback):
        c = self.read_cube(parameters, context)
        focus = c.class_index(self.parameterAsString(parameters, "CLASS", context))
        lo, hi = (self.parameterAsInt(parameters, p, context) for p in ("FROM", "TO"))
        if hi < lo or lo > c.T - 2:
            raise ValueError("With {} maps, the class can have been held 1 to {} maps ago.".format(c.T, c.T - 2))
        window, run = self.filter_settings(parameters, context)
        exclude, limit = self.exclusion(parameters, context, c)
        m, smooth, core = c.filtered(window, run, exclude, limit)
        c.describe(feedback, core)
        raw = tm.reversion_records(c.share.argmax(2), smooth, core, c.rings[1])
        rec = tm.reversion_records(m, smooth, core, c.rings[1], c.share)
        near = np.concatenate([c.rings[1], c.rings[2]], 1)
        base_nb = np.zeros((c.n, c.K), dtype=np.int64)
        base_nb[core] = tm.share_bin(c.share[0][near[core]].mean(1))
        keys = tm.reversion_keys(rec, c.T, c.K, tm.share_bin(c.share[0]), base_nb)
        raw_key = tm.reversion_keys(raw, c.T, c.K)["basic"]
        fresh = m[0][rec["hex"]] != rec["k"]

        reps = self.parameterAsInt(parameters, "REPLICATES", context)
        blocks = np.zeros(c.n, dtype=np.int64)
        blocks[core] = tm.spatial_blocks(c.x[core], c.y[core], self.parameterAsDouble(parameters, "BLOCK", context))
        n_blocks = int(blocks[core].max()) + 1
        weights = tm.bootstrap_weights(n_blocks, reps, 2026) if reps else None
        if reps and n_blocks < 20:
            feedback.pushWarning("Only {} blocks for the bootstrap. Use smaller blocks for steadier intervals.".format(n_blocks))

        def ratio(R, key, k, a, b, only=None):
            sel = R["k"] == k
            if only is not None:
                sel = sel & only
            return tm.risk_ratio(sel & (R["gap"] >= a) & (R["gap"] <= b), sel & (R["gap"] == 0), R["y"], key,
                                 blocks[R["hex"]], weights, feedback.isCanceled)

        gaps = range(1, min(10, c.T - 2) + 1)
        jobs = [("raw classes", g, g, focus, raw, raw_key, None) for g in gaps]
        jobs += [("flicker filtered", g, g, focus, rec, keys["basic"], None) for g in gaps if g >= run]
        jobs += [("pixel mix fixed", g, g, focus, rec, keys["mix"], None) for g in gaps if g >= run]
        jobs += [("margin fixed", g, g, focus, rec, keys["margin"], None) for g in gaps if g >= run]
        for k in range(c.K):
            if k != exclude:
                jobs += [("raw classes", lo, hi, k, raw, raw_key, None),
                         ("flicker filtered", lo, hi, k, rec, keys["basic"], None),
                         ("pixel mix fixed", lo, hi, k, rec, keys["mix"], None),
                         ("margin fixed", lo, hi, k, rec, keys["margin"], None),
                         ("first map fixed", lo, hi, k, rec, keys["baseline"], fresh)]
        results = []
        for i, (label, a, b, k, R, key, only) in enumerate(jobs):
            if feedback.isCanceled():
                return {}
            results.append((label, a, b, k, ratio(R, key, k, a, b, only)))
            feedback.setProgress(100 * (i + 1) / len(jobs))

        fs = common.fields(("class", common.TEXT), ("control", common.TEXT), ("held_from", common.INT),
                           ("held_to", common.INT), ("ratio", common.DOUBLE), ("low", common.DOUBLE),
                           ("high", common.DOUBLE), ("exposed", common.INT), ("returns", common.INT),
                           ("controls", common.INT), ("control_entries", common.INT))
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, fs, common.NO_GEOMETRY)
        common.write_rows(sink, fs, ([c.classes[k], label, a, b, r["ratio"], r["low"], r["high"], r["exposed"],
                                      r["exposed_events"], r["controls"], r["control_events"]]
                                     for label, a, b, k, r in results))
        common.finish(sink)

        head = len(jobs) - 5 * (c.K - (exclude is not None))
        windows = results[head:]
        pick = {(label, k): r for label, _, _, k, r in windows}
        name = common.pretty(c.classes[focus])
        if focus != exclude:
            text = verdict(name, pick["pixel mix fixed", focus], lo, hi, c.unit) + margin_note(pick["margin fixed", focus])
        else:
            text = "The class to study is also the class left out."
        lines = [(lab, {a: r for l2, a, _, _, r in results[:head] if l2 == lab})
                 for lab in ("raw classes", "flicker filtered", "pixel mix fixed", "margin fixed")]
        labels = ("raw classes", "flicker filtered", "pixel mix fixed", "margin fixed", "first map fixed")
        rows = [[common.pretty(c.classes[k])] + [report.ratio(pick[lab, k]) for lab in labels]
                + [pick["pixel mix fixed", k]["exposed_events"]] for k in range(c.K) if k != exclude]
        ci = ("from a spatial block bootstrap with {:,} replicates of {:,} blocks".format(reps, n_blocks) if reps
              else "analytic and treat hexagon-years as independent, so they are too narrow")
        body = ("<p><strong>{}</strong></p><h2>Return to {} by time since it was held</h2>{}"
                "<p class='note'>A ratio of 1 means no memory. The drop from the first series to the last is how much "
                "apparent memory comes from classification flicker and leftover pixels. Aggregation alone can still lift "
                "the ratio above 1, so compare it with the ratio from 'Simulate maps without memory'.</p>"
                "<h2>Every class, held {} to {} {} ago</h2>{}"
                "<p class='note'>95% intervals are {}. Returns are counted with the pixel mix fixed. {:,} hexagons, "
                "{} to {}.</p>").format(
            text, name, report.decay_chart(lines, c.unit), lo, hi, c.unit.lower(),
            report.table(["class"] + list(labels) + ["returns"], rows), ci, int(core.sum()), c.years[0], c.years[-1])
        path = self.parameterAsFileOutput(parameters, "REPORT", context)
        with open(path, "w", encoding="utf-8") as f:
            f.write(report.page("Reversion test: " + name, body))
        feedback.pushInfo(text)
        return {"OUTPUT": dest, "REPORT": path, "SUMMARY": text}
