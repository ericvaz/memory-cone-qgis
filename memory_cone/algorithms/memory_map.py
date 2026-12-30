import numpy as np
from qgis.core import (Qgis, QgsProcessingParameterFeatureSink, QgsProcessingParameterNumber)

from ..core import cube
from . import common, style


class MemoryMap(common.Algorithm):
    NAME, TITLE = "memorymap", "2. Map land-use memory"
    HELP = ("Maps the memory each hexagon carries of one class at the end of the series.\n\n"
            "status: whether the hexagon holds the class, held it recently, held it longer ago, or never held it "
            "(flicker-filtered classes).\n"
            "since: maps since it last held the class.\n"
            "entries: how often it entered the class.\n"
            "share: the present share of its pixels in the class.\n"
            "memory: the residual memory, a fading mean of past shares. Delta sets how fast it fades, and 1/delta is "
            "roughly the memory length in maps.\n"
            "memory_gap: memory less the present share. Positive values mark land that held more of the class than it "
            "does today.")

    def initAlgorithm(self, config=None):
        self.add_cube()
        self.add_class()
        self.addParameter(QgsProcessingParameterNumber(
            "DELTA", "Delta, the rate at which memory fades", common.REAL, 0.2, False, 0.001, 1))
        self.addParameter(QgsProcessingParameterNumber(
            "RECENT", "Recently held means within this many maps", common.WHOLE, 7, False, 1))
        self.add_filter()
        self.addParameter(QgsProcessingParameterFeatureSink(
            "OUTPUT", "Memory map", Qgis.ProcessingSourceType.VectorPolygon))

    def compute(self, parameters, context, feedback):
        c = self.read_cube(parameters, context)
        k = c.class_index(self.parameterAsString(parameters, "CLASS", context))
        window, run = self.filter_settings(parameters, context)
        recent = self.parameterAsInt(parameters, "RECENT", context)
        m, _ = cube.flicker_filter(c.share, window, run)
        is_k = m == k
        last = cube.last_held(is_k)[-1]
        since = np.where(last >= 0, c.T - 1 - last, -1)
        entries = (is_k[1:] & ~is_k[:-1]).sum(0)
        share = c.share[:, :, k]
        memory = cube.residual_memory(share, self.parameterAsDouble(parameters, "DELTA", context))[-1]
        status = np.select([since == 0, (since > 0) & (since <= recent), since > recent],
                           [style.HOLDS, style.RECENT, style.EARLIER], style.NEVER)
        fs = common.fields(("q", common.INT), ("r", common.INT), ("class_now", common.TEXT), ("status", common.TEXT),
                           ("since", common.INT), ("entries", common.INT), ("share", common.DOUBLE),
                           ("past_max", common.DOUBLE), ("memory", common.DOUBLE), ("memory_gap", common.DOUBLE))
        sink, dest = self.parameterAsSink(parameters, "OUTPUT", context, fs, common.POLYGON, c.crs)
        rows = ([c.q[i], c.r[i], c.classes[m[-1, i]], str(status[i]), None if since[i] < 0 else since[i], entries[i],
                 share[-1, i], share[:-1, i].max(), memory[i], memory[i] - share[-1, i]] for i in range(c.n))
        common.write_rows(sink, fs, rows, c.geometry, feedback)
        common.finish(sink)
        style.attach(context, dest, "status")
        n = {s: int((status == s).sum()) for s in (style.HOLDS, style.RECENT, style.EARLIER)}
        name = common.pretty(c.classes[k])
        text = ("At the last map, {:,} of {:,} hexagons are {}. Another {:,} held it within the last {} maps, and {:,} "
                "held it longer ago.").format(n[style.HOLDS], c.n, name, n[style.RECENT], recent, n[style.EARLIER])
        feedback.pushInfo(text)
        return {"OUTPUT": dest, "SUMMARY": text}
