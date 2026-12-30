"""Default styling for the output maps."""
from qgis.core import (QgsCategorizedSymbolRenderer, QgsFillSymbol, QgsGraduatedSymbolRenderer,
                       QgsProcessingLayerPostProcessorInterface, QgsRendererCategory, QgsRendererRange)

HOLDS, RECENT, EARLIER, NEVER = "holds the class", "held it recently", "held it earlier", "never held it"
COLOURS = {HOLDS: "#257de0", RECENT: "#f47230", EARLIER: "#f6c6a8", NEVER: "#ececea"}
CHANCE = [(0, 1, "#0d3f77", "top 1% of chances"), (1, 5, "#257de0", "top 1 to 5%"), (5, 10, "#7fb0ec", "top 5 to 10%"),
          (10, 25, "#cfe1f8", "top 10 to 25%"), (25, 100, "#ececea", "the rest")]


def symbol(colour):
    return QgsFillSymbol.createSimple({"color": colour, "outline_color": "255,255,255,90", "outline_width": "0.05"})


def apply(layer, kind):
    if kind == "status":
        cats = [QgsRendererCategory(s, symbol(c), s) for s, c in COLOURS.items()]
        layer.setRenderer(QgsCategorizedSymbolRenderer("status", cats))
    else:
        ranges = [QgsRendererRange(lo, hi, symbol(c), text) for lo, hi, c, text in CHANCE]
        layer.setRenderer(QgsGraduatedSymbolRenderer("rank_pct", ranges))
    layer.triggerRepaint()


class PostProcessor(QgsProcessingLayerPostProcessorInterface):
    alive = []                                         # QGIS keeps no reference of its own

    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def postProcessLayer(self, layer, context, feedback):
        apply(layer, self.kind)


def attach(context, dest, kind):
    if context.willLoadLayerOnCompletion(dest):
        p = PostProcessor(kind)
        PostProcessor.alive = PostProcessor.alive[-20:] + [p]
        context.layerToLoadOnCompletionDetails(dest).setPostProcessor(p)
