# Memory Cone

A QGIS plugin that measures land-use memory in a series of land-cover maps.

Land keeps a history. A field that was scrub five years ago may be more likely to turn back to scrub than a field that never was, and a new road or housing estate may draw more building around it for years. Memory Cone takes one land-cover raster per year and tells you whether your maps show this, how strong it is, and whether it helps to predict what changes next.

![The Memory Cone panel after a run on the Lisbon sample](docs/panel.png)

## What it does

| Tool | Question it answers | Output |
|---|---|---|
| 1. Build space-time cube | What is each place made of, year by year? | Hexagon layer with class shares |
| 2. Map land-use memory | Where does land carry a memory of this class? | Styled hexagon map |
| 3. Test for reversion | Is land that once held a class more likely to return to it? | Table and report |
| 4. Measure the contagion cone | How do new conversions spread through neighbours and years? | Table and report |
| 5. Predict the next entries | Does a place's own history improve prediction? | Probability map and report |
| 6. Simulate maps without memory | How much apparent memory would appear by accident? | Benchmark rasters |

The panel runs tools 1 to 5 in one go. All six are also in the Processing toolbox, so they work in batch mode, in the Model Designer and from Python.

![Memory map of semi-natural land around Lisbon](docs/memory_map.png)

*Semi-natural land around Lisbon. Blue hexagons hold the class in 2019, orange ones held it within the last seven years, and pale orange ones held it earlier.*

## Install

You need QGIS 3.40 or later, including QGIS 4. There is nothing else to install, because the plugin only uses the NumPy that comes with QGIS.

1. Download `memory_cone.zip` from the [latest release](https://github.com/ericvaz/memory-cone-qgis/releases/latest).
2. In QGIS, open Plugins > Manage and Install Plugins > Install from ZIP, and choose the file. If the plugin does not show up in the list, tick "Show also experimental plugins" in the settings of that window.
3. Open the panel from its toolbar button or from Plugins > Memory Cone.

## Try it on Lisbon

The folder `sample_data/lisbon` holds 20 annual maps of a 40 by 40 km window around Lisbon, 2000 to 2019.

1. In the panel, press **Add files** and select the 20 maps. The years are read from the file names.
2. Choose the legend **European annual land cover 2000 to 2019**.
3. Keep `semi_natural` as the class to study and `water` as the class to leave out.
4. Press **Run**. It takes about half a minute.

The maps load into the project, and the panel sums up each result with a link to its report.

## Using your own maps

* **One grid.** All rasters need the same extent, cell size and projected CRS, preferably equal-area. Use Raster > Align Rasters with nearest neighbour resampling if they differ.
* **Classes, not measurements.** The rasters hold class codes. The legend groups them into broad classes, one per line, such as `forest: 41-43`. The button *List the values in the first map* gives you a start. Presets cover the European annual series, CORINE, Annual NLCD and ESA CCI. Read a preset before you use it and edit it as you see fit, since any grouping is a judgement.
* **Regular steps.** Lags are counted in maps. Annual series work best. Ten maps is the least for prediction, and fifteen or more give steadier results.
* **Hexagon size.** Aim for 50 pixels or more in a hexagon. The default of 10.5 ha holds about 117 pixels at 30 m.

## How it works

**Cube.** Pixels are counted into hexagons laid out in the CRS of the maps. Each hexagon and year holds the share of its pixels in every class. Hexagons at the ragged edge are dropped.

**Flicker filter.** Annual classifications flicker, and flicker looks like memory. The filter takes a centred five-map running median of the shares, then absorbs any stay shorter than three maps.

**Reversion test.** Hexagons that held a class some years ago are compared with hexagons that never did, within strata that share the current class, the number of neighbours in the class, the year, and the share of the class inside the hexagon. A finer version fixes the margin, which is the gap between the class and the leading class in that year, because land close to the threshold changes hands easily with or without a history. Another version also fixes the first map. The estimate is a Mantel-Haenszel risk ratio with a spatial block bootstrap interval, and a ratio of 1 means no memory.

**Contagion cone.** The same comparison, where the exposure is a new entry into the class one, two or three rings away and some years earlier.

**Residual memory.** A fading mean of past shares, *r(t) = (1 − δ) r(t − 1) + δ x(t)*, normalized for the length of the series. About 1/δ maps are remembered.

**Prediction.** A logistic model that reads present composition is compared with one that also reads the hexagon's own history, on years held out from training. The score is the figure of merit at a fixed quantity of change.

## Reading the results with care

* A ratio above 1 shows that history carries information. It does not show that history is the cause, since soils, ownership and zoning also persist.
* Aggregating pixels can create some apparent memory. Run tool 6, pass its maps through the same steps, and compare.
* Small areas have few conversions. The reports give the number of returns and entries behind each result, and single-city predictions are often too thin to settle anything.
* The prediction uses land cover alone. It is a baseline and leaves out roads, terrain and policy.

## From Python

```python
import processing

cube = processing.run("memorycone:buildcube", {
    "RASTERS": paths, "YEARS": "2000-2019", "PRESET": 0,
    "LEGEND": "artificial: 1-8\nagriculture: 9-15, 18\nsemi_natural: 16-17, 19-26\nwater: 27-33",
    "AREA": 10.5, "OUTPUT": "cube.gpkg"})["OUTPUT"]

processing.run("memorycone:reversion", {
    "CUBE": cube, "CLASS": "semi_natural", "EXCLUDE": "water",
    "OUTPUT": "reversion.gpkg", "REPORT": "reversion.html"})
```

The engine in `memory_cone/core` needs only NumPy and does not import QGIS, so it can be used in a notebook as well.

## Authors and citation

Memory Cone is created by [Eric Vaz](https://orcid.org/0000-0003-1738-2677) (Toronto Metropolitan University) and [Alysha van Duynhoven](https://orcid.org/0000-0002-4625-5426) (Wilfrid Laurier University). If you use it in your work, please cite it with the details in [CITATION.cff](CITATION.cff), or with the *Cite this repository* button on GitHub. A paper on the method is in preparation.

## How the code was written

The code was written with Claude Code (Anthropic, model Claude Opus 5.6) in December 2026, under the direction of Eric Vaz. The method comes from the authors' research. The code is checked by the automated tests in `tests`, against maps with a known answer, and against the authors' earlier results for 18 European cities. The authors are responsible for the software.

## Help and contributions

Questions, bugs and ideas are welcome in the [issues](https://github.com/ericvaz/memory-cone-qgis/issues). See [CONTRIBUTING.md](CONTRIBUTING.md) to work on the code.

## Licence

The code is under the [MIT License](LICENSE), copyright Eric Vaz and Alysha van Duynhoven. The Lisbon sample is under CC BY 4.0, with credit to its authors in [sample_data/README.md](sample_data/README.md).
