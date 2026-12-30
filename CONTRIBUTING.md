# Contributing

**Report a bug.** Open an issue with your QGIS version (Help > About), your operating system, what you did, and the message you saw. A small raster that shows the problem helps a great deal.

**Suggest a feature or a legend preset.** Open an issue and say what you would use it for. For a preset, link the official class list.

**Work on the code.** Fork the repository, make a branch, and open a pull request.

* `memory_cone/core` is the engine. It uses NumPy only and never imports QGIS.
* `memory_cone/algorithms` holds the Processing tools, and `memory_cone/panel.py` the panel.
* Run the engine tests with `python -m unittest tests.test_core`.
* Run the QGIS tests with the Python of your QGIS installation: `python tests/run_in_qgis.py`.
* Make the installable file with `python package.py`.

Please add a test with any change to the engine. By contributing you agree that your work is released under the licence of the project.
