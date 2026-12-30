"""Class legends: which raster values belong to which broad class.

A legend is plain text with one class per line, for example

    artificial: 1-8
    agriculture: 9-15, 18
"""
import re

import numpy as np

CUSTOM = "Custom (type the classes below)"
PRESETS = {
    "European annual land cover 2000 to 2019, 30 m (Zenodo 4725429)":
        "artificial: 1-8\nagriculture: 9-15, 18\nsemi_natural: 16-17, 19-26\nwater: 27-33",
    "CORINE Land Cover (three-digit codes)":
        "artificial: 111-142\nagriculture: 211-244, 321\nsemi_natural: 311-313, 322-335\nwater: 411-523",
    "Annual NLCD, United States":
        "developed: 21-24\nagriculture: 81-82\nsemi_natural: 31, 41-43, 51-52, 71-74\nwater: 11-12, 90, 95",
    "ESA CCI / C3S land cover, 300 m":
        "urban: 190\nagriculture: 10-40\nsemi_natural: 50-153, 200-202\nwater: 160-180, 210-220",
}


def slug(name):
    s = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not s:
        raise ValueError("A class in the legend has no name.")
    return s


def parse(text):
    """Class names and the (low, high) value ranges of each."""
    names, ranges = [], []
    for line in re.split(r"[\n;]+", text):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError("Legend line '{}' should look like 'name: 1-8, 12'.".format(line.strip()))
        name, values = line.rsplit(":", 1)
        name = slug(name)
        if name in names:
            raise ValueError("The class '{}' appears twice in the legend.".format(name))
        rr = []
        for part in values.split(","):
            hit = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
            if not hit:
                raise ValueError("'{}' in the legend is not a value or a range such as 1-8.".format(part.strip()))
            lo = int(hit.group(1))
            hi = int(hit.group(2) or lo)
            if hi < lo:
                raise ValueError("The range {} to {} in the legend runs backwards.".format(lo, hi))
            rr.append((lo, hi))
        names.append(name)
        ranges.append(rr)
    if len(names) < 2:
        raise ValueError("The legend needs at least two classes.")
    spans = sorted((lo, hi, n) for n, rr in zip(names, ranges) for lo, hi in rr)
    for one, two in zip(spans, spans[1:]):
        if two[0] <= one[1]:
            raise ValueError("Value {} belongs to both '{}' and '{}'.".format(two[0], one[2], two[2]))
    return names, ranges


def classify(values, ranges, nodata=None):
    """Class index of each raster value, -1 for no data and for values outside the legend."""
    out = np.full(values.shape, -1, dtype=np.int64)
    for k, rr in enumerate(ranges):
        for lo, hi in rr:
            out[(values >= lo) & (values <= hi)] = k
    if nodata is not None and np.isfinite(nodata):
        out[values == nodata] = -1
    return out


def years_from_names(names):
    """The year in each file or layer name, or None when it cannot be told."""
    found = [re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", n) for n in names]
    depth = min((len(f) for f in found), default=0)
    for i in list(range(depth)):
        years = [int(f[i]) for f in found]
        if len(set(years)) == len(years):
            return years
    return None


def parse_years(text):
    """'2000-2019' or '2000, 2005, 2010'."""
    years = []
    for part in re.split(r"[,;\s]+", re.sub(r"\s*-\s*", "-", text.strip())):
        hit = re.fullmatch(r"(\d{4})(?:-(\d{4}))?", part)
        if not hit:
            raise ValueError("'{}' is not a year or a range such as 2000-2019.".format(part))
        a, b = int(hit.group(1)), int(hit.group(2) or hit.group(1))
        years.extend(range(a, b + 1))
    return years
