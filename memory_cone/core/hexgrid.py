"""Pointy-top hexagons in the plane of a projected CRS, addressed by axial coordinates (q, r).

The lattice is anchored on the CRS origin, so two study areas in the same CRS and with the same
hexagon area always share one lattice.
"""
import numpy as np

SQ3 = np.sqrt(3.0)
DIRECTIONS = np.array([(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)])


def size_from_area(area):
    """Centre-to-corner distance of a hexagon with the given area."""
    return float(np.sqrt(2.0 * area / (3.0 * SQ3)))


def to_axial(x, y, size):
    """Axial coordinates of the hexagon that contains each point."""
    qf = (SQ3 / 3.0 * x - y / 3.0) / size
    rf = (2.0 / 3.0 * y) / size
    sf = -qf - rf
    q, r, s = np.rint(qf), np.rint(rf), np.rint(sf)
    dq, dr, ds = np.abs(q - qf), np.abs(r - rf), np.abs(s - sf)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    q = np.where(fix_q, -r - s, q)
    r = np.where(fix_r, -q - s, r)
    return q.astype(np.int64), r.astype(np.int64)


def centres(q, r, size):
    q, r = np.asarray(q, float), np.asarray(r, float)
    return size * SQ3 * (q + r / 2.0), size * 1.5 * r


def corners(q, r, size):
    """Closed ring of seven corners per hexagon, shape (n, 7, 2)."""
    cx, cy = centres(q, r, size)
    ang = np.pi / 180.0 * (60.0 * np.arange(7) - 30.0)
    return np.stack([cx[:, None] + size * np.cos(ang), cy[:, None] + size * np.sin(ang)], axis=2)


def ring_offsets(d):
    """Axial offsets of the 6d hexagons at ring distance d."""
    out, pos = [], DIRECTIONS[4] * d
    for step in DIRECTIONS:
        for _ in range(d):
            out.append(tuple(pos))
            pos = pos + step
    return np.array(out)


def encode(q, r):
    """One sortable integer per (q, r)."""
    return (np.asarray(q, np.int64) << 32) + (np.asarray(r, np.int64) + (1 << 31))


def ring_tables(q, r, max_ring=3):
    """Row index of every hexagon at ring 1..max_ring, -1 where the lattice has no such hexagon."""
    q, r = np.asarray(q, np.int64), np.asarray(r, np.int64)
    code = encode(q, r)
    order = np.argsort(code)
    ranked = code[order]
    if np.any(ranked[1:] == ranked[:-1]):
        raise ValueError("The layer holds the same hexagon more than once.")
    tables = {}
    for d in range(1, max_ring + 1):
        off = ring_offsets(d)
        want = encode(q[:, None] + off[:, 0], r[:, None] + off[:, 1])
        pos = np.minimum(np.searchsorted(ranked, want), len(ranked) - 1)
        tables[d] = np.where(ranked[pos] == want, order[pos], -1)
    return tables


def core_mask(rings):
    """Hexagons whose rings are all complete."""
    ok = None
    for tab in rings.values():
        full = (tab >= 0).all(1)
        ok = full if ok is None else ok & full
    return ok
