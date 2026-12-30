"""The hexagonal space-time cube: class shares by year, the flicker filter and the residual memory."""
import numpy as np

from . import hexgrid


class HexCounter:
    """Counts pixels per hexagon, year and class, one raster block at a time."""

    def __init__(self, size, n_years, n_classes):
        self.size, self.T, self.K = size, n_years, n_classes
        self.parts = []

    def add(self, x, y, classes):
        """x, y: pixel centres (n,). classes: (T, n) class index, -1 for no data."""
        q, r = hexgrid.to_axial(x, y, self.size)
        code, inv = np.unique(hexgrid.encode(q, r), return_inverse=True)
        n = code.size
        counts = np.zeros((self.T, n, self.K), dtype=np.int64)
        for t in range(self.T):
            ok = classes[t] >= 0
            counts[t] = np.bincount(inv[ok] * self.K + classes[t][ok], minlength=n * self.K).reshape(n, self.K)
        some = counts.sum((0, 2)) > 0
        self.parts.append((code[some], counts[:, some]))

    def result(self, min_fill=0.9):
        """q, r, share (T, n, K) and valid pixel count of the hexagons that are well covered in every year.

        A hexagon is kept when its smallest yearly count of valid pixels reaches min_fill times the median.
        """
        code = np.concatenate([p[0] for p in self.parts]) if self.parts else np.empty(0, np.int64)
        if code.size == 0:
            raise ValueError("No valid pixels were found. Check the class legend against the raster values.")
        uniq, inv = np.unique(code, return_inverse=True)
        total = np.zeros((self.T, uniq.size, self.K), dtype=np.int64)
        start = 0
        for c, cnt in self.parts:
            idx = inv[start:start + c.size]
            total[:, idx] += cnt                       # codes are unique inside a block
            start += c.size
        npx = total.sum(2).min(0)
        some = npx > 0
        if not some.any():
            raise ValueError("No hexagon has valid pixels in every year.")
        keep = some & (npx >= min_fill * np.median(npx[some]))
        total = total[:, keep]
        q = uniq[keep] >> 32
        r = (uniq[keep] & 0xFFFFFFFF) - (1 << 31)
        return q, r, total / total.sum(2, keepdims=True), npx[keep]


def running_median(share, window=5):
    """Centred running median over time, with the end years repeated."""
    if window <= 1:
        return share
    half = window // 2
    padded = np.concatenate([np.repeat(share[:1], half, 0), share, np.repeat(share[-1:], half, 0)])
    return np.stack([np.median(padded[t:t + window], axis=0) for t in range(share.shape[0])])


def trailing_median(share, window=5):
    """Backward running median: the value at t uses years up to t only."""
    return np.stack([np.median(share[max(0, t - window + 1):t + 1], axis=0) for t in range(share.shape[0])])


def min_run(m, k=3):
    """Absorb interior runs shorter than k years into the run before them."""
    m = m.copy()
    T = m.shape[0]
    for i in np.flatnonzero((m[1:] != m[:-1]).any(0)):
        s = m[:, i]
        while True:
            starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1, T]
            short = [(a, b) for a, b in zip(starts[:-1], starts[1:]) if b - a < k and a > 0 and b < T]
            if not short:
                break
            a, b = short[0]
            s[a:b] = s[a - 1]
        m[:, i] = s
    return m


def flicker_filter(share, window=5, run=3):
    """Filtered class (T, n) and smoothed shares (T, n, K)."""
    smooth = running_median(share, window)
    m = smooth.argmax(2)
    return (min_run(m, run) if run > 1 else m), smooth


def residual_memory(share, delta=0.2):
    """Exponentially fading mean of past shares, normalized by the weights available so far."""
    out, num, den = np.empty_like(share), np.zeros(share.shape[1:]), 0.0
    for t in range(share.shape[0]):
        num = (1 - delta) * num + share[t]
        den = (1 - delta) * den + 1
        out[t] = num / den
    return out


def last_held(is_k):
    """For every year and hexagon, the latest year index up to t in which the class was held, or -1."""
    out, last = np.empty(is_k.shape, dtype=np.int64), np.full(is_k.shape[1], -1, dtype=np.int64)
    for t in range(is_k.shape[0]):
        last = np.where(is_k[t], t, last)
        out[t] = last
    return out
