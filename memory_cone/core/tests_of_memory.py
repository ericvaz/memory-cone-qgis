"""The reversion test and the contagion cone, with Mantel-Haenszel ratios and a spatial block bootstrap."""
import numpy as np

SHARE_BINS = np.array([0, .05, .1, .2, .3, .4, 1.01])
MARGIN_BINS = np.array([.01, .02, .03, .05, .075, .1, .15, .2, .3, .4, .6])


def share_bin(v):
    return np.clip(np.searchsorted(SHARE_BINS, v, side="right") - 1, 0, len(SHARE_BINS) - 2)


def margin_bin(share, k):
    """How far class k is from holding the hexagon: the largest other share minus its own, in 12 bins.

    The bins are narrow near zero, where a few pixels decide the class.
    """
    share = np.asarray(share)
    return np.searchsorted(MARGIN_BINS, np.delete(share, k, axis=1).max(1) - share[:, k])


def spatial_blocks(x, y, block):
    bx = ((x - x.min()) // block).astype(np.int64)
    by = ((y - y.min()) // block).astype(np.int64)
    return np.unique(bx * (by.max() + 1) + by, return_inverse=True)[1]


def combine(*pairs):
    """Mixed-radix stratum key from (values, number of levels) pairs."""
    key = np.zeros(np.asarray(pairs[0][0]).shape, dtype=np.int64)
    for v, n in pairs:
        key = key * int(n) + v
    return key


def reversion_records(m, smooth, core, ring1, share=None):
    """One row per hexagon-year at risk of entering each class.

    gap is the number of years since the hexagon last held the class, 0 if it has not held it so far. With the
    unsmoothed shares, mbin is the margin of the class in year t, which uses no later map.
    """
    T, n = m.shape
    K = smooth.shape[2]
    last = np.full((n, K), -1)
    out = {f: [] for f in ("hex", "t", "k", "cur", "cnt", "sbin", "gap", "y") + (("mbin",) if share is not None else ())}
    for t in range(1, T - 1):
        last[np.arange(n), m[t - 1]] = t - 1
        for k in range(K):
            at = np.flatnonzero(core & (m[t] != k))
            lk = last[at, k]
            out["hex"].append(at)
            out["t"].append(np.full(at.size, t))
            out["k"].append(np.full(at.size, k))
            out["cur"].append(m[t, at])
            out["cnt"].append((m[t][ring1[at]] == k).sum(1))
            out["sbin"].append(share_bin(smooth[t, at, k]))
            if share is not None:
                out["mbin"].append(margin_bin(share[t, at], k))
            out["gap"].append(np.where(lk < 0, 0, t - lk))
            out["y"].append(m[t + 1, at] == k)
    return {f: np.concatenate(v) for f, v in out.items()}


def reversion_keys(rec, T, K, base_own=None, base_nb=None):
    """Stratum keys: basic, with the pixel mix, and with the first-year baseline as well."""
    basic = [(rec["k"], K), (rec["cur"], K), (rec["cnt"], 7)]
    keys = {"basic": combine(*basic, (rec["t"], T)),
            "mix": combine(*basic, (rec["sbin"], 6), (rec["t"], T))}
    if "mbin" in rec:
        keys["margin"] = combine(*basic, (rec["mbin"], len(MARGIN_BINS) + 1), (rec["t"], T))
    if base_own is not None:
        own, nb = base_own[rec["hex"], rec["k"]], base_nb[rec["hex"], rec["k"]]
        keys["baseline"] = combine(*basic, (rec["sbin"], 6), (own, 6), (nb, 6), (rec["t"], T))
    return keys


def cone_records(m, smooth, core, rings, k, max_lag=6):
    """One row per hexagon-year outside class k, with entries into k at each ring and lag as exposure."""
    T = m.shape[0]
    is_k = m == k
    entry = np.zeros_like(is_k)
    entry[1:] = is_k[1:] & ~is_k[:-1]
    out = {f: [] for f in ("hex", "t", "cnt", "sbin", "y")}
    exposed = {(d, tau): [] for d in rings for tau in range(max_lag + 1)}
    for t in range(1, T - 1):
        at = np.flatnonzero(core & ~is_k[t])
        for d, tab in rings.items():
            for tau in range(max_lag + 1):
                exposed[d, tau].append(entry[t - tau][tab[at]].any(1) if tau <= t else np.zeros(at.size, bool))
        out["hex"].append(at)
        out["t"].append(np.full(at.size, t))
        out["cnt"].append(is_k[t][rings[1][at]].sum(1))
        out["sbin"].append(share_bin(smooth[t, at, k]))
        out["y"].append(is_k[t + 1, at])
    rec = {f: np.concatenate(v) for f, v in out.items()}
    return rec, {key: np.concatenate(v) for key, v in exposed.items()}


def bootstrap_weights(n_blocks, replicates, seed):
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_blocks, np.full(n_blocks, 1.0 / n_blocks), size=replicates)


def risk_ratio(exposed, control, y, key, block, weights=None, stop=None):
    """Mantel-Haenszel risk ratio of exposed against control rows within strata.

    Without weights the interval is Greenland-Robins, which takes rows as independent. With bootstrap
    weights (replicates x blocks) the interval comes from resampled spatial blocks.
    """
    nan = float("nan")
    sel = exposed | control
    e, yy = exposed[sel], y[sel].astype(bool)
    out = dict(ratio=nan, low=nan, high=nan, exposed=int(e.sum()), exposed_events=int((e & yy).sum()),
               controls=int((~e).sum()), control_events=int((~e & yy).sum()))
    if out["exposed"] == 0 or out["controls"] == 0:
        return out
    _, s = np.unique(key[sel], return_inverse=True)
    S = int(s.max()) + 1
    a, n1, b, n0 = (np.bincount(s, w, S) for w in (e & yy, e, ~e & yy, ~e))
    ok = (n1 > 0) & (n0 > 0)
    N = np.where(ok, n1 + n0, 1)
    num, den = (a * n0 / N)[ok].sum(), (b * n1 / N)[ok].sum()
    if num <= 0 or den <= 0:
        return out
    out["ratio"] = float(num / den)
    if weights is None:
        v = ((n1 * n0 * (a + b) - a * b * N) / N ** 2)[ok].sum() / (num * den)
        se = np.sqrt(max(v, 0))
        out["low"], out["high"] = float(out["ratio"] * np.exp(-1.96 * se)), float(out["ratio"] * np.exp(1.96 * se))
        return out
    # collapse the rows to stratum x block cells, then reweight the blocks
    keep = ok[s]                                       # strata without both groups never contribute
    blk = block[sel][keep].astype(np.int64)
    n_blocks = weights.shape[1]
    cell, c = np.unique((np.cumsum(ok) - 1)[s[keep]] * n_blocks + blk, return_inverse=True)
    cs, cb, G = cell // n_blocks, cell % n_blocks, int(ok.sum())
    e, yy = e[keep], yy[keep]
    A, N1, Bc, N0 = (np.bincount(c, w, cell.size) for w in (e & yy, e, ~e & yy, ~e))
    ratios = []
    for w in weights:
        if stop is not None and stop():
            return out
        wc = w[cb]
        a, n1, b, n0 = (np.bincount(cs, wc * v, G) for v in (A, N1, Bc, N0))
        good = (n1 > 0) & (n0 > 0)
        N = np.where(good, n1 + n0, 1)
        d = np.where(good, b * n1 / N, 0).sum()
        ratios.append(np.where(good, a * n0 / N, 0).sum() / d if d > 0 else nan)
    ratios = np.array(ratios)
    if np.isfinite(ratios).sum() >= 0.5 * ratios.size:
        out["low"], out["high"] = (float(v) for v in np.nanpercentile(ratios, [2.5, 97.5]))
    return out
