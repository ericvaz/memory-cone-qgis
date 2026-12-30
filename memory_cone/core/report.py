"""Plain HTML reports with inline SVG charts."""
from html import escape
from math import isfinite, log

CSS = """
:root{--bg:#fff;--ink:#191919;--soft:#666;--line:#ddd;--s1:#257de0;--s2:#f47230;--s3:#00b894;--mute:#8f8d86}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#3a3a3a;--s1:#338ced;--s2:#e76624;--s3:#00a888;--mute:#a3a19a}}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif;max-width:820px;margin:2em auto;padding:0 1em}
h1{font-size:1.5em}h2{font-size:1.15em;margin-top:2em}p.note{color:var(--soft)}
table{border-collapse:collapse;margin:1em 0;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:.3em .8em;border-bottom:1px solid var(--line)}td{white-space:nowrap}th:first-child,td:first-child{text-align:left}
svg{width:100%;height:auto}svg text{fill:var(--soft);font-size:12px}
"""


def page(title, body):
    return ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>{0}</title><style>{1}</style></head>"
            "<body><h1>{0}</h1>{2}</body></html>").format(escape(title), CSS, body)


def table(header, rows):
    cells = "".join("<th>{}</th>".format(escape(str(h))) for h in header)
    body = "".join("<tr>{}</tr>".format("".join("<td>{}</td>".format(escape(str(c))) for c in r)) for r in rows)
    return "<table><thead><tr>{}</tr></thead><tbody>{}</tbody></table>".format(cells, body)


def ratio(r):
    if not isfinite(r["ratio"]):
        return "n/a"
    if not isfinite(r["low"]):
        return "{:.2f}".format(r["ratio"])
    return "{:.2f} ({:.2f} to {:.2f})".format(r["ratio"], r["low"], r["high"])


def decay_chart(series, unit):
    """series: list of (label, {gap: result}). Ratios on a log axis with interval bars."""
    pts = [(g, r) for _, d in series for g, r in d.items() if isfinite(r["ratio"]) and r["ratio"] > 0]
    if not pts:
        return "<p class='note'>Too few returns to draw a chart.</p>"
    lows = [min(r["ratio"], r["low"]) if isfinite(r["low"]) and r["low"] > 0 else r["ratio"] for _, r in pts]
    highs = [max(r["ratio"], r["high"]) if isfinite(r["high"]) else r["ratio"] for _, r in pts]
    lo, hi = min(lows + [1.0]) / 1.1, max(highs + [2.0]) * 1.1
    gmax = max(g for g, _ in pts)
    W, H, L, R, T, B = 760, 340, 50, 20, 40, 45

    def px(g):
        return L + (g - 0.5) / gmax * (W - L - R)

    def py(v):
        return T + (log(hi) - log(max(v, lo))) / (log(hi) - log(lo)) * (H - T - B)

    s = ["<svg viewBox='0 0 {} {}' role='img' aria-label='Risk ratio of return by time since the class was held'>"
         .format(W, H)]
    for v in (0.25, 0.5, 1, 2, 5, 10, 20, 50, 100):
        if lo <= v <= hi:
            s.append("<line x1='{}' x2='{}' y1='{:.1f}' y2='{:.1f}' stroke='var(--{})'/>".format(
                L, W - R, py(v), py(v), "ink" if v == 1 else "line"))
            s.append("<text x='{}' y='{:.1f}' text-anchor='end'>{:g}</text>".format(L - 8, py(v) + 4, v))
    for g in range(1, gmax + 1):
        s.append("<text x='{:.1f}' y='{}' text-anchor='middle'>{}</text>".format(px(g), H - B + 18, g))
    s.append("<text x='{}' y='{}' text-anchor='middle'>{} since the class was last held</text>".format(
        (L + W - R) / 2, H - 6, unit))
    x = L
    for i, (label, d) in enumerate(series):
        col, off = "var(--{})".format(("mute", "s2", "s3", "s1")[i % 4]), (i - (len(series) - 1) / 2) * 9
        s.append("<circle cx='{}' cy='14' r='5' fill='{}'/><text x='{}' y='18'>{}</text>".format(
            x + 5, col, x + 15, escape(label)))
        x += 40 + 7 * len(label)
        for g, r in sorted(d.items()):
            if not isfinite(r["ratio"]) or r["ratio"] <= 0:
                continue
            if isfinite(r["low"]) and r["low"] > 0:
                s.append("<line x1='{0:.1f}' x2='{0:.1f}' y1='{1:.1f}' y2='{2:.1f}' stroke='{3}' stroke-width='2'/>"
                         .format(px(g) + off, py(r["low"]), py(r["high"]), col))
            s.append("<circle cx='{:.1f}' cy='{:.1f}' r='4.5' fill='{}' stroke='var(--bg)' stroke-width='1.5'>"
                     "<title>{}, {} {}: {}</title></circle>".format(px(g) + off, py(r["ratio"]), col, escape(label), g,
                                                                    unit.lower(), ratio(r)))
    return "".join(s) + "</svg>"


def cone_chart(grid, unit):
    """grid[ring][lag] of results, darker for higher ratios. Every cell carries its number."""
    rings, lags = sorted(grid), sorted(grid[min(grid)])
    top = max([grid[d][t]["ratio"] for d in rings for t in lags if isfinite(grid[d][t]["ratio"])] + [1.5])
    cw, ch, L, T = 92, 52, 60, 10
    W, H = L + cw * len(lags) + 10, T + ch * len(rings) + 48
    s = ["<svg viewBox='0 0 {} {}' role='img' aria-label='Risk ratio by ring and lag'>".format(W, H)]
    for i, d in enumerate(rings):
        s.append("<text x='{}' y='{}' text-anchor='end'>ring {}</text>".format(L - 8, T + ch * i + ch / 2 + 4, d))
        for j, t in enumerate(lags):
            r = grid[d][t]
            f = min(max((r["ratio"] - 1) / (top - 1), 0), 1) if isfinite(r["ratio"]) else 0
            rgb = tuple(round(a + (b - a) * f) for a, b in zip((234, 242, 252), (16, 73, 138)))
            s.append("<rect x='{}' y='{}' width='{}' height='{}' rx='4' fill='rgb{}'><title>ring {}, lag {}: {}</title>"
                     "</rect>".format(L + cw * j + 1, T + ch * i + 1, cw - 2, ch - 2, rgb, d, t, ratio(r)))
            s.append("<text x='{}' y='{}' text-anchor='middle' style='fill:{};font-size:14px'>{}</text>".format(
                L + cw * j + cw / 2, T + ch * i + ch / 2 + 5, "#fff" if f > 0.5 else "#191919",
                "{:.2f}".format(r["ratio"]) if isfinite(r["ratio"]) else "n/a"))
    for j, t in enumerate(lags):
        s.append("<text x='{}' y='{}' text-anchor='middle'>{}</text>".format(
            L + cw * j + cw / 2, T + ch * len(rings) + 18, t))
    s.append("<text x='{}' y='{}' text-anchor='middle'>{} since a hexagon in that ring was converted</text>".format(
        L + cw * len(lags) / 2, H - 6, unit))
    return "".join(s) + "</svg>"


def bar_chart(items):
    """items: list of (label, value)."""
    top = max(v for _, v in items) or 1
    s = ["<svg viewBox='0 0 760 {}' role='img' aria-label='Figure of merit'>".format(44 * len(items) + 10)]
    for i, (label, v) in enumerate(items):
        w = 440 * v / top
        s.append("<text x='210' y='{0}' text-anchor='end'>{1}</text><rect x='220' y='{2}' width='{3:.1f}' height='22' "
                 "rx='4' fill='var(--s1)'><title>{1}: {4:.3f}</title></rect><text x='{5:.1f}' y='{0}'>{4:.3f}</text>"
                 .format(44 * i + 26, escape(label), 44 * i + 10, max(w, 1), v, 228 + w))
    return "".join(s) + "</svg>"
