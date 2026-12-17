"""Preview sequel designs or export the two appendix charts with --blog."""
from pathlib import Path
import csv, json, os, hashlib

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.patches import Rectangle
import numpy as np

root = Path(__file__).resolve().parent
src = root / "data/modeling/original_sequel"
out = root / "images/blog/previews/original_sequel"
out.mkdir(exist_ok=True, parents=True)
fit = json.loads((src / "results.json").read_text())


def read(p):
    with (src / p).open() as f:
        return list(csv.DictReader(f))


pairs = read('effects.csv')
assert len(pairs) == 25
keys = ["lambda", "k"]


def effect(key, mode="adjusted"):
    e = fit["outcomes"][key][mode]["effect"]
    return np.array([e[v] for v in ["lower_90", "median", "upper_90"]])


def adjusted(r, key):
    return float(r['adjusted_' + key])

pairs.sort(key=lambda r: -adjusted(r, "k"))
adj = np.array([[adjusted(r, k) for r in pairs] for k in keys])
raw = np.array([[float(r["delta_" + k]) for r in pairs] for k in keys])
summary = {}
for j,key in enumerate(keys):
    summary[key] = dict(effect=fit['outcomes'][key]['adjusted']['effect'],
        adjusted_pairs=[dict(original=r['original'],sequel=r['sequel'],adjusted_difference=value)
                        for r,value in zip(pairs,adj[j])])
(src/'visualization.json').write_text(json.dumps({'summary_row':summary},indent=2)+'\n')
L, K = adj
assert (sum(L < 0), sum(K > 0), sum((L < 0) & (K > 0))) == (19, 24, 19)
assert pairs[-1]["sequel"] == "The Dark Knight (2008)"
titles = [r["original"][:-7].replace("The Hobbit: An Unexpected Journey", "The Hobbit") for r in pairs]
years = [r["original"][-5:-1] + " → " + r["sequel"][-5:-1] for r in pairs]
ink, muted, grid, blue, teal, rust = "#102e48", "#506981", "#dfe8ef", "#225fc5", "#007f72", "#ce491c"
gray = "#96aebf"


def text(x, y, s, size=14, c=ink, bold=False, ha="left", halo=False):
    a.text(
        x,
        y,
        s,
        fontsize=size * 0.72,
        color=c,
        va="center",
        ha=ha,
        zorder=9,
        weight="bold" if bold else "normal",
        path_effects=[pe.withStroke(linewidth=3.1, foreground="white")] if halo else [],
    )


def line(x, y, r, b, c=grid, w=1, z=1, cap="butt"):
    a.plot([x, r], [y, b], lw=w * 0.72, color=c, solid_capstyle=cap, zorder=z)


def dot(x, y, r=4, c=blue, edge="white", marker="o", z=5):
    a.scatter(x, y, s=(r * 1.44) ** 2, facecolor=c, edgecolor=edge, lw=0.85, zorder=z, marker=marker)


def rect(x, y, w, h, c):
    a.add_patch(Rectangle((x, y), w, h, fc=c, ec="none", zorder=0))


def canvas(h, title, sub, note=None):
    global fig, a
    fig = plt.figure(figsize=(8, h / 100), dpi=100, facecolor="white")
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, 800), ylim=(h, 0))
    a.axis("off")
    text(26, 31, title, 22.3, ink, True)
    text(27, 62, sub, 14, muted)
    text(
        27,
        h - 64,
        note
        or "Adjusted for release year, peak interest, IMDb rating and inflation-adjusted production budget.",
        12.5,
        muted,
    )
    line(27, h - 42, 773, h - 42, "#cbdbe7")
    text(
        27, h - 21, "Google Trends  ·  IMDb  ·  The Numbers  ·  BLS CPI  ·  25 pairs, 2004–2024", 11.5, muted
    )
    text(773, h - 21, "stanichor.net · Dec 2026", 11.5, muted, True, "right")


def save(name, dest=out):
    fig.canvas.draw()
    for t in a.texts:
        b = t.get_window_extent()
        assert b.xmin > 0 and b.ymin > 0 and b.xmax < 800 and b.ymax < fig.bbox.ymax, t.get_text()
    fig.savefig(dest / (name + ".png"), dpi=300)
    plt.close(fig)


def f(v, d=2):
    return f"{v:+.{d}f}".replace("-", "−") if abs(v) > 1e-7 else "0"


def estimate(key, mode="adjusted"):
    l, m, h = effect(key, mode)
    return f"{f(m)}   [{f(l)}, {f(h,3 if abs(h)<.005 else 2)}]"


def shade(v):
    return teal if v > 0 else rust


def tint(v):
    return "#9acbc4" if v > 0 else "#efb49f"


def diamond(X, y, j, mode="adjusted"):
    l, m, h = effect(keys[j], mode)
    color = shade(m) if mode == "adjusted" else muted
    line(X(l), y, X(h), y, color, 3.1, 3, "round")
    dot(X(m), y, 5.9, color, "white", "D")


def paired(before=False):
    h = 1073 if before else 1008
    canvas(
        h,
        "How much does adjustment change the sequel gap?"
        if before
        else "How sequels compare with their originals",
        "First sequel minus original. A positive difference means faster decay in the sequel."
        if before
        else "Hype lasts longer in 19 of 25 sequels. Sustained attention fades faster in 24 of 25.",
    )
    if before:
        line(154, 95, 177, 95, gray, 1.4)
        dot(30, 95, 4, "white", muted)
        dot(177, 95, 4.5, teal)
        dot(154, 95, 4.5, rust)
        text(43, 95, "Unadjusted", 13.3, muted)
        text(192, 95, "Adjusted", 13.3, muted)
        text(454, 95, "← Slower decay", 13.2, rust, True)
        text(773, 95, "Faster decay →", 13.2, teal, True, "right")
    else:
        text(27, 95, "First sequel minus original", 13.4, muted)
        for x, c, t in [(365, rust, "Slower in sequel"), (593, teal, "Faster in sequel")]:
            dot(x, 95, 4.8, c)
            text(x + 12, 95, t, 13, c, True)
    text(27, 135, "Original movie", 14.5, ink, True)
    text(256, 135, "Release years", 13.2, muted, True, "center")
    for i, name in enumerate(titles):
        y = 191 + 26 * i
        line(27, y + 13, 773, y + 13, "#e8eff4", 0.8)
        text(27, y, name, 12.55, ink, name in ("Batman Begins", "The Hunger Games"))
        text(256, y, years[i], 11.9, muted, False, "center")
    y0 = 859
    rect(26, y0 - 21, 748, 61, "#eef5fb")
    text(38, y0, "Adjusted estimate", 14, ink, True)
    text(38, y0 + 21, "90% credible interval", 12.3, muted)
    if before:
        text(38, y0 + 65, "Unadjusted estimate", 13.5, muted, True)
        text(38, y0 + 86, "90% credible interval", 12.3, muted)
    for j, (l, r, lo, hi, ticks, label) in enumerate(
        [
            (330, 526, -0.7, 0.62, [-0.6, -0.3, 0, 0.3, 0.6], "Hype (Δλ per week)"),
            (566, 764, -0.12, 0.75, [0, 0.2, 0.4, 0.6], "Sustained attention (Δk)"),
        ]
    ):
        X = lambda v: l + (v - lo) * (r - l) / (hi - lo)
        text((l + r) / 2, 135, label, 14.2, ink, True, "center")
        for t in ticks:
            line(X(t), 176, X(t), 831, "#93afc3" if not t else grid, 1.35 if not t else 1)
            text(X(t), 162, f(t, 1), 11.9, muted, False, "center")
        for i, v in enumerate(adj[j]):
            y = 191 + 26 * i
            if before:
                u = raw[j, i]
                line(X(u), y, X(v), y, "#9cb2c3", 1.8, 3)
                dot(X(u), y, 3.6, "white", "#859daf")
            else:
                line(X(0), y, X(v), y, tint(v), 3.2, 3)
            dot(X(v), y, 4.45, shade(v))
        for m in range(1 + int(before)):
            mode = "unadjusted" if m else "adjusted"
            y = y0 + 65 * m
            line(X(0), y - 13, X(0), y + 10, "#93afc3", 1.3)
            diamond(X, y, j, mode)
            text((l + r) / 2, y + 21, estimate(keys[j], mode), 13, muted if m else ink, not m, "center")
    text(
        27, h - 89, "Dots show individual pairs. Diamonds show the paired regression estimates.", 12.5, muted
    )
    save("c-before-after" if before else "a-pairs")


def joint(mode="adjusted", publish=False):
    after = mode == "adjusted"
    xs, ys = adj if after else raw
    group = [int(x > 0) + 2 * int(y < 0) for x, y in zip(xs, ys)]
    counts = [group.count(i) for i in range(4)]
    colors = [blue, teal, "#7251a0", rust]
    heading = f"{counts[0]} of 25 sequels have longer hype and less staying power"
    note = (
        "Adjusted for release year, peak interest, IMDb rating and inflation-adjusted production budget."
        if after
        else "Each difference is the first sequel’s fitted decay rate or exponent minus the original’s."
    )
    canvas(
        783, heading, "Each dot compares a first sequel with its original. Labels name the originals.", note
    )
    X = lambda v: 441 + 530 * v
    Y = lambda v: 475 - 435 * v
    text(27, 100, "Faster loss of sustained attention (Δk) ↑", 15, ink, True)
    rect(81, 127, 360, 348, "#edf4fd")
    for t in [-0.6, -0.4, -0.2, 0, 0.2, 0.4, 0.6]:
        line(X(t), 127, X(t), 567, grid if t else "#7794af", 1 if t else 1.35)
        text(X(t), 582, f(t, 1), 13, muted, False, "center")
    for t in [-0.2, 0, 0.2, 0.4, 0.6, 0.8]:
        line(76, Y(t), 759, Y(t), grid if t else "#7794af", 1 if t else 1.35)
        text(66, Y(t), f(t, 1), 13, muted, False, "right")
    labels = [f"{n or 'No'} pair{'s' if n != 1 else ''}" for n in counts]
    text(95, 151, labels[0], 18, blue, True)
    text(95, 175, "Longer hype, faster long-term decay", 13.3, blue, True)
    text(457, 151, labels[1], 16, teal, True)
    text(457, 174, "Both fade faster", 13, teal, True)
    text(
        96,
        547,
        labels[2] + ("   ·   Both fade slower" if counts[2] else ""),
        13,
        colors[2] if counts[2] else muted,
        True,
    )
    text(
        457,
        547,
        labels[3] + ("   ·   Shorter hype, slower decay" if counts[3] else ""),
        12.5,
        rust if counts[3] else muted,
        True,
    )
    for l, k, g in zip(xs, ys, group):
        dot(X(l), Y(k), 5.5, colors[g])
    # Label positions in the 800-unit design, keyed by original title.
    layout = (
        {
            "The Hunger Games": (705, 203, "right"),
            "Frozen": (495, 251, "left"),
            "The Hobbit": (251, 246, "right"),
            "National Treasure": (593, 277, "left"),
            "Wonder Woman": (514, 337, "left"),
            "Cars": (505, 399, "left"),
            "Despicable Me": (158, 318, "left"),
            "Casino Royale": (177, 454, "left"),
            "Batman Begins": (557, 505, "left"),
            "Twilight": (374, 269, "right"),
        }
        if after
        else {
            "The Hunger Games": (625, 215, "right"),
            "Frozen": (493, 242, "right"),
            "The Hobbit": (289, 247, "right"),
            "National Treasure": (606, 295, "left"),
            "Wonder Woman": (653, 267, "right"),
            "Cars": (644, 369, "left"),
            "Despicable Me": (221, 296, "right"),
            "Casino Royale": (251, 422, "right"),
            "Batman Begins": (611, 454, "left"),
            "Sing": (117, 502, "left"),
            "Black Panther": (337, 501, "right"),
        }
    )
    for title, (x, y, align) in layout.items():
        i = titles.index(title)
        line(X(xs[i]), Y(ys[i]), x + (5 if align == "right" else -5), y, muted, 0.92, 2)
        text(x, y, title, 12.7, ink, True, align, True)
    text(81, 612, "← Longer hype", 14, blue, True)
    text(420, 612, "Difference in hype decay (Δλ per week)", 14, ink, True, "center")
    text(759, 612, "Shorter hype →", 14, teal, True, "right")
    summary(634, mode)
    if publish:
        save("original_sequel_pairs" + ("" if after else "_unadjusted"), root / "images/blog")
    else:
        save("b-joint")
    return dict(note=note, layout=layout, estimates=[effect(k, mode).tolist() for k in keys])


def export_blog():
    data = {mode: joint(mode, True) for mode in ("adjusted", "unadjusted")}
    data["pairs"] = [
        dict(
            original=r["original"],
            sequel=r["sequel"],
            title=titles[i],
            adjusted=adj[:, i].tolist(),
            unadjusted=raw[:, i].tolist(),
        )
        for i, r in enumerate(pairs)
    ]
    (root / "data/modeling/blog_figures/movie_sequels.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    )


def summary(y, mode="adjusted"):
    rect(27, y, 746, 56, "#eef5fb")
    text(40, y + 18, mode.capitalize() + " estimate", 14, ink, True)
    text(40, y + 38, "90% credible interval", 12, muted)
    for j, (x, s) in enumerate([(280, "Hype (Δλ per week)"), (544, "Sustained attention (Δk)")]):
        text(x, y + 17, s, 12.7, muted, True)
        text(x, y + 38, estimate(keys[j], mode), 14.3, ink, True)


def swarm(xs, gap):
    ys = []
    for i, x in enumerate(xs):
        near = [(x - xs[j], y) for j, y in enumerate(ys) if abs(x - xs[j]) < gap]
        opts = [0.0]
        for dx, y in near:
            dy = np.sqrt(gap**2 - dx**2)
            opts.extend([y + dy, y - dy])
        ys.append(
            min((v for v in opts if all(dx**2 + (v - u) ** 2 >= gap**2 - 1e-6 for dx, u in near)), key=abs)
        )
    return np.array(ys)


def times():
    path = "data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined/variables_by_year.csv"
    viz = json.loads((root / "data/modeling/blog_figures/visualization.json").read_text())
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == viz["sources"][path]
    with (root / path).open() as stream:
        movies = list(csv.DictReader(stream))
    assert len(movies) == 206
    canvas(
        797,
        "How much longer does sequel hype last?",
        "The curves apply the adjusted sequel estimates to an original with median decay rates.",
    )
    for x, c, s in [(258, blue, "Original"), (410, rust, "First sequel")]:
        line(x, 99, x + 31, 99, c, 3.3)
        text(x + 40, 99, s, 14, c, True)
    for i, (l, r, col, head, end) in enumerate(
        [
            (78, 379, "lambda_per_week_posterior_median", "Hype remaining ↑", 12),
            (470, 770, "k_posterior_median", "Sustained attention remaining ↑", 14),
        ]
    ):
        mid = (l + r) / 2
        orig = np.median([float(m[col]) for m in movies])
        rates = [orig, orig + effect(keys[i])[1]]
        X = lambda t: l + t / end * (r - l)
        Y = lambda v: 361 - 194 * v
        text(l - 50, 139, head, 16, ink, True)
        for t in [0, 0.25, 0.5, 0.75, 1]:
            line(l - 4, Y(t), r, Y(t))
            text(l - 9, Y(t), f"{t:.0%}", 12, muted, False, "right")
        for t in range(0, end + 1, 2):
            line(X(t), 167, X(t), 365)
            text(X(t), 379, str(t), 12, muted, False, "center")
        text(mid, 404, "Weeks since peak →", 13.7, ink, True, "center")
        text(l - 47, 436, "Time to 25%" if i else "Half-life", 13.7, ink, True)
        for j, (rate, color) in enumerate(zip(rates, [blue, rust])):
            t = np.linspace(0, end, 400)
            share = (1 + t) ** -rate if i else np.exp(-rate * t)
            cross = 4 ** (1 / rate) - 1 if i else np.log(2) / rate
            a.plot(X(t), Y(share), lw=2.28, c=color, zorder=4)
            h = 0.25 if i else 0.5
            line(X(cross), Y(h), X(cross), 361, color, 1.1, 2)
            dot(X(cross), Y(h), 4.6, color)
            text(r - 120 + 115 * j, 436, f"{cross:.2f} weeks", 13.5, color, True, "right")
        text(
            l - 48,
            492,
            ["Longer hype in 19 of 25 sequels", "Faster long-term decay in 24 of 25"][i],
            15,
            ink,
            True,
        )
        lo, hi, ticks = (
            (-0.6, 0.6, [-0.6, -0.3, 0, 0.3, 0.6]) if i == 0 else (-0.13, 0.78, [0, 0.2, 0.4, 0.6])
        )
        pos = lambda v: l - 28 + (v - lo) / (hi - lo) * (r - l + 19)
        for val in ticks:
            line(pos(val), 511, pos(val), 587, grid if val else "#7c97a9", 1 if val else 1.5)
            text(pos(val), 602, f(val, 1), 12.4, muted, False, "center")
        xx = pos(adj[i])
        yy = swarm(xx, 10.7)
        for j in range(25):
            dot(xx[j], 549 + yy[j], 5.25, "#406f9e")
    line(27, 463, 773, 463)
    text(
        400,
        628,
        "Each dot is one adjusted pair difference. Positive values mean faster decay in the sequel.",
        12.7,
        muted,
        False,
        "center",
    )
    summary(646)
    save("d-duration")


def companion(publish=False):
    """Translate the paragraph's median-original example into a compact follow-up."""
    path = "data/modeling/hierarchical_all_movies/exp_power_ar1_fixed_c1/refined/variables_by_year.csv"
    viz = json.loads((root / "data/modeling/blog_figures/visualization.json").read_text())
    assert hashlib.sha256((root / path).read_bytes()).hexdigest() == viz["sources"][path]
    with (root / path).open() as stream:
        movies = list(csv.DictReader(stream))
    assert len(movies) == 206
    rate = np.median([float(m["lambda_per_week_posterior_median"]) for m in movies])
    power = np.median([float(m["k_posterior_median"]) for m in movies])
    delta = effect("k")[1]
    ratios = [(1 + w) ** -delta for w in (13, 52)]
    canvas(
        453,
        "Sequels have longer hype and less staying power",
        "An example using the adjusted sequel estimates and an original with median decay rates.",
        f"With equal starts, the sequel has {ratios[0]:.0%} as much sustained attention after 13 weeks and {ratios[1]:.0%} after 52 weeks.",
    )
    for x, c, s in [(266, blue, "Original"), (406, rust, "First sequel")]:
        line(x, 95, x + 27, 95, c, 3.3)
        text(x + 35, 95, s, 14, c, True)
    for i, (left, right, end, step, head) in enumerate(
        [
            (77, 372, 10, 2, "Hype remaining"),
            (474, 764, 52, 13, "Sustained attention remaining"),
        ]
    ):
        text(left - 50, 129, head, 15.1, ink, True)
        X = lambda t: left + t / end * (right - left)
        Y = lambda v: 311 - 158 * v
        for t in range(0, end + 1, step):
            line(X(t), 153, X(t), 315)
            text(X(t), 329, str(t), 12.5, muted, False, "center")
        for v in [0, 0.25, 0.5, 0.75, 1]:
            line(left - 4, Y(v), right, Y(v))
            text(left - 10, Y(v), f"{v:.0%}", 12.2, muted, False, "right")
        text((left + right) / 2, 350, "Weeks since peak →", 13, ink, True, "center")
        t = np.linspace(0, end, 501)
        if not i:
            for j, (r, color) in enumerate([(rate, blue), (rate + effect("lambda")[1], rust)]):
                a.plot(X(t), Y(np.exp(-r * t)), lw=2.25, c=color, zorder=4)
                half = np.log(2) / r
                line(X(half), Y(0.5), X(half), 311, color, 1.2)
                dot(X(half), Y(0.5), 4.7, color)
                text(
                    X(half) + (-5 if not j else 10),
                    Y(0.5) + (16 if not j else -12),
                    f"{half:.1f} wk",
                    13,
                    color,
                    True,
                    "right" if not j else "left",
                    True,
                )
        else:
            a.add_patch(Rectangle((524, 168), 235, 72, fc="white", ec="none", zorder=2))
            for j, (exponent, color, name) in enumerate(
                [(power, blue, "Original"), (power + delta, rust, "First sequel")]
            ):
                share = (1 + t) ** -exponent
                assert share[0] == 1 and np.all(np.diff(share) < 0)
                a.plot(X(t), Y(share), lw=2.25, c=color, zorder=4)
                text(532, 207 + 22 * j, name, 12.5, color, True)
                for week, pos in [(13, 654), (52, 727)]:
                    value = (1 + week) ** -exponent
                    if not j:
                        text(pos, 184, f"Week {week}", 12, muted, True, "center")
                    text(pos, 207 + 22 * j, f"{value:.1%}", 13, color, True, "center")
                    dot(X(week), Y(value), 3.5, color)
            line(530, 195, 754, 195, grid, z=3)
    if publish:
        save("original_sequel_curves", root / "images/blog")
    else:
        save("d-companion")


if __name__ == "__main__":
    import sys

    if "--blog" in sys.argv:
        export_blog()
        companion(publish=True)
    else:
        paired()
        joint()
        paired(True)
        times()
        companion()
