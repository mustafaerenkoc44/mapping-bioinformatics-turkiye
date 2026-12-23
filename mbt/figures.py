"""Publication figures from a results directory (and, for the network figure, the snapshot).

    python -m mbt.figures --results results/<label> [--snapshot ... --derived ... --openalex ...]

Static PDF + PNG (300 dpi). Colours follow a validated categorical order (blue, orange,
aqua, yellow, ...), assigned in fixed order and never cycled; magnitude uses one blue ramp.
One y-scale per panel. No individual is named or identifiable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .numbers import whole_pct  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
CULTURE_COLOURS = {"Computational": SERIES[0], "Hybrid": SERIES[1], "Life sciences & medicine": SERIES[2],
                   "Other": MUTED}
COUNTRY = {"US": "United States", "GB": "United Kingdom", "DE": "Germany", "CH": "Switzerland", "NL": "Netherlands",
           "CA": "Canada", "IE": "Ireland", "IR": "Iran", "FR": "France", "IL": "Israel", "IT": "Italy",
           "ES": "Spain", "SE": "Sweden", "NZ": "New Zealand", "GR": "Greece", "AZ": "Azerbaijan", "CN": "China",
           "JP": "Japan", "AU": "Australia", "BE": "Belgium", "AT": "Austria", "DK": "Denmark", "SA": "Saudi Arabia",
           "IN": "India", "KR": "South Korea", "PK": "Pakistan", "BR": "Brazil", "RU": "Russia", "FI": "Finland",
           "NO": "Norway", "PL": "Poland", "PT": "Portugal", "QA": "Qatar", "EG": "Egypt"}


def tr_title(name: str) -> str:
    """Title case with Turkish dotted/dotless i rules ("ÜNİVERSİTESİ" -> "Üniversitesi")."""
    def word(w: str) -> str:
        low = w.replace("I", "ı").replace("İ", "i").lower()
        head = {"i": "İ", "ı": "I"}.get(low[:1], low[:1].upper())
        return head + low[1:]
    return " ".join(word(w) for w in (name or "").split())


def style() -> None:
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "text.color": INK,
        "lines.linewidth": 2.0, "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save(fig, out: Path, name: str) -> List[str]:
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out / f"{name}.{ext}"
        fig.savefig(path, dpi=300)
        paths.append(path.name)
    plt.close(fig)
    return paths


def fig1_growth_departments(res: Path, out: Path) -> List[str]:
    growth = pd.read_csv(res / "census" / "entry_years.csv")
    dep = pd.read_csv(res / "census" / "department.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.1, 1]})
    a.plot(growth["year"], growth["cumulative"], color=SERIES[0])
    a.set_title("A  Members by Year of First Bioinformatics Work")
    a.set_ylabel("Cumulative Members")
    a.set_xlim(growth["year"].min(), growth["year"].max())
    a.set_ylim(0, None)
    last = growth.iloc[-1]
    a.annotate(f"{int(last['cumulative'])}", (last["year"], last["cumulative"]), xytext=(-4, 4),
               textcoords="offset points", ha="right", color=INK2)
    members = dep["n"].sum()
    dep = dep.iloc[::-1]
    colours = [CULTURE_COLOURS.get(c, MUTED) for c in dep["culture"]]
    b.barh(dep["value"], dep["n"], color=colours, height=0.62)
    for y, (n, pct) in enumerate(zip(dep["n"], dep["pct"])):
        b.text(n + 1, y, f"{whole_pct(pct, members)}%", va="center", color=INK2, fontsize=7.5)
    b.set_title("B  Department of Appointment")
    b.set_xlabel("Members")
    b.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CULTURE_COLOURS[c]) for c in
               ("Computational", "Hybrid", "Life sciences & medicine", "Other")]
    fig.legend(handles, ["Computational", "Hybrid (bioengineering)", "Life sciences & medicine", "Other"],
               loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return save(fig, out, "fig1_growth_departments")


def fig2_network(data, out: Path) -> List[str]:
    import networkx as nx

    from . import network

    core = network.build_graph(data, network.work_members(data, data.oa_works()), "core")
    lcc = core.subgraph(max(nx.connected_components(core), key=len)).copy()
    bc = nx.betweenness_centrality(core)
    connected = [v for v in core if core.degree(v) > 0]
    k = max(1, int(round(0.05 * len(connected))))
    brokers = set(sorted((v for v in connected if bc[v] > 0), key=lambda v: -bc[v])[:k])
    pos = nx.spring_layout(lcc, seed=20261101, k=0.35, iterations=300)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    nx.draw_networkx_edges(lcc, pos, ax=ax, edge_color="#c9c8c2", width=0.6)
    for culture, colour in CULTURE_COLOURS.items():
        nodes = [v for v in lcc if lcc.nodes[v]["culture"] == culture]
        sizes = [12 + 9 * lcc.degree(v) for v in nodes]
        nx.draw_networkx_nodes(lcc, pos, nodelist=nodes, node_color=colour, node_size=sizes, ax=ax,
                               edgecolors="white", linewidths=0.8, label=culture)
    nx.draw_networkx_nodes(lcc, pos, nodelist=[v for v in brokers if v in lcc], node_color="none",
                           edgecolors=INK, linewidths=1.4, ax=ax,
                           node_size=[60 + 9 * lcc.degree(v) for v in brokers if v in lcc], label="Broker (Top 5% Betweenness)")
    ax.set_axis_off()
    ax.set_title(f"Largest Component of the Co-Publication Network ({lcc.number_of_nodes()} of "
                 f"{core.number_of_nodes()} Members; Node Size = Degree)")
    ax.legend(loc="lower left", fontsize=7, markerscale=0.6)
    return save(fig, out, "fig2_network_brokers")


def city_of_points(nodes: pd.DataFrame, unis: pd.DataFrame, max_km: float = 60.0) -> List[str]:
    """Nearest catalogue-university city for each institution (else 'Other')."""
    from .universities import haversine_km

    anchors = unis.dropna(subset=["lat", "lon"]).groupby("city")[["lat", "lon"]].median()
    out = []
    for r in nodes.itertuples():
        best, dist = "Other", max_km
        for city, a in anchors.iterrows():
            d = haversine_km((r.lat, r.lon), (a.lat, a.lon))
            if d < dist:
                best, dist = city, d
        out.append(best)
    return out


REFERENCE = Path(__file__).resolve().parent / "reference"
MAP_ASPECT = 1.29                # ~1/cos(39 deg): degrees of longitude are shorter at Turkiye's latitude
LAND, COAST = "#f1f0ec", "#c9c8c2"
TYPE_COLOURS = {"state": SERIES[0], "foundation": SERIES[1]}
SHORT_UNI = {"ORTA DO\u011eU TEKN\u0130K \u00dcN\u0130VERS\u0130TES\u0130": "METU",
             "ACIBADEM MEHMET AL\u0130 AYDINLAR \u00dcN\u0130VERS\u0130TES\u0130": "Ac\u0131badem",
             "ANKARA \u00dcN\u0130VERS\u0130TES\u0130": "Ankara University",
             "ADANA ALPARSLAN T\u00dcRKE\u015e B\u0130L\u0130M VE TEKNOLOJ\u0130 \u00dcN\u0130VERS\u0130TES\u0130":
                 "Adana Alparslan T\u00fcrke\u015f S&T"}


def turkiye_outline(ax) -> None:
    """Turkiye as a light background (Natural Earth 1:50m admin-0 boundary, public domain)."""
    from matplotlib.patches import Polygon

    gj = json.loads((REFERENCE / "turkiye_ne_50m.geojson").read_text(encoding="utf-8"))
    for feat in gj["features"]:
        geom = feat["geometry"]
        for poly in geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]:
            ax.add_patch(Polygon(np.asarray(poly[0]), closed=True, facecolor=LAND, edgecolor=COAST,
                                 linewidth=0.6, zorder=0))


def map_axes(ax) -> None:
    ax.set_xlim(25.4, 45.0)
    ax.set_ylim(35.6, 43.3)
    ax.set_aspect(MAP_ASPECT)
    ax.set_axis_off()
    turkiye_outline(ax)


def pack_circles(anchors, radii, gap: float = 1.0):
    """Non-overlapping positions for circles near their anchors (greedy, largest first).

    Each circle takes the first free position on rings of growing radius around its anchor, so
    universities that share a city point (OpenAlex places most of a city's universities at the
    same coordinates) form a compact cluster around it. Units are display units.
    """
    order = sorted(range(len(anchors)), key=lambda i: (-radii[i], i))
    placed, pos = [], [None] * len(anchors)
    for i in order:
        (x0, y0), r = anchors[i], radii[i]
        step, ring, found = max(1.0, 0.5 * r), 0, None
        while found is None:
            rho = ring * step
            n = 1 if ring == 0 else max(6, int(2 * np.pi * rho / step))
            for k in range(n):
                th = 2 * np.pi * k / n + 0.5 * ring
                x, y = x0 + rho * np.cos(th), y0 + rho * np.sin(th)
                if all((x - px) ** 2 + (y - py) ** 2 >= (r + pr + gap) ** 2 for px, py, pr in placed):
                    found = (x, y)
                    break
            ring += 1
        placed.append((found[0], found[1], r))
        pos[i] = found
    return pos


def short_university(name: str) -> str:
    from .institutions import english_university

    return SHORT_UNI.get(name) or english_university(name).replace(" University", "")


def place_labels(ax, items, avoid, fontsize: float = 6.6, halo: bool = False, reserved=()) -> None:
    """Greedy label placement: each label takes the first of eight directions (at growing
    distances) whose text box overlaps no earlier label and no node circle.

    items: (text, x, y, radius_pt) in data coordinates; avoid: (x, y, r) circles in display units.
    A thin leader line joins labels that had to move away from their node.
    """
    from matplotlib import patheffects

    renderer = ax.figure.canvas.get_renderer()
    effects = [patheffects.withStroke(linewidth=2.4, foreground="white")] if halo else None
    placed = list(reserved)

    def hits_circle(bb, c):
        x = min(max(c[0], bb.x0), bb.x1)
        y = min(max(c[1], bb.y0), bb.y1)
        return (x - c[0]) ** 2 + (y - c[1]) ** 2 < c[2] ** 2

    def put(text, x, y, xytext, ha, va, leader, r):
        return ax.annotate(text, (x, y), xytext=xytext, textcoords="offset points", fontsize=fontsize, color=INK,
                           zorder=6, ha=ha, va=va, path_effects=effects,
                           arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.45, shrinkA=1.5, shrinkB=r)
                           if leader else None)

    dirs = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
    for text, x, y, r in items:
        own = ax.transData.transform((x, y))
        others = [c for c in avoid if (c[0] - own[0]) ** 2 + (c[1] - own[1]) ** 2 > 1.0]
        chosen = None
        for mult in (1.0, 2.4, 4.0, 6.0):
            for dx, dy in dirs:
                off = (r + 2.0) * mult
                norm = np.hypot(dx, dy)
                xytext = (dx / norm * off, dy / norm * off)
                ha = "left" if dx > 0 else "right" if dx < 0 else "center"
                va = "bottom" if dy > 0 else "top" if dy < 0 else "center"
                ann = put(text, x, y, xytext, ha, va, False, r)
                bb = ann.get_window_extent(renderer).expanded(1.04, 1.12)
                ann.remove()
                if not any(bb.overlaps(p) for p in placed) and not any(hits_circle(bb, c) for c in others):
                    chosen = put(text, x, y, xytext, ha, va, mult > 1.0, r)
                    placed.append(bb)
                    break
            if chosen is not None:
                break
        if chosen is None:
            ann = put(text, x, y, (r + 2, 0), "left", "center", False, r)
            placed.append(ann.get_window_extent(renderer))


# Istanbul's universities share one OpenAlex point and would cover the whole Marmara region,
# so they are drawn as a cluster above the city (over the Black Sea), joined to it by a line.
ISTANBUL = "\u0130stanbul"
ISTANBUL_CLUSTER = (29.0, 42.95)
TIE_LIGHT, TIE_DARK = "#bebdb7", "#56606b"


def node_size(members) -> np.ndarray:
    return 5 + 9 * np.asarray(members, dtype=float)


def curved_tie(ax, a, b, colour, width, alpha, zorder, rad: float = 0.16) -> None:
    """A tie as a gentle arc; west-to-east order so that every arc bends the same way."""
    from matplotlib.patches import FancyArrowPatch

    if a[0] > b[0]:
        a, b = b, a
    ax.add_patch(FancyArrowPatch(tuple(a), tuple(b), arrowstyle="-", connectionstyle=f"arc3,rad={rad}",
                                 color=colour, linewidth=width, alpha=alpha, zorder=zorder,
                                 shrinkA=0, shrinkB=0, capstyle="round"))


def fig3_university_map(res: Path, out: Path, min_label: int = 5) -> List[str]:
    """University collaboration network on the map of Turkiye.

    Nodes: universities (area ~ members, colour = state/foundation), packed around their city;
    Istanbul's universities form a cluster drawn above the city. Arcs: co-publication ties between
    universities; the disparity backbone (alpha = 0.05) is drawn darker and wider by shared works.
    Only universities with at least ``min_label`` members are named, so no individual is identifiable.
    """
    import networkx as nx
    from matplotlib.patches import Ellipse

    from .universities import disparity_backbone

    unis = pd.read_csv(res / "universities" / "universities.csv").dropna(subset=["lat", "lon"]).reset_index(drop=True)
    edges = pd.read_csv(res / "universities" / "university_edges.csv")
    g = nx.Graph()
    g.add_nodes_from(unis["university"])
    for r in edges.itertuples():
        g.add_edge(r.university_a, r.university_b, weight=r.weight)
    backbone = disparity_backbone(g)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.93)
    ax.set_xlim(25.4, 45.0)
    ax.set_ylim(35.6, 44.1)
    ax.set_aspect(MAP_ASPECT)
    ax.set_axis_off()
    turkiye_outline(ax)
    fig.canvas.draw()
    px = fig.dpi / 72.0
    sizes = node_size(unis["members"])
    radii_pt = np.sqrt(sizes / np.pi)
    istanbul = (unis["city"] == ISTANBUL).to_numpy()
    anchor_ll = unis[["lon", "lat"]].to_numpy().copy()
    anchor_ll[istanbul] = ISTANBUL_CLUSTER
    anchors = [tuple(p) for p in ax.transData.transform(anchor_ll)]
    disp = np.asarray(pack_circles(anchors, list(radii_pt * px), gap=1.1 * px))
    xy = ax.transData.inverted().transform(disp)
    where = {u: xy[i] for i, u in enumerate(unis["university"])}
    if istanbul.any():
        real = unis.loc[istanbul, ["lon", "lat"]].median().to_numpy()
        cdisp = ax.transData.transform(ISTANBUL_CLUSTER)
        reach = max(np.hypot(*(d - cdisp)) + rr * px for d, rr in zip(disp[istanbul], radii_pt[istanbul])) + 4 * px
        unit = ax.transData.transform((1, 1)) - ax.transData.transform((0, 0))
        w, h = 2 * reach / unit[0], 2 * reach / unit[1]
        ax.add_patch(Ellipse(ISTANBUL_CLUSTER, w, h, facecolor="white", edgecolor="#bdbcb6", linewidth=0.6,
                             alpha=0.9, zorder=1.5))
        ax.plot([real[0], ISTANBUL_CLUSTER[0]], [real[1], ISTANBUL_CLUSTER[1] - h / 2], color="#9c9b95",
                linewidth=0.6, zorder=1.6)
        ax.plot(*real, marker="o", markersize=3.2, markerfacecolor="white", markeredgecolor=INK2,
                markeredgewidth=0.8, zorder=4)
        caption = ax.text(ISTANBUL_CLUSTER[0] - w / 2 - 0.15, ISTANBUL_CLUSTER[1] + h * 0.2,
                          f"Istanbul\n{int(istanbul.sum())} universities", ha="right", va="center", fontsize=7,
                          color=INK2, style="italic", linespacing=1.25)
        reserved = [caption.get_window_extent(fig.canvas.get_renderer()).expanded(1.06, 1.2)]
    else:
        reserved = []
    weights = [d["weight"] for _, _, d in backbone.edges(data=True)] or [1]
    lo, hi = np.log1p(min(weights)), np.log1p(max(weights))
    for a, b, d in g.edges(data=True):
        if not backbone.has_edge(a, b):
            curved_tie(ax, where[a], where[b], TIE_LIGHT, 0.3, 0.4, 1)
    for a, b, d in sorted(backbone.edges(data=True), key=lambda e: e[2]["weight"]):
        s = (np.log1p(d["weight"]) - lo) / (hi - lo) if hi > lo else 1.0
        curved_tie(ax, where[a], where[b], TIE_DARK, 0.55 + 1.65 * s, 0.35 + 0.4 * s, 2)
    colours = [TYPE_COLOURS.get(t, MUTED) for t in unis["uni_type"]]
    order = np.argsort(-unis["members"].to_numpy(), kind="stable")[::-1]          # small nodes on top
    ax.scatter(xy[order, 0], xy[order, 1], s=sizes[order], color=[colours[i] for i in order],
               edgecolor="white", linewidth=0.7, zorder=3)
    # Like Istanbul, label Antalya as a city, without lowering the university threshold.
    antalya = (unis["city"] == "Antalya").to_numpy()
    if antalya.any():
        centre = disp[antalya, 0].mean()
        bottom = (disp[antalya, 1] - radii_pt[antalya] * px).min()
        caption = ax.annotate("Antalya", ax.transData.inverted().transform((centre, bottom)),
                              xytext=(-1.5, -2.5), textcoords="offset points", ha="left", va="top",
                              fontsize=7, color=INK2, style="italic", zorder=6)
        reserved.append(caption.get_window_extent(fig.canvas.get_renderer()).expanded(1.06, 1.2))
    labelled = unis.index[unis["members"] >= min_label]
    items = [(short_university(unis.at[i, "university"]), xy[i][0], xy[i][1], radii_pt[i])
             for i in sorted(labelled, key=lambda i: -unis.at[i, "members"])]
    place_labels(ax, items, [(d[0], d[1], rr * px + 1.0) for d, rr in zip(disp, radii_pt)], fontsize=6.8, halo=True,
                 reserved=reserved)
    handles = [plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor=TYPE_COLOURS["state"],
                          markeredgecolor="white", markersize=6.5, label="State university"),
               plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor=TYPE_COLOURS["foundation"],
                          markeredgecolor="white", markersize=6.5, label="Foundation university"),
               plt.Line2D([], [], color=TIE_DARK, linewidth=1.5, alpha=0.7, label="Backbone tie"),
               plt.Line2D([], [], color=TIE_LIGHT, linewidth=0.9, label="Other tie")]
    first = ax.legend(handles=handles, loc="upper right", fontsize=6.6, ncol=2, handletextpad=0.5,
                      columnspacing=1.4, labelspacing=0.75, borderaxespad=0.3, handlelength=1.8)
    ax.add_artist(first)
    sizes_key = [plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="#d9d8d3", markeredgecolor="white",
                            markersize=float(np.sqrt(node_size(n))), label=f"{n} member" + ("s" if n > 1 else ""))
                 for n in (1, 5, 10)]
    ax.legend(handles=sizes_key, loc="upper right", fontsize=6.6, ncol=3, handletextpad=0.3,
              columnspacing=1.4, borderaxespad=0.3, bbox_to_anchor=(1.0, 0.885))
    ax.set_title(f"University Co-Publication Network ({len(unis)} Universities, {g.number_of_edges()} Ties, "
                 f"{backbone.number_of_edges()} in the Backbone)")
    return save(fig, out, "fig3_university_map")


def figS2_institution_cities(res: Path, out: Path) -> List[str]:
    nodes = pd.read_csv(res / "universities" / "institution_map_nodes.csv").dropna(subset=["lat", "lon"])
    edges = pd.read_csv(res / "universities" / "institution_map_edges.csv")
    unis = pd.read_csv(res / "universities" / "universities.csv")
    nodes["city"] = city_of_points(nodes, unis)
    nodes = nodes[nodes["city"] != "Other"]
    city = nodes.groupby("city").agg(lat=("lat", "median"), lon=("lon", "median"), works=("works", "sum"),
                                     institutions=("institution", "size"))
    where = nodes.set_index("institution")["city"].to_dict()
    pairs = {}
    for r in edges.itertuples():
        a, b = where.get(r.a), where.get(r.b)
        if a and b and a != b:
            key = tuple(sorted((a, b)))
            pairs[key] = pairs.get(key, 0) + r.weight
    import networkx as nx

    from .universities import disparity_backbone

    g = nx.Graph()
    for (a, b), w in pairs.items():
        g.add_edge(a, b, weight=w)
    backbone = disparity_backbone(g, alpha=0.05)
    pairs = {tuple(sorted((a, b))): d["weight"] for a, b, d in backbone.edges(data=True)}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    map_axes(ax)
    wmax = max(pairs.values()) if pairs else 1
    for (a, b), w in sorted(pairs.items(), key=lambda kv: kv[1]):
        ax.plot([city.loc[a, "lon"], city.loc[b, "lon"]], [city.loc[a, "lat"], city.loc[b, "lat"]],
                color=SERIES[0], alpha=0.25 + 0.6 * w / wmax, linewidth=0.4 + 3.0 * w / wmax,
                solid_capstyle="round", zorder=1)
    sizes = 8 + 1.6 * city["works"]
    ax.scatter(city["lon"], city["lat"], s=sizes, color=SERIES[1], edgecolor="white", linewidth=0.8, zorder=2)
    fig.canvas.draw()
    px = fig.dpi / 72.0
    radius = np.sqrt(sizes / np.pi)
    disp = ax.transData.transform(city[["lon", "lat"]].to_numpy())
    top = city.assign(r=radius).nlargest(8, "works")
    place_labels(ax, [(name.replace("İstanbul", "Istanbul"), r.lon, r.lat, r.r) for name, r in top.iterrows()],
                 [(d[0], d[1], rr * px + 1.0) for d, rr in zip(disp, radius)], fontsize=7)
    # The text also singles out Antalya. Set it just above the coastline.
    if "Antalya" in city.index and "Antalya" not in top.index:
        point = city.loc["Antalya"]
        ax.annotate("Antalya", (point.lon, point.lat), xytext=(radius.at["Antalya"] + 2, 2),
                    textcoords="offset points", fontsize=7, color=INK, ha="left", va="center", zorder=6)
    ax.set_title(f"Institution Cities on Bioinformatics Works: {len(city)} Cities, "
                 f"{len(pairs)} Backbone Links (α = 0.05)")
    return save(fig, out, "figS2_institution_cities")


def fig4_training(res: Path, out: Path, data) -> List[str]:
    """(A) doctorate countries, (B) family sizes, (C) anonymous family trees (needs the snapshot)."""
    countries = pd.read_csv(res / "training" / "phd_countries.csv")
    origin = pd.read_csv(res / "census" / "phd_origin.csv")
    fams = pd.read_csv(res / "training" / "families.csv")
    fig = plt.figure(figsize=(7.2, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.95])
    a, b, c = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    tr = int(origin.loc[origin["value"] == "Türkiye", "n"].sum())
    top = countries.head(6)
    labels = ["Türkiye"] + [COUNTRY.get(c, c) for c in top["country"]] + ["Other abroad"]
    values = [tr] + top["n"].tolist() + [int(countries["n"].sum() - top["n"].sum())]
    colours = [SERIES[0]] + [SERIES[1]] * (len(values) - 1)
    a.barh(labels[::-1], values[::-1], color=colours[::-1], height=0.62)
    for y, v in enumerate(values[::-1]):
        a.text(v + 1, y, str(v), va="center", fontsize=7.5, color=INK2)
    a.set_title("A  Country of Doctorate")
    a.set_xlabel("Members")
    a.grid(axis="y", visible=False)
    sizes = fams["family_size"].value_counts().sort_index()
    b.bar(sizes.index.astype(str), sizes.values, color=SERIES[0], width=0.62)
    b.set_title("B  Academic Families (Advisor–Student Links)")
    b.set_xlabel("Family Size (People)")
    b.set_ylabel("Families")
    b.grid(axis="x", visible=False)
    family_trees(c, data)
    fig.tight_layout()
    return save(fig, out, "fig4_training_lineage")


def family_trees(ax, data, n: int = 4) -> None:
    """The n largest academic families as anonymous trees (generation = longest path from a root)."""
    import networkx as nx

    from . import training

    g = nx.DiGraph()
    for link in training.advisor_links(data.records):
        g.add_edge(link["advisor"], link["student"])
    culture = data.people().set_index("yok_id")["culture"]
    catalogue = {r["yok_id"] for r in data.catalogue}
    families = sorted(nx.weakly_connected_components(g), key=lambda c: (-len(c), min(c)))[:n]
    x_off, deepest = 0.0, 0
    for comp in families:
        sub = g.subgraph(comp)
        if not nx.is_directed_acyclic_graph(sub):
            continue
        gen: Dict[str, int] = {}
        for v in nx.topological_sort(sub):
            gen[v] = max((gen[u] + 1 for u in sub.predecessors(v)), default=0)
        levels: Dict[int, List[str]] = {}
        for v in sorted(sub, key=lambda v: (gen[v], str(v))):
            levels.setdefault(gen[v], []).append(v)
        width = max(len(nodes) for nodes in levels.values())
        x: Dict[str, float] = {}
        for level in sorted(levels):
            nodes = levels[level]
            if level:
                nodes.sort(key=lambda v: np.mean([x[u] for u in sub.predecessors(v)]))
            for i, v in enumerate(nodes):
                x[v] = x_off + (width - 1) / 2 + (i - (len(nodes) - 1) / 2)
        for u, v in sub.edges():
            ax.plot([x[u], x[v]], [gen[u], gen[v]], color=MUTED, linewidth=1, zorder=1)
        for v in sub:
            inside = v in catalogue
            ax.scatter(x[v], gen[v], s=46, zorder=2, linewidths=1,
                       color=CULTURE_COLOURS.get(culture.get(v), MUTED) if inside else "white",
                       edgecolors="white" if inside else MUTED)
        ax.text(x_off + (width - 1) / 2, max(gen.values()) + 0.45, f"{len(comp)} people, "
                f"{max(gen.values()) + 1} generations", ha="center", va="top", fontsize=7, color=INK2)
        deepest = max(deepest, max(gen.values()))
        x_off += width + 1.2
    ax.set_ylim(deepest + 1.0, -0.4)
    ax.set_axis_off()
    handles = [plt.Line2D([], [], marker="o", linestyle="none", color=c, markersize=6, label=k)
               for k, c in CULTURE_COLOURS.items() if k != "Other"]
    handles.append(plt.Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                              markeredgecolor=MUTED, markersize=6, label="Not in the Catalogue"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.02), fontsize=6.5, ncol=4)
    ax.set_title("C  The Four Largest Academic Families (Advisor Above Student; No Individual Labelled)")


def fig5_heatmap(res: Path, out: Path) -> List[str]:
    heat = pd.read_csv(res / "topics" / "university_area_profiles.csv").set_index("university")
    from .institutions import english_university

    heat.index = [english_university(u) for u in heat.index]
    heat = heat.sort_index()
    order = heat.sum(axis=0).sort_values(ascending=False).index
    heat = heat[order]
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(heat) + 2.4))
    im = ax.imshow(heat.values, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(heat.shape[1]), heat.columns, rotation=55, ha="right", fontsize=6.8)
    ax.set_yticks(range(heat.shape[0]), heat.index, fontsize=7)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("% of the University's Members", color=INK2)
    ax.set_title("Sub-Field Profiles of Universities with ≥ 5 Members (LLM Sub-Field Labels)")
    return save(fig, out, "fig5_university_subfields")


def fig6_international_time(res: Path, out: Path, data) -> List[str]:
    """(A) partner countries, (B) consolidation, (C) cumulative network by period (needs the snapshot)."""
    partners = pd.read_csv(res / "international" / "partner_countries.csv").head(10)
    win = pd.read_csv(res / "temporal" / "windows.csv")
    fig = plt.figure(figsize=(7.2, 5.4))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 0.9])
    a, b = fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[0, 2:])
    network_periods([fig.add_subplot(grid[1, i]) for i in range(4)], data)
    labels = [COUNTRY.get(c, c) for c in partners["country"]][::-1]
    a.barh(labels, partners["pct_of_works_with_countries"][::-1], color=SERIES[0], height=0.62)
    a.set_title("A  Partner Countries")
    a.set_xlabel("% of Works with a Co-Author There")
    a.grid(axis="y", visible=False)
    # Five windows are too few for a line chart (BIB asks for at least 10 points), so dots only.
    x = list(range(len(win)))
    b.plot([i - 0.09 for i in x], win["cumulative_lcc_share_pct"], linestyle="none", color=SERIES[0],
           marker="o", markersize=6, label="Cumulative Network")
    b.plot([i + 0.09 for i in x], win["lcc_share_pct"], linestyle="none", color=SERIES[1],
           marker="s", markersize=5.5, label="Ties within the Window")
    b.set_xticks(x, [w.replace("-", "–\n") for w in win["window"]], fontsize=7)
    b.set_xlim(-0.5, len(win) - 0.5)
    b.set_ylim(0, 100)
    b.set_ylabel("% in Largest Component")
    b.set_title("B  Consolidation over Time")
    b.legend(loc="upper left", fontsize=7)
    fig.tight_layout()
    return save(fig, out, "fig6_international_time")


def network_periods(axes, data) -> None:
    """How the final largest component formed: its members and their ties at the end of each period.

    One layout (from the last period) is kept for every panel; the counts below each panel cover
    every linked member, inside or outside that component.
    """
    import networkx as nx

    from . import network, temporal

    works = network.work_members(data, data.oa_works())
    ends = [span[1] for span in temporal.windows(data.ref_year)][-len(axes):]
    graphs = [network.build_graph(data, works, "core", years=(1900, end)) for end in ends]
    last_lcc = max(nx.connected_components(graphs[-1]), key=len)
    pos = nx.spring_layout(graphs[-1].subgraph(last_lcc), seed=20261101, iterations=300)
    for k, (ax, end, g) in enumerate(zip(axes, ends, graphs)):
        linked = [v for v in g if g.degree(v) > 0]
        sub = g.subgraph([v for v in linked if v in pos])
        nx.draw_networkx_edges(sub, pos, ax=ax, edge_color="#c9c8c2", width=0.4)
        for culture, colour in CULTURE_COLOURS.items():
            nodes = [v for v in sub if sub.nodes[v].get("culture") == culture]
            nx.draw_networkx_nodes(sub, pos, nodelist=nodes, node_color=colour, node_size=9, ax=ax,
                                   linewidths=0)
        lcc = max((len(c) for c in nx.connected_components(g.subgraph(linked))), default=0)
        ax.set_title(("C  " if k == 0 else "") + f"By {end}", fontsize=8.5)
        ax.text(0.5, -0.02, f"{len(linked)} linked members,\nlargest group {lcc}", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.8, color=INK2)
        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_axis_off()


def figS1_lorenz(res: Path, out: Path) -> List[str]:
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    for i, (name, label) in enumerate((("lorenz_universities", "Universities"), ("lorenz_cities", "Cities"))):
        df = pd.read_csv(res / "census" / f"{name}.csv")
        ax.plot(df["unit_share"], df["people_share"], color=SERIES[i], label=label)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="Equal")
    ax.set_xlabel("Cumulative Share of Units")
    ax.set_ylabel("Cumulative Share of Members")
    ax.set_title("Concentration (Lorenz Curves)")
    ax.legend(fontsize=7)
    return save(fig, out, "figS1_lorenz")


CULTURES = ("Computational", "Hybrid", "Life sciences & medicine")


def fig7_culture_subfields(res: Path, out: Path) -> List[str]:
    """Sub-field shares by department culture (the "two cultures")."""
    prof = pd.read_csv(res / "topics" / "culture_area_profiles.csv").set_index("area")
    size = prof.loc["Labelled members"]
    heat = prof.drop(index="Labelled members")[list(CULTURES)]
    heat = heat.loc[heat.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(4.6, 0.27 * len(heat) + 1.6))
    im = ax.imshow(heat.values, cmap=BLUES, vmin=0, vmax=50, aspect="auto")
    ax.set_xticks(range(len(CULTURES)), [f"{c.replace(' & ', ' &\n')}\n(n = {int(size[c])})" for c in CULTURES],
                  fontsize=7)
    ax.set_yticks(range(len(heat)), heat.index, fontsize=7)
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            val = heat.values[i, j]
            ax.text(j, i, whole_pct(val, size[CULTURES[j]]), ha="center", va="center", fontsize=6.5,
                    color="white" if val >= 30 else INK2)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("% of the Culture's Labelled Members", color=INK2)
    ax.set_title("Sub-Fields by Department Culture")
    return save(fig, out, "fig7_culture_subfields")


def fig8_position_impact(res: Path, out: Path) -> List[str]:
    """Median FWCI (with interquartile range) by co-author degree group and component."""
    df = pd.read_csv(res / "impact" / "position_groups.csv", dtype={"degree_group": str})
    groups = ["0", "1-2", "3-5", "6+"]
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    for k, (in_lcc, label, marker) in enumerate(((0, "Outside the Largest Component", "s"),
                                                 (1, "In the Largest Component", "o"))):
        sub = df[df["in_lcc"] == in_lcc].set_index("degree_group")
        side = 1 if in_lcc else -1
        xs = [groups.index(g) + 0.12 * side for g in sub.index]
        med = sub["median_fwci"].values
        ax.errorbar(xs, med, yerr=[med - sub["q1_fwci"].values, sub["q3_fwci"].values - med], fmt=marker,
                    color=SERIES[k], markersize=6, elinewidth=1.4, capsize=3, label=label)
        for x, m, n in zip(xs, med, sub["members"]):
            ax.text(x + 0.08 * side, m, f"n={n}", fontsize=6.5, color=INK2, va="center",
                    ha="left" if in_lcc else "right")
    ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xticks(range(len(groups)), groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    ax.set_xlabel("Co-Authors in the Catalogue (Degree)")
    ax.set_ylabel("Median FWCI (IQR)")
    ax.set_title("Network Position and Impact")
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    return save(fig, out, "fig8_position_impact")


def figDB_subfields(res: Path, out: Path) -> List[str]:
    """Resource paper: catalogue members per curated sub-field."""
    areas = pd.read_csv(res / "topics" / "areas.csv").sort_values("members")
    fig, ax = plt.subplots(figsize=(4.6, 0.2 * len(areas) + 1.0))
    ax.barh(areas["area"], areas["members"], color=SERIES[0], height=0.65)
    for y, n in enumerate(areas["members"]):
        ax.text(n + 1, y, str(n), va="center", fontsize=7, color=INK2)
    ax.set_xlim(0, areas["members"].max() * 1.15)
    ax.set_xlabel("Catalogue Members with the Label")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    ax.set_title("Curated Sub-Fields")
    return save(fig, out, "figDB_subfields")


def validation_rows(res: Path) -> List[Dict[str, Any]]:
    """Precision, recall and F1 of the three checked tasks (Database paper, Figure 4B).

    Catalogue membership and sub-field labels are scored against the three-labeller panel; the
    identity matches by the hand check of a random sample (precision with its Wilson 95% interval).
    Recall of the catalogue is a sample-level figure (the outside half is enriched for near misses).
    """
    v = json.loads((res / "validation" / "scores.json").read_text(encoding="utf-8"))
    c, sf = v["community"], v["subfields"]
    p, r = c["precision"], c["recall_in_sample"]
    rows = [{"task": "Catalogue Membership\n(Panel Sample)", "precision": p, "recall": r,
             "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0},
            {"task": "Sub-Field Labels\n(Panel)", "precision": sf["precision"], "recall": sf["recall"], "f1": sf["f1"]}]
    hand = res / "identity" / "hand_check.json"
    if hand.exists():
        h = json.loads(hand.read_text(encoding="utf-8"))
        rows.append({"task": f"Identity Matches\n(Hand Check, n = {h['correct'] + h['wrong']})",
                     "precision": h["precision"], "ci": (h["ci95_low"], h["ci95_high"])})
    return rows


def figDB_pipeline_validation(res: Path, out: Path) -> List[str]:
    """Resource paper: (A) from scored records to curated catalogue; (B) precision, recall and F1."""
    s = json.loads((res / "summary.json").read_text(encoding="utf-8"))
    core = s["network"]["core"]
    stages = [("Scored Researcher Records", s["census"]["n_records"]),
              ("Public Catalogue", s["census"]["n_catalogue"]),
              ("Matched to OpenAlex (ORCID)", s["identity"]["with_openalex_author"]),
              ("With Sub-Field Labels", s["topics"]["labelled_members"]),
              ("With a Co-Author in the Catalogue", core["nodes"] - core["isolates"])]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1, 1.05]})
    labels, values = zip(*stages)
    a.barh(list(labels)[::-1], list(values)[::-1], color=SERIES[0], height=0.6)
    for y, val in enumerate(list(values)[::-1]):
        a.text(val + 15, y, f"{val:,}", va="center", fontsize=7.5, color=INK2)
    a.set_xlim(0, max(values) * 1.18)
    a.set_title("A  Records to Catalogue")
    a.set_xlabel("Researchers")
    a.grid(axis="y", visible=False)
    rows = validation_rows(res)
    measures = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]
    h = 0.24
    for i, row in enumerate(rows):
        base = len(rows) - 1 - i
        present = [key for key, _ in measures if key in row]
        for j, (key, name) in enumerate(measures):
            if key not in row:
                continue
            y = base + ((len(present) - 1) / 2 - present.index(key)) * h
            val = row[key]
            b.barh(y, val, height=h * 0.9, color=SERIES[j], label=name if i == 0 else None)
            text_x = val + 0.02
            if key == "precision" and "ci" in row:
                lo, hi = row["ci"]
                b.errorbar(val, y, xerr=[[val - lo], [hi - val]], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=4)
                b.text(hi + 0.02, y, f"{val:.2f} (95% CI {lo:.2f}\u2013{hi:.2f})", va="center", fontsize=6.8, color=INK2)
                continue
            b.text(text_x, y, f"{val:.2f}", va="center", fontsize=6.8, color=INK2)
    b.set_yticks(range(len(rows))[::-1], [r["task"] for r in rows], fontsize=7.3)
    b.set_xlim(0, 1.6)
    b.set_xticks([0, 0.5, 1.0])
    b.set_title("B  Validation")
    b.set_xlabel("Score")
    b.grid(axis="y", visible=False)
    b.legend(fontsize=7, loc="center right", ncol=1, handlelength=1.2)
    fig.tight_layout()
    return save(fig, out, "figDB_pipeline_validation")


RECOMMENDER_METHODS = [("topic_cosine", "Topic Similarity of Works"), ("common_neighbours", "Common Neighbours"),
                       ("pref_attachment", "Preferential Attachment"), ("neg_path_length", "Shortest-Path Length"),
                       ("gradient_boosting", "Gradient Boosting (Compact Features)"),
                       ("logistic_regression", "Logistic Regression (Compact Features)")]


def figDB_recommender(res: Path, out: Path) -> List[str]:
    """Resource paper: retrospective ROC-AUC of the portal's recommender against the baselines."""
    lp = json.loads((res / "linkpred" / "linkpred.json").read_text(encoding="utf-8"))
    rows = [(name, lp["evaluation"][key]["roc_auc"], False) for key, name in RECOMMENDER_METHODS]
    rows.append(("TRBio Recommender (Portal Features)", lp["portal_model"]["test_roc_auc"], True))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    for y, (name, auc, ours) in enumerate(rows):
        colour = SERIES[1] if ours else SERIES[0]
        ax.hlines(y, 0.5, auc, color=colour, linewidth=2)
        ax.plot(auc, y, "o", color=colour, markersize=7 if ours else 6)
        ax.text(auc + 0.012, y, f"{auc:.2f}", va="center", fontsize=7.5, color=INK, fontweight="bold" if ours else None)
    ax.axvline(0.5, color=MUTED, linestyle="--", linewidth=1)
    ax.text(0.505, -0.75, "chance (0.5)", fontsize=7, color=MUTED, va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
    ax.set_xlim(0.45, 0.9)
    ax.set_ylim(-1.1, len(rows) - 0.5)
    ax.set_xlabel(f"ROC-AUC on Collaborations Formed after {lp.get('test_cutoff', 2020)}")
    ax.set_title("Collaborator Recommender and Baselines")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return save(fig, out, "figDB_recommender")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--snapshot", type=Path)
    ap.add_argument("--derived", type=Path)
    ap.add_argument("--openalex", type=Path)
    args = ap.parse_args(argv)
    style()
    res = args.results.expanduser()
    out = res / "figures"
    made: Dict[str, List[str]] = {}
    # Figures 2, 4 and 6 need the snapshot (individual-level data) and are made only with it.
    for fn in (fig1_growth_departments, fig3_university_map, figS2_institution_cities, fig5_heatmap,
               fig7_culture_subfields, fig8_position_impact, figS1_lorenz, figDB_subfields):
        made[fn.__name__] = fn(res, out)
    if (res / "validation" / "scores.json").exists():
        made["figDB_pipeline_validation"] = figDB_pipeline_validation(res, out)
    if (res / "linkpred" / "linkpred.json").exists():
        made["figDB_recommender"] = figDB_recommender(res, out)
    if args.snapshot:
        from . import dataset
        data = dataset.load(args.snapshot.expanduser(), args.derived.expanduser(), args.openalex.expanduser())
        made["fig2_network"] = fig2_network(data, out)
        made["fig4_training"] = fig4_training(res, out, data)
        made["fig6_international_time"] = fig6_international_time(res, out, data)
    print(json.dumps(made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
