"""
Project FOCUS · Dashboard · the charts (Altair, so they zoom and have tooltips)

Every chart the dashboard draws is built here from the tables data.py makes.
app.py only places them on the screen. Altair comes with Streamlit.

Colours follow one rule each, the same in every tab:
    focused      blue      (the true label, or what a model called the window)
    distracted   orange
    no label     a faint grey band: nothing to compare against there
    model output aqua      (P(focused), the rules score, the live focus score)
    other measures violet  (band power, accuracy bars), never next to blue
    right/wrong  light grey / dark grey in the agreement strip (lightness, not
                 hue, so it reads the same for colour-blind readers and in print)
    buzz         ink-coloured line, its shape says true / false alarm
These are the validated light and dark steps of the team's chart palette
(blue, orange and aqua pass the colour-blind checks as a set). The dark-mode
steps are used when Streamlit runs in dark mode.
"""

import warnings

import altair as alt
import numpy as np
import pandas as pd

from . import data

# The stacked rows of a chart share ONE zoom (the same selection added to each
# row), which is what we want. Altair warns about it every time anyway.
warnings.filterwarnings("ignore", message="Automatically deduplicated selection parameter",
                        category=UserWarning)

PALETTES = {
    "light": {"ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
              "baseline": "#c3c2b7", "focused": "#2a78d6", "distracted": "#eb6834",
              "output": "#1baf7a", "measure": "#6250d6", "no_label": "#e1e0d9",
              "right": "#c3c2b7", "wrong": "#52514e", "skipped": "#898781"},
    "dark": {"ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
             "baseline": "#383835", "focused": "#3987e5", "distracted": "#d95926",
             "output": "#199e70", "measure": "#9085e9", "no_label": "#2c2c2a",
             "right": "#383835", "wrong": "#c3c2b7", "skipped": "#898781"},
}

RIGHT_NAME, WRONG_NAME, SKIPPED_NAME = "✓ right", "✗ wrong", "skipped / dropped"
STATE_DOMAIN = [data.FOCUSED, data.DISTRACTED, data.NO_LABEL, RIGHT_NAME, WRONG_NAME, SKIPPED_NAME]
BUZZ_DOMAIN = [data.TRUE_ALARM, data.FALSE_ALARM, data.UNLABELLED]
BUZZ_SHAPES = ["triangle-down", "cross", "circle"]
X_TITLE = "seconds into the recording (s); each 2 s window is drawn at its centre"


def palette(mode):
    return PALETTES.get(mode or "light", PALETTES["light"])


def _state_scale(p):
    return alt.Scale(domain=STATE_DOMAIN, range=[p["focused"], p["distracted"], p["no_label"],
                                                 p["right"], p["wrong"], p["skipped"]])


def _finish(chart, p):
    """Recessive chrome: hairline solid grid, no frame around the plot.

    A chart (or a stack of rows) fills the page's width, axis labels
    included, and keeps the height it asked for as its plot height, so the
    legend and axes don't squeeze the bars. Small multiples keep their fixed
    panel size."""
    if not isinstance(chart, (alt.HConcatChart, alt.FacetChart)):
        chart = chart.properties(autosize=alt.AutoSizeParams(type="fit-x", contains="padding"))
    return (chart.configure_view(stroke=None)
            .configure_axis(gridColor=p["grid"], domainColor=p["baseline"], tickColor=p["baseline"],
                            labelColor=p["ink2"], titleColor=p["ink2"], gridDash=[])
            .configure_legend(labelColor=p["ink2"], titleColor=p["ink2"], orient="top",
                              labelLimit=340, titleLimit=340))


def line_pieces(frame, value, t="t", step=data.STEP_SECONDS):
    """Rows with a value, with a "piece" number that changes at every gap, so a
    line breaks where windows are missing instead of drawing across them."""
    f = frame.dropna(subset=[value]).sort_values(t).copy()
    if not len(f):
        f["piece"] = []
        f["alone"] = []
        return f
    gap = np.diff(f[t].to_numpy(dtype=float), prepend=-np.inf) > 1.5 * step
    f["piece"] = np.cumsum(gap)
    f["alone"] = f.groupby("piece")[t].transform("size") == 1
    return f


# ---------------------------------------------------------------------------
# The core view: detector vs labels over time
# ---------------------------------------------------------------------------
def track_rows(timeline, skipped_column=None):
    """The band rows of the timeline as one long table: track, value, start,
    end (s), n_windows."""
    parts = []

    def add(track, frame, column, rename=None):
        seg = data.segments(frame, column)
        if len(seg):
            seg["track"] = track
            if rename:
                seg["value"] = seg["value"].map(lambda v: rename.get(v, v))
            parts.append(seg)

    add("true label", timeline, "label_name")
    predicted = timeline[timeline["predicted_name"] != ""]
    add("predicted", predicted, "predicted_name")
    scored = timeline[timeline["agreement"] != data.NOT_SCORED]
    add("agreement", scored, "agreement", {data.RIGHT: RIGHT_NAME, data.WRONG: WRONG_NAME})
    if skipped_column == "status":       # offline: windows the artifact step threw out
        add("dropped (artifact)", timeline[timeline["status"] == "artifact"].assign(v=SKIPPED_NAME), "v")
    elif skipped_column == "quality":    # replay: one row per skip reason
        q = timeline[timeline["quality"].notna() & (timeline["quality"].astype(str) != "ok")]
        for reason in [r for r in data.SKIP_REASONS if (q["quality"] == r).any()] + \
                sorted(set(q["quality"]) - set(data.SKIP_REASONS)):
            add(f"skipped: {reason}", q[q["quality"] == reason].assign(v=SKIPPED_NAME), "v")
    if not parts:
        return pd.DataFrame(columns=["start", "end", "value", "n_windows", "track"])
    return pd.concat(parts, ignore_index=True)


def timeline_chart(timeline, *, mode="light", output_title="P(focused)", output_domain=(0, 1),
                   threshold=0.5, threshold_text="threshold", buzzes=None, skipped_column=None,
                   width=None):
    """Four rows on one zoomable time axis (drag to pan, scroll to zoom, double-click to reset):
    true labels, the model's output with its threshold, predicted state and
    agreement (plus skipped windows and buzzes for a replay)."""
    p = palette(mode)
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    width = width or "container"
    rows = track_rows(timeline, skipped_column)
    lo = float(timeline["t"].min() - 1) if len(timeline) else 0.0
    hi = float(timeline["t"].max() + 1) if len(timeline) else 1.0
    x_scale = alt.Scale(domain=[lo, hi], nice=False, zero=False)
    color = alt.Color("value:N", scale=_state_scale(p), title=None,
                      legend=alt.Legend(orient="top", symbolType="square"))
    band_tooltip = [alt.Tooltip("track:N"), alt.Tooltip("value:N", title="value"),
                    alt.Tooltip("start:Q", title="from (s)", format=".2f"),
                    alt.Tooltip("end:Q", title="to (s)", format=".2f"),
                    alt.Tooltip("n_windows:Q", title="windows")]

    # Every row puts its time in a column called t: the rows share one zoom,
    # and Vega-Lite only pans a row whose x field matches the others'
    def bands(tracks, height, show_axis):
        frame = rows[rows["track"].isin(tracks)].assign(t=lambda f: f["start"])
        order = [t for t in tracks if t in set(frame["track"])] or tracks[:1]
        axis = alt.Axis(title=X_TITLE, grid=False) if show_axis else \
            alt.Axis(title=None, labels=False, ticks=False, domain=False, grid=False)
        return alt.Chart(frame).mark_rect().encode(
            x=alt.X("t:Q", scale=x_scale, axis=axis),
            x2="end:Q",
            y=alt.Y("track:N", sort=order, title=None,
                    scale=alt.Scale(paddingInner=0.25, paddingOuter=0.1),
                    axis=alt.Axis(ticks=False, domain=False, labelLimit=170, labelPadding=6)),
            color=color, tooltip=band_tooltip,
        ).properties(width=width, height=height * len(order)).add_params(zoom)

    lower_tracks = ["predicted", "agreement"] + [t for t in pd.unique(rows["track"])
                                                if t.startswith(("skipped", "dropped"))]
    top = bands(["true label"], 26, False)

    # The model's output, broken at gaps, with its threshold
    pieces = line_pieces(timeline, "output")
    base = alt.Chart(pieces).encode(x=alt.X("t:Q", scale=x_scale, axis=alt.Axis(
        title=None, labels=False, ticks=False, domain=False)))
    y = alt.Y("output:Q", title=output_title,
              scale=alt.Scale(domain=list(output_domain)) if output_domain else alt.Scale(zero=False))
    line = base.mark_line(strokeWidth=2, color=p["output"], strokeCap="round",
                          strokeJoin="round").encode(y=y, detail="piece:N")
    alone = base.transform_filter(alt.datum.alone).mark_circle(size=36, color=p["output"],
                                                               opacity=1).encode(y=y)
    # (an empty layer only makes Vega warn, so the dots come only when there are any)
    layers = [line, alone] if pieces["alone"].any() else [line]
    if threshold is not None:
        th = pd.DataFrame({"y": [threshold], "text": [f"{threshold_text} {threshold:g}"]})
        layers.append(alt.Chart(th).mark_rule(color=p["muted"], strokeDash=[4, 3],
                                              strokeWidth=1).encode(y="y:Q"))
        layers.append(alt.Chart(th).mark_text(align="left", baseline="bottom", dx=4, dy=-2,
                                              color=p["ink2"], fontSize=11)
                      .encode(y="y:Q", text="text:N", x=alt.value(0)))
    # Crosshair: the nearest window's numbers, wherever the pointer is
    hover = alt.selection_point(fields=["t"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)
    tips = [alt.Tooltip("t:Q", title="window centre (s)", format=".2f"),
            alt.Tooltip("window_start:Q", title="window_start (s)", format=".2f"),
            alt.Tooltip("output:Q", title=output_title, format=".3f"),
            alt.Tooltip("label_name:N", title="true label"),
            alt.Tooltip("predicted_name:N", title="predicted"),
            alt.Tooltip("agreement:N")]
    cross = alt.Chart(timeline).mark_rule(color=p["ink2"], strokeWidth=1).encode(
        x=alt.X("t:Q", scale=x_scale),
        opacity=alt.when(hover).then(alt.value(0.5)).otherwise(alt.value(0)),
        # Both selections live on this one layer: Vega-Lite rejects a hover
        # selection that ends up on two layers of the same panel
        tooltip=tips).add_params(hover, zoom)
    layers.append(cross)
    buzz_frame = _buzz_frame(buzzes)
    if len(buzz_frame):
        layers.append(alt.Chart(buzz_frame).mark_rule(color=p["ink"], strokeWidth=1.5).encode(
            x=alt.X("t:Q", scale=x_scale), tooltip=_buzz_tooltip()))
    middle = alt.layer(*layers).properties(width=width, height=170)

    lower = bands(lower_tracks, 24, len(buzz_frame) == 0)
    charts = [top, middle, lower]
    if len(buzz_frame):
        charts.append(alt.Chart(buzz_frame).mark_point(size=90, filled=True, color=p["ink"]).encode(
            x=alt.X("t:Q", scale=x_scale, axis=alt.Axis(title=X_TITLE, grid=False)),
            y=alt.Y("track:N", title=None, axis=alt.Axis(ticks=False, domain=False, labelPadding=6)),
            shape=alt.Shape("outcome:N", scale=alt.Scale(domain=BUZZ_DOMAIN, range=BUZZ_SHAPES),
                            title="buzz, by its deciding window's label"),
            tooltip=_buzz_tooltip()).properties(width=width, height=26).add_params(zoom))
    chart = alt.vconcat(*charts, spacing=4).resolve_scale(x="shared", color="shared")
    return _finish(chart, p)


def _buzz_frame(buzzes):
    if buzzes is None or not len(buzzes):
        return pd.DataFrame(columns=["t", "t_stream", "window_start", "outcome", "track"])
    f = buzzes.copy()
    if "outcome" not in f.columns:
        f["outcome"] = data.UNLABELLED
    f["track"] = "buzz"
    f["t"] = f["t_stream"]           # same x field as the other rows (see timeline_chart)
    for column in ("deciding_label", "drift_to_buzz_s", "dismissed"):
        if column not in f.columns:
            f[column] = np.nan
    f["dismissed"] = f["dismissed"].map({True: "yes", False: "no"}).fillna("")
    return f


def _buzz_tooltip():
    return [alt.Tooltip("t_stream:Q", title="buzz at (s)", format=".2f"),
            alt.Tooltip("window_start:Q", title="deciding window_start (s)", format=".2f"),
            alt.Tooltip("deciding_label:N", title="its label"),
            alt.Tooltip("outcome:N"),
            alt.Tooltip("drift_to_buzz_s:Q", title="drift → buzz (s)", format=".2f"),
            alt.Tooltip("dismissed:N")]


# ---------------------------------------------------------------------------
# Summary vs chance
# ---------------------------------------------------------------------------
def accuracy_chart(results, mode="light", value="balanced_acc", chance="chance_balanced_acc"):
    """Each model's balanced accuracy (bar) next to its chance level (tick),
    with the 50% line. Values are printed at the bar ends."""
    p = palette(mode)
    order = list(results["model"])
    rows = []
    for _, r in results.iterrows():
        rows.append({"model": r["model"], "what": "balanced accuracy", "value": r[value],
                     "p": r.get("p_value", np.nan)})
        rows.append({"model": r["model"], "what": "chance (same model, time-shifted labels)",
                     "value": r[chance], "p": r.get("p_value", np.nan)})
    long = pd.DataFrame(rows)
    labels = results.assign(x=np.fmax(results[value].astype(float), results[chance].astype(float)),
                            text=results[value].map(lambda v: "" if pd.isna(v) else f"{v:.1%}"))
    what = alt.Color("what:N", title=None, scale=alt.Scale(
        domain=["balanced accuracy", "chance (same model, time-shifted labels)"],
        range=[p["measure"], p["ink"]]))
    y = alt.Y("model:N", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False, labelLimit=200))
    x = alt.X("value:Q", title="balanced accuracy (%)", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1]))
    tips = [alt.Tooltip("model:N"), alt.Tooltip("what:N"), alt.Tooltip("value:Q", format=".1%"),
            alt.Tooltip("p:Q", title="p", format=".3f")]
    bars = alt.Chart(long).transform_filter(alt.datum.what == "balanced accuracy").mark_bar(
        size=18, cornerRadiusEnd=4).encode(x=x, y=y, color=what, tooltip=tips)
    ticks = alt.Chart(long).transform_filter(alt.datum.what != "balanced accuracy").mark_tick(
        thickness=2.5, size=26).encode(x=x, y=y, color=what, tooltip=tips)
    half = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(color=p["baseline"], strokeWidth=1).encode(x="x:Q")
    text = alt.Chart(labels).mark_text(align="left", dx=6, color=p["ink2"], fontSize=12).encode(
        x="x:Q", y=y, text="text:N")
    chart = alt.layer(half, bars, ticks, text).properties(width="container", height=44 * len(order))
    return _finish(chart, p)


def cross_run_chart(per_run, mode="light"):
    """Small multiples, one panel per model: balanced accuracy on each
    held-out run (bars), its chance (tick) and the 50% line."""
    p = palette(mode)
    f = per_run.copy()
    f["run"] = f["run"].astype(str).str.replace("task-", "", regex=False)
    tips = [alt.Tooltip("run:N", title="held-out run"), alt.Tooltip("model:N"),
            alt.Tooltip("balanced_acc:Q", title="balanced accuracy", format=".1%"),
            alt.Tooltip("chance_balanced_acc:Q", title="chance", format=".1%"),
            alt.Tooltip("p_value:Q", title="p", format=".3f"),
            alt.Tooltip("n_windows:Q", title="windows")]
    x = alt.X("run:N", title=None, axis=alt.Axis(labelAngle=0, ticks=False))
    y = alt.Y("balanced_acc:Q", title="balanced accuracy (%)", scale=alt.Scale(domain=[0, 1]),
              axis=alt.Axis(format="%", values=[0, 0.25, 0.5, 0.75, 1]))
    bars = alt.Chart().mark_bar(size=20, cornerRadiusEnd=4, color=p["measure"]).encode(
        x=x, y=y, tooltip=tips)
    ticks = alt.Chart().mark_tick(thickness=2.5, size=26, color=p["ink"]).encode(
        x=x, y="chance_balanced_acc:Q", tooltip=tips)
    half = alt.Chart().mark_rule(color=p["baseline"]).encode(y=alt.datum(0.5))
    chart = alt.layer(half, bars, ticks, data=f).properties(width=300, height=170).facet(
        facet=alt.Facet("model:N", title=None, sort=list(pd.unique(f["model"])),
                        header=alt.Header(labelColor=p["ink2"], labelFontSize=12, labelAnchor="start")),
        columns=2)
    return _finish(chart, p)


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------
def band_power_chart(long, mode="light", dropped=None, dropped_title="dropped"):
    """θ, α and β power over time as three small multiples (each its own log
    axis, they differ several-fold), sharing one zoomable time axis. dropped:
    optional window_start values to mark in a strip underneath."""
    p = palette(mode)
    if dropped is not None and not len(dropped):
        dropped = None                   # nothing dropped: no empty strip
    zoom = alt.selection_interval(bind="scales", encodings=["x"])
    charts = []
    bands = [b for b in data.BANDS if (long["band"] == b).any()]
    for i, band in enumerate(bands):
        pieces = line_pieces(long[long["band"] == band], "power")
        # Grid lines only at powers of ten (1, 10, 100 ...), not at every log tick
        positive = pieces["power"][pieces["power"] > 0]
        decades = (np.arange(np.floor(np.log10(positive.min())), np.ceil(np.log10(positive.max())) + 1)
                   if len(positive) else np.arange(0, 2))
        last = i == len(bands) - 1 and dropped is None
        axis = alt.Axis(title=X_TITLE if last else None, labels=last, ticks=last, grid=False)
        enc = dict(x=alt.X("t:Q", axis=axis, scale=alt.Scale(zero=False, nice=False)),
                   y=alt.Y("power:Q", title=data.BAND_LABELS[band].split(" ", 1)[0] + " (µV²/Hz)",
                           scale=alt.Scale(type="log", zero=False),
                           axis=alt.Axis(values=[float(10.0 ** d) for d in decades], format="~g")),
                   tooltip=[alt.Tooltip("t:Q", title="window centre (s)", format=".2f"),
                            alt.Tooltip("power:Q", title=f"{band} power (µV²/Hz)", format=".3g")])
        line = alt.Chart(pieces).mark_line(strokeWidth=1.5, color=p["measure"]).encode(
            detail="piece:N", **enc)
        dots = alt.Chart(pieces).transform_filter(alt.datum.alone).mark_circle(
            size=20, color=p["measure"]).encode(**enc)
        marks = [line, dots] if pieces["alone"].any() else [line]
        charts.append(alt.layer(*marks).properties(
            width="container", height=110, title=alt.TitleParams(
                data.BAND_LABELS[band], anchor="start", fontSize=12, color=p["ink2"])).add_params(zoom))
    if dropped is not None:
        f = pd.DataFrame({"t": np.asarray(dropped, dtype=float) + data.WINDOW_SECONDS / 2,
                          "track": dropped_title})
        charts.append(alt.Chart(f).mark_tick(color=p["skipped"], thickness=1.5, size=16).encode(
            x=alt.X("t:Q", axis=alt.Axis(title=X_TITLE, grid=False)),
            y=alt.Y("track:N", title=None, axis=alt.Axis(ticks=False, domain=False)),
            tooltip=[alt.Tooltip("t:Q", title="window centre (s)", format=".2f")],
        ).properties(width="container", height=24).add_params(zoom))
    return _finish(alt.vconcat(*charts, spacing=8).resolve_scale(x="shared"), p)


def hbar_chart(frame, category, value, *, mode="light", title="", fmt=".1f", sort=None,
               extra_tooltip=()):
    """Plain horizontal bars, one hue, value printed at the bar end."""
    p = palette(mode)
    f = frame.copy()
    f["text"] = f[value].map(lambda v: "" if pd.isna(v) else format(v, fmt))
    y = alt.Y(f"{category}:N", sort=sort if sort is not None else "-x", title=None,
              axis=alt.Axis(ticks=False, domain=False, labelLimit=200))
    x = alt.X(f"{value}:Q", title=title, scale=alt.Scale(zero=True, nice=True))
    tips = [alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", title=title, format=fmt),
            *extra_tooltip]
    bars = alt.Chart(f).mark_bar(size=16, cornerRadiusEnd=4, color=p["measure"]).encode(
        x=x, y=y, tooltip=tips)
    text = alt.Chart(f).mark_text(align="left", dx=5, color=p["ink2"], fontSize=12).encode(
        x=x, y=y, text="text:N")
    return _finish(alt.layer(bars, text).properties(width="container", height=30 * max(len(f), 1)), p)


def blinks_chart(blinks, mode="light"):
    """Blinks per minute, one bar per minute of the recording."""
    p = palette(mode)
    f = blinks.assign(end=blinks["t"] + 60)
    return _finish(alt.Chart(f).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
                                         color=p["measure"]).encode(
        x=alt.X("t:Q", title="seconds into the recording (s)"), x2="end:Q",
        y=alt.Y("blinks_per_min:Q", title="blinks per minute"),
        tooltip=[alt.Tooltip("t:Q", title="minute starting at (s)"),
                 alt.Tooltip("blinks_per_min:Q", title="blinks / min", format=".1f")],
    ).properties(width="container", height=140), p)


# ---------------------------------------------------------------------------
# History & profile
# ---------------------------------------------------------------------------
def focus_curve_chart(timeline, mode="light", threshold=None):
    """One session's focus score over time with its 30 s average (past windows only)."""
    p = palette(mode)
    f = timeline[["t", "output"]].copy()
    f["average"] = f["output"].rolling(60, min_periods=10).mean()   # 60 windows = 30 s
    pieces = line_pieces(f, "output")
    raw = alt.Chart(pieces).mark_line(strokeWidth=1, color=p["output"], opacity=0.45).encode(
        x=alt.X("t:Q", title="seconds into the recording (s)"),
        y=alt.Y("output:Q", title="focus score (1 = focused)", scale=alt.Scale(domain=[0, 1])),
        detail="piece:N")
    avg = alt.Chart(f.dropna(subset=["average"])).mark_line(strokeWidth=2, color=p["output"]).encode(
        x="t:Q", y="average:Q",
        tooltip=[alt.Tooltip("t:Q", format=".1f", title="s"),
                 alt.Tooltip("average:Q", format=".2f", title="30 s average")])
    layers = [raw, avg]
    if threshold is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(
            color=p["muted"], strokeDash=[4, 3]).encode(y="y:Q"))
    return _finish(alt.layer(*layers).properties(width="container", height=160), p)


def trend_chart(overview, mode="light"):
    """Across a user's sessions: balanced accuracy, buzzes per hour and dismiss
    rate, as three small multiples over time (one point per session)."""
    p = palette(mode)
    f = overview.dropna(subset=["started"]).copy()
    f["buzzes_per_hour"] = f["buzzes"].astype(float) / (f["minutes"] / 60)
    # (column, panel title, number format, fixed 0-100% axis?)
    panels = [("balanced_accuracy", "balanced accuracy (%)", ".0%", True),
              ("buzzes_per_hour", "buzzes per hour", ".0f", False),
              ("dismiss_rate", "dismiss rate (%)", ".0%", True)]
    charts = []
    for i, (column, title, fmt, percent) in enumerate(panels):
        last = i == len(panels) - 1
        enc = dict(x=alt.X("started:T", title="session start" if last else None,
                           axis=alt.Axis(labels=last, ticks=last)),
                   y=alt.Y(f"{column}:Q", title=None, axis=alt.Axis(format=fmt, tickCount=3),
                           scale=alt.Scale(domain=[0, 1]) if percent else alt.Scale(zero=True)),
                   tooltip=[alt.Tooltip("session:N"), alt.Tooltip("file:N"), alt.Tooltip("scorer:N"),
                            alt.Tooltip(f"{column}:Q", title=title, format=fmt)])
        g = f.dropna(subset=[column])
        line = alt.Chart(g).mark_line(strokeWidth=2, color=p["measure"]).encode(**enc)
        dots = alt.Chart(g).mark_circle(size=70, color=p["measure"], opacity=1).encode(**enc)
        charts.append(alt.layer(line, dots).properties(width="container", height=80, title=alt.TitleParams(
            title, anchor="start", fontSize=12, color=p["ink2"])))
    return _finish(alt.vconcat(*charts, spacing=10).resolve_scale(x="shared"), p)
