# -*- coding: utf-8 -*-
"""
Paper Figure 1 (combined) - 3 hospitalization seasons x 2 columns:
  Left column  : per-season error trajectory (twin-axis: ground truth + relative error)
  Right column : per-season PCoA (classical/metric MDS on Euclidean distances)
                 with a synthetic PERFECT (error=0) reference point

One horizon only (h=1 by default, configurable below).

Output: report/paper_fig1_combined.png / .pdf
"""
import os
import sys
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(__file__))
from config import DATA_DIR  # noqa: E402
from _source_data import dump  # noqa: E402

try:
    import umap  # noqa: E402  (legacy import; figure now uses PCoA - kept for back-compat)
except Exception:
    umap = None

# -------------------------------------------------------------------
# Config
# -------------------------------------------------------------------
HORIZON = int(os.environ.get('FIG1_HORIZON', '0'))  # 0-week-ahead by default; SI uses alt horizons
POOL = os.environ.get('FIG1_POOL', 'all12')  # 'team9' = nine individual-team models only (R2#2), no hub products
if POOL == 'team9':
    from config import MODELS as _ALL, _NON_TEAM
    KEEP = [m for m in _ALL if m not in _NON_TEAM]
else:
    KEEP = None
BASE = os.path.dirname(__file__)
OUT_DIR = os.path.join(BASE, "report")
os.makedirs(OUT_DIR, exist_ok=True)

C_AVG = "#EA9E58"      # mean-ensemble-error trajectory (was big red #D62728)
C_MODEL = "#7a7a7a"
C_TRUTH = "#1a1a1a"
C_REAL = "#377eb8"
C_PERFECT = "#ED8D5A"  # PERFECT star (was red)

# Model categorization based on FluSight Hub model-metadata YAML files.
# (See model-metadata/*.yml in the FluSight hub for full methods descriptions.)
MODEL_CATEGORY = {
    "CEPH-Rtrend_fluH":   "mechanistic",
    "PSI-PROF":           "mechanistic",
    "CU-ensemble":        "hybrid",
    "CMU-TimeSeries":     "statistical/ML",
    "FluSight-baseline":  "statistical/ML",
    "MIGHTE-Nsemble":     "statistical/ML",
    "SigSci-TSENS":       "statistical/ML",
    "UM-DeepOutbreak":    "statistical/ML",
    "UMass-flusion":      "statistical/ML",
    "UVAFluX-Ensemble":   "statistical/ML",
    "FluSight-ensemble":  "ensemble",
    "FluSight-lop_norm":  "hybrid",
}
CATEGORY_COLOR = {
    "mechanistic":     "#4198AC",   # blue
    "statistical/ML":  "#7BC0CD",   # light blue
    "hybrid":          "#DBCB92",   # sand
    "ensemble":        "#51999F",   # teal (official FluSight ensemble diamond)
}
CATEGORY_MARKER = {"mechanistic": "o", "statistical/ML": "o", "hybrid": "o", "ensemble": "D"}
# Revision (R4#7, editor: colour-blind-safe figures): FIG1_STYLE=cvd uses three Okabe-Ito colours that remain distinct
# under the common forms of colour-vision deficiency, and a different marker shape for each model class.
if os.environ.get('FIG1_STYLE', '') == 'cvd':
    CATEGORY_COLOR.update({"mechanistic": "#0072B2", "statistical/ML": "#F0E442", "hybrid": "#CC79A7"})
    CATEGORY_MARKER.update({"mechanistic": "o", "statistical/ML": "s", "hybrid": "^"})
# Short label for in-figure annotation
SHORT_LABEL = {
    "CEPH-Rtrend_fluH":  "CEPH-Rtrend",
    "PSI-PROF":          "PSI-PROF",
    "CU-ensemble":       "CU-ens",
    "CMU-TimeSeries":    "CMU-TS",
    "FluSight-baseline": "FS-baseline",
    "MIGHTE-Nsemble":    "MIGHTE-Nsemble",
    "SigSci-TSENS":      "SigSci-TSENS",
    "UM-DeepOutbreak":   "UM-DeepOutbreak",
    "UMass-flusion":     "UMass-flusion",
    "UVAFluX-Ensemble":  "UVAFluX-Ens",
    "FluSight-ensemble": "FluSight-ens",
    "FluSight-lop_norm": "FluSight-lop",
}

# Per-season UMAP random_state, chosen by a seed sweep that places
# FluSight-ensemble as centrally as possible among the model cloud
# (see find_umap_seeds.py).  42 = library default fallback.
SEASON_SEED = {
    "2023-24": 18,
    "2024-25": 54,
    "2025-26": 52,
}

ew_ticks = [0, 5, 10, 13, 18, 23, 28, 33]
ew_labels_map = {0: "EW40", 5: "EW45", 10: "EW50", 13: "EW1",
                 18: "EW6", 23: "EW11", 28: "EW16", 33: "EW21"}

SEASON_DATE_RANGES = {
    "2023-24": ("2023-10-01", "2024-06-01"),
    "2024-25": ("2024-10-01", "2025-06-01"),
    "2025-26": ("2025-10-01", "2026-06-01"),
}

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def flu_season_week_order(ew, n_first=52):
    """Position of a forecast week on the x axis: MMWR week 40 of the first year of the season is 0. `n_first` is the
    number of MMWR weeks of that year (52 or 53), so that a week 53 and the week 1 after it have positions of their own."""
    return ew - 40 if ew >= 40 else ew + n_first - 40


def assign_season(ref_date):
    y, m = ref_date.year, ref_date.month
    return f"{y}-{str(y+1)[-2:]}" if m >= 8 else f"{y-1}-{str(y)[-2:]}"


def epiweek_from_date(d):
    jan4 = d.replace(month=1, day=4)
    start = jan4 - timedelta(days=(jan4.weekday() + 1) % 7)
    diff = (d - start).days
    if diff < 0:
        return epiweek_from_date(d.replace(year=d.year - 1, month=12, day=28))
    return diff // 7 + 1


# -------------------------------------------------------------------
# Load data for left column (error trajectories)
# -------------------------------------------------------------------
df_new = pd.read_parquet(os.path.join(BASE, "data", "all_forecasts_with_errors.parquet"))
df_new["reference_date"] = pd.to_datetime(df_new["reference_date"])
df_new["season"] = df_new["reference_date"].apply(assign_season)
df_new["epiweek"] = df_new["reference_date"].apply(lambda x: epiweek_from_date(x.date()))

us_new = df_new[(df_new["location"] == "US") & (df_new["horizon"] == HORIZON)].copy()
if KEEP:
    us_new = us_new[us_new["model"].isin(KEEP)].copy()
# Number of MMWR weeks of the first year of every season (28 December always lies in the last MMWR week of its year):
# 2025 has 53, so that in 2025-26 the weeks after the turn of the year are one position further to the right.
SEASON_N_FIRST = {s: epiweek_from_date(pd.Timestamp(int(s[:4]), 12, 28).date()) for s in us_new["season"].unique()}
us_new["season_week"] = [flu_season_week_order(ew, SEASON_N_FIRST[s]) for ew, s in zip(us_new["epiweek"], us_new["season"])]

# Per-season normalization (relative error = error / mean target value of that season)
for season in us_new["season"].unique():
    mask = us_new["season"] == season
    scale = us_new.loc[mask, "target_value"].mean()
    if scale > 0:
        us_new.loc[mask, "rel_error"] = us_new.loc[mask, "error"] / scale

hosp_seasons = sorted(us_new["season"].unique())
hosp_seasons = [s for s in hosp_seasons if s in SEASON_DATE_RANGES]
n_seasons = len(hosp_seasons)

# -------------------------------------------------------------------
# Load data for right column (raw error matrix, for per-season UMAP)
# -------------------------------------------------------------------
err_mat = pd.read_csv(os.path.join(DATA_DIR, f"us_h{HORIZON}_raw_error.csv"), index_col=0)
if KEEP:
    err_mat = err_mat.loc[[m for m in err_mat.index if m in KEEP]]
err_dates = pd.to_datetime(err_mat.columns)
models_ordered = err_mat.index.tolist()


def per_season_pcoa(season_label):
    """Classical PCoA (metric MDS) on Euclidean distances between per-model
    forecast-error time series, plus a synthetic PERFECT (error=0) reference.
    Returns (emb, labels, pct), pct = % variance explained by PCo1, PCo2.
    PCoA preserves the original pairwise distances and gives interpretable
    variance fractions (unlike the earlier UMAP embedding)."""
    from scipy.spatial.distance import pdist, squareform
    s_start, s_end = SEASON_DATE_RANGES[season_label]
    col_mask = (err_dates >= s_start) & (err_dates < s_end)
    if col_mask.sum() < 3:
        return None, None, None

    sub_mat = err_mat.iloc[:, col_mask]
    zero_row = pd.DataFrame([[0.0] * sub_mat.shape[1]],
                            index=["PERFECT (error=0)"],
                            columns=sub_mat.columns)
    aug = pd.concat([sub_mat, zero_row])
    n_miss = int(np.isnan(sub_mat.values.astype(float)).sum())
    print(f"  {season_label} h{HORIZON}: {sub_mat.shape[0]} models x {sub_mat.shape[1]} weeks, missing (model, week) cells: {n_miss}")
    if os.environ.get('FIG1_PAIRWISE', '0') == '1':
        # Revision (R2#3, R4#6): weeks in which a model did not submit are excluded pairwise (mean squared difference
        # over the common weeks, rescaled to the season length) instead of being set to zero error.
        A = aug.values.astype(float)
        nA = A.shape[0]
        D2 = np.zeros((nA, nA))
        for i in range(nA):
            for j in range(i + 1, nA):
                ok = ~np.isnan(A[i]) & ~np.isnan(A[j])
                D2[i, j] = D2[j, i] = (np.mean((A[i, ok] - A[j, ok]) ** 2) * A.shape[1]) if ok.any() else 0.0
    else:
        X = SimpleImputer(strategy="constant", fill_value=0.0).fit_transform(aug.values)
        # Classical PCoA: double-center the squared Euclidean distance matrix.
        D2 = squareform(pdist(X, metric="euclidean")) ** 2
    n = D2.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    emb = vecs[:, :2] * np.sqrt(np.maximum(vals[:2], 0.0))
    pct = np.maximum(vals[:2], 0.0) / np.maximum(vals, 0.0).sum() * 100.0

    # Consistent orientation across seasons: place PERFECT at minimum PCo1.
    pidx = n - 1
    if emb[pidx, 0] > emb[:, 0].mean():
        emb[:, 0] = -emb[:, 0]
    return emb, aug.index.tolist(), pct


# -------------------------------------------------------------------
# Figure
# -------------------------------------------------------------------
fig, axes = plt.subplots(n_seasons, 2,
                         figsize=(10.5, 2.3 * n_seasons + 0.8),
                         gridspec_kw={"width_ratios": [1.15, 1.25]})
if n_seasons == 1:
    axes = np.array([axes])

fig.subplots_adjust(hspace=0.32, wspace=0.34,
                    left=0.06, right=0.97, top=0.88, bottom=0.08)

panel_letters = ["A", "B", "C", "D", "E", "F"]
sd_lines, sd_points = [], []  # source data of the left and of the right panels, written at the end of the script

for row_i, season in enumerate(hosp_seasons):
    # --- Left: error trajectory ---
    ax = axes[row_i, 0]
    sub = us_new[us_new["season"] == season]
    models_this = sub["model"].unique()

    gt_by_ew = sub.groupby("season_week")["target_value"].mean().sort_index()
    ax.fill_between(gt_by_ew.index, 0, gt_by_ew.values,
                    color=C_TRUTH, alpha=0.08, zorder=0)
    ax.plot(gt_by_ew.index, gt_by_ew.values, color=C_TRUTH,
            linewidth=1.5, zorder=1)
    lines = [("Ground truth", "", "weekly hospital admissions", gt_by_ew)]  # source data: every line of the panel
    ax.set_ylabel("Hosp. (weekly)", color=C_TRUTH, fontsize=11)
    ax.tick_params(axis="y", labelcolor=C_TRUTH)

    ax2 = ax.twinx()
    for m in models_this:
        sm = sub[sub["model"] == m]
        by_ew = sm.groupby("season_week")["rel_error"].mean().sort_index()
        ax2.plot(by_ew.index, by_ew.values, color=C_MODEL,
                 alpha=0.65, linewidth=0.85, zorder=2)
        lines.append(("Individual model error", m, "relative error", by_ew))
    avg_by_ew = sub.groupby("season_week")["rel_error"].mean().sort_index()
    ax2.plot(avg_by_ew.index, avg_by_ew.values, color=C_AVG,
             linewidth=2.0, zorder=4)
    lines.append(("Mean ensemble error", "", "relative error", avg_by_ew))
    ax2.axhline(0, color="gray", linewidth=0.3, linestyle="--", zorder=1)
    ax2.set_ylabel("Relative error", color=C_AVG, fontsize=11)
    ax2.tick_params(axis="y", labelcolor=C_AVG)

    shift = SEASON_N_FIRST[season] - 52  # the ticks after the turn of the year move with the weeks (see SEASON_N_FIRST)
    ax.set_xticks([t + shift if t >= 13 else t for t in ew_ticks])
    ax.set_xticklabels([ew_labels_map.get(t, "") for t in ew_ticks], fontsize=10)
    if row_i == n_seasons - 1:
        ax.set_xlabel("Epiweek (flu season order)")

    ax.set_title(f"Season {season}  (n={len(models_this)} models)",
                 fontweight="bold", fontsize=12, loc="left")

    ax.text(-0.16, 1.10, panel_letters[row_i],
            transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

    # Source data of the left panel: one row per point of every line, with the forecast week drawn at its position
    wk = sub.drop_duplicates("reference_date").sort_values("reference_date").set_index("season_week")
    assert wk.index.is_unique, "two forecast weeks share one position on the x axis"
    wk = pd.DataFrame({"reference_date": wk["reference_date"].dt.strftime("%Y-%m-%d"), "reference_epiweek": wk["epiweek"]})
    sd_lines.append(pd.concat([v.rename("value").reset_index().assign(series=s, model=m, unit=u) for s, m, u, v in lines])
                    .join(wk, on="season_week").assign(panel=panel_letters[row_i], season=season, horizon=HORIZON))

    # --- Right: per-season PCoA (Euclidean) with PERFECT ---
    ax_u = axes[row_i, 1]
    emb, labels, pct = per_season_pcoa(season)
    if emb is None:
        ax_u.text(0.5, 0.5, "Insufficient data",
                  ha="center", va="center", transform=ax_u.transAxes)
    else:
        n_real = len(labels) - 1
        # (model -> PERFECT connector lines removed per request)
        # Model dots colored by category; FluSight-ensemble emphasized
        for i in range(n_real):
            m_name = labels[i]
            cat = MODEL_CATEGORY.get(m_name, "statistical/ML")
            color = CATEGORY_COLOR[cat]
            if m_name == "FluSight-ensemble":
                ax_u.scatter(emb[i, 0], emb[i, 1], c=color, s=70,
                             marker="D", edgecolors="black",
                             linewidth=0.7, zorder=4)
            else:
                ax_u.scatter(emb[i, 0], emb[i, 1], c=color, s=34,
                             marker=CATEGORY_MARKER.get(cat, "o"), edgecolors="black",
                             linewidth=0.4, zorder=3)
        # PERFECT star drawn first so model labels can refer to its
        # position when choosing direction.
        ax_u.scatter(emb[n_real, 0], emb[n_real, 1], c=C_PERFECT,
                     s=95, marker="*", edgecolors="black",
                     linewidth=0.5, zorder=3.5)
        # Source data of the PCoA panel: the points drawn above (the models, then the error-free reference)
        sd_points.append(pd.DataFrame({
            "panel": panel_letters[row_i + n_seasons], "season": season, "horizon": HORIZON, "model": labels,
            "category": [MODEL_CATEGORY.get(m, "statistical/ML") for m in labels[:n_real]] + ["reference (error = 0)"],
            "pco1": emb[:, 0], "pco2": emb[:, 1],
            "pco1_variance_explained_pct": pct[0], "pco2_variance_explained_pct": pct[1]}))

        all_pts = emb
        # ----- Non-overlapping perimeter label placement -----
        # Sort the n_real points by polar angle around the cluster centroid,
        # then assign each label to an evenly-spaced angular slot on a ring
        # OUTSIDE every dot.  The ring radius is anchored to the maximum
        # dot-to-centroid distance so labels are guaranteed outside the
        # data cloud regardless of how tight the cluster is.
        cx = emb[:n_real, 0].mean()
        cy = emb[:n_real, 1].mean()
        max_rx = max(abs(emb[i, 0] - cx) for i in range(n_real)) or 1.0
        max_ry = max(abs(emb[i, 1] - cy) for i in range(n_real)) or 1.0
        rx = max(max_rx * 1.9, 0.7)
        ry = max(max_ry * 1.6, 0.6)
        # Set axes wide enough to include every point - including PERFECT,
        # which in PCoA can sit far from the model cloud - plus the label ring.
        xs = np.concatenate([emb[:, 0], [cx - 1.55 * rx, cx + 1.55 * rx]])
        ys = np.concatenate([emb[:, 1], [cy - 1.45 * ry, cy + 1.45 * ry]])
        padx = 0.06 * ((xs.max() - xs.min()) or 1.0)
        pady = 0.06 * ((ys.max() - ys.min()) or 1.0)
        ax_u.set_xlim(xs.min() - padx, xs.max() + padx)
        ax_u.set_ylim(ys.min() - pady, ys.max() + pady)

        angles_pts = np.array([
            np.arctan2(emb[i, 1] - cy, emb[i, 0] - cx) for i in range(n_real)
        ])
        order = np.argsort(angles_pts)
        n = n_real
        slot = 2 * np.pi / n
        # Evenly space N slots starting at the angle of the first sorted
        # point, preserving the natural left/right/top/bottom assignment.
        base_angles = angles_pts[order[0]] + np.linspace(0, 2 * np.pi, n,
                                                         endpoint=False)
        # Rotate the whole ring by <= half a slot so the gap between two label
        # slots straddles the PERFECT direction -> no model name lands on the star.
        perf_ang = np.arctan2(emb[n_real, 1] - cy, emb[n_real, 0] - cx)
        diffs = ((base_angles - perf_ang + np.pi) % (2 * np.pi)) - np.pi
        nearest = diffs[np.argmin(np.abs(diffs))]
        base_angles = base_angles + np.sign(nearest or 1.0) * (slot / 2 - abs(nearest))
        # Assign each sorted index its slot angle.
        slot_angle = np.empty(n)
        for k, idx in enumerate(order):
            slot_angle[idx] = base_angles[k]

        for i in range(n_real):
            m_name = labels[i]
            short = SHORT_LABEL.get(m_name, m_name)
            fw = "bold" if m_name == "FluSight-ensemble" else "normal"
            fs = 6.6 if m_name == "FluSight-ensemble" else 5.8
            a = slot_angle[i]
            lx = cx + rx * np.cos(a)
            ly = cy + ry * np.sin(a)
            # Anchor labels so the text grows away from the cluster.
            cos_a, sin_a = np.cos(a), np.sin(a)
            if cos_a > 0.30:
                ha = "left"
            elif cos_a < -0.30:
                ha = "right"
            else:
                ha = "center"
            if sin_a > 0.30:
                va = "bottom"
            elif sin_a < -0.30:
                va = "top"
            else:
                va = "center"
            ax_u.plot([emb[i, 0], lx], [emb[i, 1], ly],
                      "-", color="#888888", linewidth=0.35,
                      alpha=0.8, zorder=4)
            ax_u.text(lx, ly, short, fontsize=fs, fontweight=fw,
                      ha=ha, va=va, color="#1a1a1a", zorder=6)

        # PCoA axes carry interpretable variance fractions.
        ax_u.set_xlabel(f"PCo1 ({pct[0]:.0f}%)", fontsize=9)
        ax_u.set_ylabel(f"PCo2 ({pct[1]:.0f}%)", fontsize=9)
        ax_u.tick_params(labelsize=10)

    ax_u.set_title(f"Season {season}",
                   fontweight="bold", fontsize=12, loc="left")
    # Panel letter placed at the UMAP panel's own top-left corner; using
    # a near-zero negative offset prevents collision with the left
    # panel's right-axis tick labels.
    ax_u.text(-0.06, 1.18, panel_letters[row_i + n_seasons],
              transform=ax_u.transAxes,
              fontsize=14, fontweight="bold", va="top", ha="left")

# Shared legend at the top - split into two rows for readability
legend_left = [
    Line2D([0], [0], color=C_TRUTH, linewidth=1.5, label="Ground truth"),
    Line2D([0], [0], color=C_AVG, linewidth=2.0, label="Mean ensemble error"),
    Line2D([0], [0], color=C_MODEL, linewidth=0.7, alpha=0.6,
           label="Individual model errors"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=C_PERFECT,
           markeredgecolor="black", markersize=12, label="Perfect (error=0)"),
]
legend_right = [
    Line2D([0], [0], marker=CATEGORY_MARKER["mechanistic"], color="w",
           markerfacecolor=CATEGORY_COLOR["mechanistic"],
           markeredgecolor="black", markersize=7, label="Mechanistic"),
    Line2D([0], [0], marker=CATEGORY_MARKER["statistical/ML"], color="w",
           markerfacecolor=CATEGORY_COLOR["statistical/ML"],
           markeredgecolor="black", markersize=7, label="Statistical / ML"),
    Line2D([0], [0], marker=CATEGORY_MARKER["hybrid"], color="w",
           markerfacecolor=CATEGORY_COLOR["hybrid"],
           markeredgecolor="black", markersize=7, label="Hybrid"),
    Line2D([0], [0], marker="D", color="w",
           markerfacecolor=CATEGORY_COLOR["ensemble"],
           markeredgecolor="black", markersize=8,
           label="FluSight ensemble (official)"),
]
if KEEP:  # nine-team variant: no hub ensemble in the panels
    legend_right = legend_right[:-1]
fig.legend(handles=legend_left + legend_right, fontsize=8.5,
           loc="lower center", ncol=4,
           bbox_to_anchor=(0.5, 0.93), framealpha=0.9, columnspacing=1.0,
           handletextpad=0.4)

_suffix = ('' if HORIZON == 0 else f'_h{HORIZON}') + ('_team9' if KEEP else '') + ('_cvd' if os.environ.get('FIG1_STYLE', '') == 'cvd' else '')
out_png = os.path.join(OUT_DIR, f"paper_fig1_combined{_suffix}.png")
out_pdf = os.path.join(OUT_DIR, f"paper_fig1_combined{_suffix}.pdf")
fig.savefig(out_png, dpi=300)
fig.savefig(out_pdf)
print(f"Saved {out_png}")
print(f"Saved {out_pdf}")
plt.close(fig)

# Source data of the panels (written only when STS_SOURCE_DATA=1, see _source_data.py)
dump(out_png, "a-c", sd_lines, "A-C",
     "Left panels, one season each. Ground truth (left axis): national weekly hospital admissions of the target week. "
     "Errors (right axis): forecast median minus observed, divided by the season mean of the observed values, for each "
     "model and as the mean over the models.")
dump(out_png, "d-f", sd_points, "D-F",
     "Right panels, one season each: principal coordinates analysis (PCoA) of the weekly national forecast errors of "
     "the models (forecast median minus observed, in hospital admissions), with an error-free forecast as reference.")
