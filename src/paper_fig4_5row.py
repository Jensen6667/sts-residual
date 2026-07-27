# -*- coding: utf-8 -*-
"""
Paper Figure 4 (4-row layout) - original 3-row paper figure + 1 new ILI-maps row.

Row 1 (A-D) : 4 US maps of hospi WIS improvement vs CDC FluSight-ensemble,
              one panel per horizon (h=0..3).  [EXACT COPY of original Row 1]
Row 2 (E)   : Hospi state-level MAE improvement vs CDC FluSight-ensemble
              (state x horizon heatmap, sorted by mean improvement).
              [EXACT COPY of original Row 2]
Row 3 (F-I) : NEW - ILI MAE-improvement choropleths x 4 horizons, each state
              coloured by its HHS region's improvement value at that horizon.
Row 4 (J-L) : ILI HHS-region heatmap + hospi phase bars + ILI phase bars,
              sharing a single legend below.  [EXACT COPY of original Row 3]

Phase classification (4 categories):
  - peak    : y_t >= 0.85 * max(y over season)
  - increase: (y_t - y_{t-1}) / max(y_t, 1) > +5%
  - decrease: (y_t - y_{t-1}) / max(y_t, 1) < -5%
  - stable  : otherwise
"""
import os, warnings, numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
import geopandas as gpd

warnings.filterwarnings("ignore")

BASE = os.path.dirname(__file__)
OUT_DIR = os.path.join(BASE, "report")

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

VMIN, VCENTER, VMAX = -20.0, 0.0, 40.0
# Xiaohongshu diverging palette: coral (worse) -> pale -> teal (better). Was RdYlGn.
CMAP = mcolors.LinearSegmentedColormap.from_list(
    'xhs_div', ['#ED8D5A', '#F0B68B', '#F4EEE2', '#9BCDD6', '#4198AC'])

FIPS_TO_ABBR = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO",
    "09": "CT", "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI",
    "16": "ID", "17": "IL", "18": "IN", "19": "IA", "20": "KS", "21": "KY",
    "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "27": "MN",
    "28": "MS", "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND", "39": "OH",
    "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA",
    "54": "WV", "55": "WI", "56": "WY",
}

# Standard CDC HHS region -> states (postal abbr).  Used for the new ILI maps.
HHS_REGION_STATES = {
    1:  ["CT", "ME", "MA", "NH", "RI", "VT"],
    2:  ["NJ", "NY"],
    3:  ["DE", "DC", "MD", "PA", "VA", "WV"],
    4:  ["AL", "FL", "GA", "KY", "MS", "NC", "SC", "TN"],
    5:  ["IL", "IN", "MI", "MN", "OH", "WI"],
    6:  ["AR", "LA", "NM", "OK", "TX"],
    7:  ["IA", "KS", "MO", "NE"],
    8:  ["CO", "MT", "ND", "SD", "UT", "WY"],
    9:  ["AZ", "CA", "HI", "NV"],
    10: ["AK", "ID", "OR", "WA"],
}
STATE_TO_HHS = {st: r for r, sts in HHS_REGION_STATES.items() for st in sts}

# -------------------------------------------------------------------------
# 1. Hospi per-row data: corrected median + FluSight-ens median + target.
#    Source: pop-S 3-way blend results + FluSight-ensemble q0.5.
# -------------------------------------------------------------------------
hosp_blend = pd.read_csv(os.path.join(BASE, "correction", "blend_3way_results_honest.csv"))
hosp_blend["reference_date"] = pd.to_datetime(hosp_blend["reference_date"])
hosp_blend["location"] = hosp_blend["location"].astype(str).str.zfill(2)
hosp_blend["corrected_median"] = (hosp_blend["ensemble_mean"]
                                  + hosp_blend["blend_correction"]).clip(lower=0)

pmq = pd.read_parquet(os.path.join(BASE, "data", "per_model_quantiles.parquet"))
fse = pmq[pmq["model"] == "FluSight-ensemble"][
    ["reference_date", "horizon", "location", "q0.5"]].copy()
fse["reference_date"] = pd.to_datetime(fse["reference_date"])
fse["location"] = fse["location"].astype(str).str.zfill(2)
fse = fse.rename(columns={"q0.5": "fse_median"})

hosp = hosp_blend.merge(fse, on=["reference_date", "horizon", "location"], how="inner")
hosp["mae_corr"] = (hosp["corrected_median"] - hosp["target_value"]).abs()
hosp["mae_fse"]  = (hosp["fse_median"]       - hosp["target_value"]).abs()

# -------------------------------------------------------------------------
# 2. Hospi WIS-vs-FluSight-ens per state (for maps a-d).
# -------------------------------------------------------------------------
hosp_wis = pd.read_csv(os.path.join(BASE, "correction",
                       "RESULT_hospi_corrected_vs_flusight_ens.csv"))
hosp_wis = hosp_wis[~hosp_wis["location"].isin(["US", "72"])]
hosp_wis["location"] = hosp_wis["location"].astype(str).str.zfill(2)
hosp_state_wis = (hosp_wis.groupby(["location", "horizon"])
                  .apply(lambda d: pd.Series({
                      "wis_corr": d["wis_corr"].mean(),
                      "wis_fse":  d["wis_fse"].mean(),
                  }))
                  .reset_index())
hosp_state_wis["imp%"] = (1 - hosp_state_wis["wis_corr"] /
                              hosp_state_wis["wis_fse"]) * 100

# -------------------------------------------------------------------------
# 3. Hospi state-level MAE improvement vs FluSight-ens (for heatmap e).
# -------------------------------------------------------------------------
hosp_states_only = hosp[~hosp["location"].isin(["US", "72"])]
hosp_mae_state = (hosp_states_only.groupby(["location", "horizon"])
                  .apply(lambda d: pd.Series({
                      "mae_corr": d["mae_corr"].mean(),
                      "mae_fse":  d["mae_fse"].mean(),
                  }))
                  .reset_index())
hosp_mae_state["imp%"] = (1 - hosp_mae_state["mae_corr"] /
                               hosp_mae_state["mae_fse"]) * 100
hosp_pv = hosp_mae_state.pivot(index="location", columns="horizon",
                               values="imp%").reindex(columns=[0, 1, 2, 3])
hosp_pv.index = [FIPS_TO_ABBR.get(str(x).zfill(2), str(x)) for x in hosp_pv.index]
hosp_pv = hosp_pv.assign(_m=hosp_pv.mean(axis=1)) \
                 .sort_values("_m", ascending=False).drop(columns="_m")
hosp_T = hosp_pv.T

# -------------------------------------------------------------------------
# 4. ILI per-row data: corrected CW median + CW median + target.
# -------------------------------------------------------------------------
ili_blend = pd.read_csv(os.path.join(BASE, "old_flusight", "blend_3way_honest.csv"))
cw_q = pd.read_parquet(os.path.join(BASE, "old_flusight",
                                    "cdc_cw_quantiles.parquet"))
if "blend_correction" in cw_q.columns:
    cw_q = cw_q.drop(columns=["blend_correction"])
cw_q = cw_q[["season", "model_week", "location", "horizon", "q0.5",
             "target_value"]].rename(columns={"q0.5": "cw_median",
                                              "target_value": "target_value_cw"})

ili_mk = ["season", "model_week", "location", "horizon"]
ili = ili_blend.merge(cw_q, on=ili_mk, how="inner")
ili["corrected_cw_median"] = (ili["cw_median"]
                              + ili["blend_correction"]).clip(lower=0)
if "target_value" not in ili.columns:
    ili["target_value"] = ili["target_value_cw"]
ili["mae_cw"]   = (ili["cw_median"]            - ili["target_value"]).abs()
ili["mae_corr"] = (ili["corrected_cw_median"]  - ili["target_value"]).abs()

# -------------------------------------------------------------------------
# 5. ILI region-level MAE imp vs CW (for heatmap J + new maps F-I).
# -------------------------------------------------------------------------
ili_no_us = ili[ili["location"] != "US National"]
ili_mae = (ili_no_us.groupby(["location", "horizon"])
           .apply(lambda d: pd.Series({
               "mae_corr": d["mae_corr"].mean(),
               "mae_cw":   d["mae_cw"].mean(),
           }))
           .reset_index())
ili_mae["imp%"] = (1 - ili_mae["mae_corr"] / ili_mae["mae_cw"]) * 100
ili_pv = ili_mae.pivot(index="location", columns="horizon",
                       values="imp%").reindex(columns=[0, 1, 2, 3])

def clean_region(s):
    s = str(s).strip()
    return ("R" + s.split()[-1]) if s.lower().startswith("hhs region") else s

ili_pv.index = [clean_region(r) for r in ili_pv.index]
ili_pv = ili_pv.assign(_m=ili_pv.mean(axis=1)) \
               .sort_values("_m", ascending=False).drop(columns="_m")
ili_T = ili_pv.T

# --- ILI per-region WIS improvement (for the F-I choropleths; matches the
#     hospi A-D WIS maps). Shift the full CW quantile vector by the blend
#     correction, clip>=0, monotonise, then score WIS vs the CW benchmark. ---
_QL = np.array([0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4,
                0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9,
                0.95, 0.975, 0.99])
_QC = [f"q{q}" for q in _QL]
_MED = 11
_PAIRS = [(i, 22 - i) for i in range(11)]


def _wis(Q, y):
    w = 0.5 * np.abs(Q[:, _MED] - y)
    for i, j in _PAIRS:
        a = 2 * _QL[i]
        lo, hi = Q[:, i], Q[:, j]
        w = w + (a / 2) * ((hi - lo) + (2 / a) * np.maximum(0, lo - y)
                           + (2 / a) * np.maximum(0, y - hi))
    return w / (len(_PAIRS) + 0.5)


_cwf = pd.read_parquet(os.path.join(BASE, "old_flusight",
                                    "cdc_cw_quantiles.parquet"))
_cwf = _cwf[ili_mk + _QC].drop_duplicates(ili_mk)
_iw = ili_blend.merge(_cwf, on=ili_mk, how="inner")
_Qo = _iw[_QC].values.astype(float)
_Qc = np.maximum.accumulate(
    np.clip(_Qo + _iw["blend_correction"].values[:, None], 0, None), axis=1)
_y = _iw["target_value"].values.astype(float)
_iw["wis_cw"] = _wis(_Qo, _y)
_iw["wis_corr"] = _wis(_Qc, _y)
_iwn = _iw[_iw["location"] != "US National"]
ili_wis = (_iwn.groupby(["location", "horizon"])
           .apply(lambda d: 100 * (1 - d["wis_corr"].sum() / d["wis_cw"].sum()))
           .reset_index(name="imp%"))
ili_wis_pv = ili_wis.pivot(index="location", columns="horizon",
                           values="imp%").reindex(columns=[0, 1, 2, 3])
ili_wis_pv.index = [clean_region(r) for r in ili_wis_pv.index]

# Per-horizon region -> imp% lookup for the F-I choropleths (WIS).
ili_region_imp = {}
for h in [0, 1, 2, 3]:
    if h not in ili_wis_pv.columns:
        ili_region_imp[h] = {}
        continue
    s = ili_wis_pv[h]
    d = {}
    for label, val in s.items():
        if isinstance(label, str) and label.startswith("R"):
            try:
                d[int(label[1:])] = val
            except ValueError:
                pass
    ili_region_imp[h] = d

# -------------------------------------------------------------------------
# 6. Phase classification (4 categories)
# -------------------------------------------------------------------------
PHASE_ORDER = ["stable", "increase", "peak", "decrease"]
PHASE_COLORS = {
    "stable":   "#888888",   # gray (neutral)
    "increase": "#4198AC",   # blue (cool, rising)
    "peak":     "#DBCB92",   # sand
    "decrease": "#ED8D5A",   # coral (warm, falling)
}

def classify_phase(g, target_col="target_value"):
    sort_col = "reference_date" if "reference_date" in g.columns else "model_week"
    g = g.sort_values(sort_col).copy()
    target = g[target_col].values
    n = len(target)
    peak_thresh = np.nanmax(target) * 0.85
    phases = []
    for i in range(n):
        if i == 0:
            diff = target[min(i + 1, n - 1)] - target[i]
        else:
            diff = target[i] - target[i - 1]
        rel = abs(diff) / max(target[i], 1)
        if target[i] >= peak_thresh:
            phases.append("peak")
        elif diff > 0 and rel > 0.05:
            phases.append("increase")
        elif diff < 0 and rel > 0.05:
            phases.append("decrease")
        else:
            phases.append("stable")
    g["phase"] = phases
    return g

def build_phase_records_unified(df, ae_corr_col, ae_base_col, target_col):
    """Returns DataFrame with [horizon, phase, ae_corr, ae_base]."""
    out = []
    for (loc, season, h), grp in df.groupby(["location", "season", "horizon"]):
        if len(grp) < 5:
            continue
        grp = classify_phase(grp, target_col)
        for _, r in grp.iterrows():
            out.append({"horizon": h, "phase": r["phase"],
                        "ae_corr": r[ae_corr_col],
                        "ae_base": r[ae_base_col]})
    return pd.DataFrame(out)

def phase_imp_table(df_phase):
    rows = []
    for h in range(4):
        for ph in PHASE_ORDER:
            sub = df_phase[(df_phase["horizon"] == h) & (df_phase["phase"] == ph)]
            if len(sub) and sub["ae_base"].sum() > 0:
                imp = (1 - sub["ae_corr"].sum() / sub["ae_base"].sum()) * 100
            else:
                imp = 0.0
            rows.append({"horizon": h, "phase": ph, "imp": imp})
    return pd.DataFrame(rows)

hosp_phase = build_phase_records_unified(hosp, "mae_corr", "mae_fse",
                                         "target_value")
ili_phase  = build_phase_records_unified(ili,  "mae_corr", "mae_cw",
                                         "target_value")

# -------------------------------------------------------------------------
# 7. US states shapefile (AK/HI shifted into a CONUS inset)
# -------------------------------------------------------------------------
SHAPEFILE_URL = "https://www2.census.gov/geo/tiger/GENZ2021/shp/cb_2021_us_state_20m.zip"
us_states = gpd.read_file(SHAPEFILE_URL)
EXCLUDE_FP = {"60", "66", "69", "72", "78"}
us_states = us_states[~us_states["STATEFP"].isin(EXCLUDE_FP)].copy()

def shift_ak_hi(gdf):
    from shapely.affinity import translate, scale
    from shapely.ops import transform as shp_transform
    gdf = gdf.copy()

    ak_mask = gdf["STUSPS"] == "AK"
    ak_geom = gdf.loc[ak_mask, "geometry"].values[0]

    def _unwrap(x, y, z=None):
        x = np.asarray(x, dtype=float)
        return (np.where(x > 0, x - 360.0, x), np.asarray(y, dtype=float))

    ak_geom = shp_transform(_unwrap, ak_geom)
    ak_geom = scale(ak_geom, xfact=0.35, yfact=0.35, origin="center")
    c = ak_geom.centroid
    ak_geom = translate(ak_geom, xoff=(-119.0 - c.x), yoff=(27.0 - c.y))
    gdf.loc[ak_mask, "geometry"] = ak_geom

    hi_mask = gdf["STUSPS"] == "HI"
    hi_geom = gdf.loc[hi_mask, "geometry"].values[0]
    hi_geom = translate(hi_geom, xoff=52, yoff=5)
    gdf.loc[hi_mask, "geometry"] = hi_geom
    return gdf

us_map = shift_ak_hi(us_states)

# Pre-attach HHS region id to each state for Row 3 fills.
us_map_hhs = us_map.copy()
us_map_hhs["hhs_region"] = us_map_hhs["STUSPS"].map(STATE_TO_HHS)

# -------------------------------------------------------------------------
# 8. Figure - original 3 rows + 1 new ILI-maps row inserted between E and f-h.
# -------------------------------------------------------------------------
# Same width as the original (12.0).  Height = original 10.0 + ~2.0 for the
# extra map row.
FIG_W, FIG_H = 12.0, 10.7
fig = plt.figure(figsize=(FIG_W, FIG_H))

# Four independent GridSpecs.  Row 4 (J-K-L) shrunk to match Row 2 (E)
# height per user request - original tall bottom row removed.
_LR = dict(left=0.03, right=0.985)
gs_top = gridspec.GridSpec(1, 4, figure=fig, top=0.963, bottom=0.790,
                           wspace=0.015, **_LR)                     # A B C D
gs_mid = gridspec.GridSpec(1, 1, figure=fig, top=0.739, bottom=0.566,
                           **_LR)                                    # E
gs_mid2 = gridspec.GridSpec(1, 4, figure=fig, top=0.505, bottom=0.332,
                            wspace=0.015, **_LR)                    # F G H I
gs_bot = gridspec.GridSpec(1, 3, figure=fig, top=0.281, bottom=0.108,
                           width_ratios=[1.1, 1.0, 1.0],
                           wspace=0.32, **_LR)                       # J K L

norm = mcolors.TwoSlopeNorm(vmin=VMIN, vcenter=VCENTER, vmax=VMAX)

# -- Row 1: 4 US maps (hospi WIS imp vs FluSight-ens) - EXACT COPY --------
map_axes = []
row1_letters = ["A", "B", "C", "D"]
for h in range(4):
    ax = fig.add_subplot(gs_top[0, h])
    map_axes.append(ax)
    state_h = hosp_state_wis[hosp_state_wis["horizon"] == h] \
                .set_index("location")["imp%"]
    gdf = us_map.copy()
    gdf = gdf.merge(state_h.rename("imp"), left_on="STATEFP",
                    right_index=True, how="left")
    gdf.plot(column="imp", cmap=CMAP, norm=norm,
             edgecolor="0.4", linewidth=0.3, ax=ax,
             missing_kwds={"color": "0.92", "edgecolor": "0.6",
                           "linewidth": 0.2})
    ax.set_xlim(-130, -64)
    ax.set_ylim(22, 52)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"$h={h}$", fontsize=11, fontweight="bold", pad=2)
    ax.text(0.02, 1.10, row1_letters[h], transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

# Per-row horizontal colorbar for Row 1 (matches original).
top_pos       = map_axes[0].get_position()
top_pos_right = map_axes[-1].get_position()
cax = fig.add_axes([top_pos.x0 + 0.20, top_pos.y0 - 0.008,
                    (top_pos_right.x1 - top_pos.x0) - 0.40, 0.008])
sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="both")
cbar.set_label("Hospitalization WIS improvement vs FluSight-ensemble (%)",
               fontsize=11, fontweight="bold")
cbar.ax.tick_params(labelsize=8)
cbar.set_ticks([-20, -10, 0, 10, 20, 30, 40])

# -- Row 2: hospi state heatmap (MAE imp vs FluSight-ens) - EXACT COPY ---
ax_top = fig.add_subplot(gs_mid[0, 0])
mat = hosp_T.values
n_rows, n_cols = mat.shape
im_top = ax_top.imshow(mat, aspect="auto", cmap=CMAP, norm=norm,
                       interpolation="nearest")
ax_top.set_yticks(range(n_rows))
ax_top.set_yticklabels([f"h={h}" for h in hosp_T.index], fontsize=11)
ax_top.set_xticks(range(n_cols))
ax_top.set_xticklabels(hosp_T.columns, fontsize=8.5, rotation=0)
ax_top.set_ylabel("Forecast horizon", fontsize=11)
ax_top.set_xlabel("Hospitalization - MAE improvement vs FluSight-ensemble",
                  fontsize=11, fontweight="bold", labelpad=8)
ax_top.tick_params(length=0, pad=2)
ax_top.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
ax_top.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
ax_top.grid(which="minor", color="white", linewidth=0.5)
ax_top.tick_params(which="minor", length=0)
cbar_top = fig.colorbar(im_top, ax=ax_top, fraction=0.012, pad=0.005,
                        extend="both")
cbar_top.set_label("MAE improvement (%)", fontsize=9)
cbar_top.ax.tick_params(labelsize=8)
cbar_top.set_ticks([-20, -10, 0, 10, 20, 30, 40])
ax_top.text(-0.025, 1.18, "E", transform=ax_top.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

# -- Row 3 (NEW): 4 US maps - ILI MAE imp vs CW, by HHS region -----------
row3_letters = ["F", "G", "H", "I"]
row3_axes = []
for h in range(4):
    ax = fig.add_subplot(gs_mid2[0, h])
    row3_axes.append(ax)
    imp_lookup = ili_region_imp.get(h, {})
    gdf = us_map_hhs.copy()
    gdf["imp"] = gdf["hhs_region"].map(imp_lookup)
    gdf.plot(column="imp", cmap=CMAP, norm=norm,
             edgecolor="0.4", linewidth=0.3, ax=ax,
             missing_kwds={"color": "0.92", "edgecolor": "0.6",
                           "linewidth": 0.2})
    ax.set_xlim(-130, -64)
    ax.set_ylim(22, 52)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"$h={h}$", fontsize=11, fontweight="bold", pad=2)
    ax.text(0.02, 1.10, row3_letters[h], transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

# Per-row horizontal colorbar for Row 3 (same style as Row 1).
r3_pos       = row3_axes[0].get_position()
r3_pos_right = row3_axes[-1].get_position()
cax3 = fig.add_axes([r3_pos.x0 + 0.20, r3_pos.y0 - 0.008,
                     (r3_pos_right.x1 - r3_pos.x0) - 0.40, 0.008])
sm3 = plt.cm.ScalarMappable(cmap=CMAP, norm=norm)
sm3.set_array([])
cbar3 = fig.colorbar(sm3, cax=cax3, orientation="horizontal", extend="both")
cbar3.set_label("ILI WIS improvement vs CW ensemble (%)",
                fontsize=11, fontweight="bold")
cbar3.ax.tick_params(labelsize=8)
cbar3.set_ticks([-20, -10, 0, 10, 20, 30, 40])

# -- Row 4 left: ILI heatmap (MAE imp vs CW) - EXACT COPY of original f --
ax_ili = fig.add_subplot(gs_bot[0, 0])
mat_i = ili_T.values
n_ri, n_ci = mat_i.shape
im_ili = ax_ili.imshow(mat_i, aspect="auto", cmap=CMAP, norm=norm,
                       interpolation="nearest")
ax_ili.set_yticks(range(n_ri))
ax_ili.set_yticklabels([f"h={h}" for h in ili_T.index], fontsize=10)
ax_ili.set_xticks(range(n_ci))
ax_ili.set_xticklabels(ili_T.columns, fontsize=10, rotation=0)
ax_ili.set_ylabel("Forecast horizon", fontsize=11)
ax_ili.set_xlabel("HHS region (sorted)", fontsize=11)
ax_ili.set_title("ILI - MAE improvement vs CW ensemble", fontsize=11,
                 fontweight="bold")
ax_ili.tick_params(length=0, pad=2)
ax_ili.set_xticks(np.arange(-0.5, n_ci, 1), minor=True)
ax_ili.set_yticks(np.arange(-0.5, n_ri, 1), minor=True)
ax_ili.grid(which="minor", color="white", linewidth=0.6)
ax_ili.tick_params(which="minor", length=0)
cbar_ili = fig.colorbar(im_ili, ax=ax_ili, fraction=0.04, pad=0.02,
                        extend="both")
cbar_ili.ax.tick_params(labelsize=9)
cbar_ili.set_ticks([-20, 0, 20, 40])
ax_ili.text(-0.12, 1.12, "J", transform=ax_ili.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

# -- Row 4 middle/right: phase bars - EXACT COPY of original g, h -------
def draw_phase_bars(ax, df_phase, title, panel_letter):
    pdf = phase_imp_table(df_phase)
    x = np.arange(4)
    width = 0.20
    for i, ph in enumerate(PHASE_ORDER):
        vals = pdf[pdf["phase"] == ph]["imp"].values
        ax.bar(x + (i - 1.5) * width, vals, width * 0.95,
               color=PHASE_COLORS[ph], edgecolor="white", linewidth=0.3,
               label=ph)
    ax.set_xticks(x)
    ax.set_xticklabels([f"h={h}" for h in range(4)], fontsize=10)
    ax.set_ylabel("MAE improvement (%)", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=9)
    ax.text(-0.16, 1.12, panel_letter, transform=ax.transAxes,
            fontsize=14, fontweight="bold", va="top", ha="left")

ax_h = fig.add_subplot(gs_bot[0, 1])
draw_phase_bars(ax_h, hosp_phase,
                "Hospitalization - MAE improvement by phase", "K")
ax_i = fig.add_subplot(gs_bot[0, 2])
draw_phase_bars(ax_i, ili_phase,
                "ILI - MAE improvement by phase", "L")

legend_handles = [Line2D([0], [0], marker="s", color="w",
                          markerfacecolor=PHASE_COLORS[ph],
                          markeredgecolor="white", markersize=12,
                          label=ph.capitalize())
                  for ph in PHASE_ORDER]
fig.legend(handles=legend_handles, loc="lower center", ncol=4,
           fontsize=10, frameon=False,
           bbox_to_anchor=(0.66, 0.060),
           handlelength=1.5, columnspacing=1.8)

# -- Save -----------------------------------------------------------------
os.makedirs(OUT_DIR, exist_ok=True)
out_png = os.path.join(OUT_DIR, "paper_fig4_5row.png")
out_pdf = os.path.join(OUT_DIR, "paper_fig4_5row.pdf")
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)
print(f"Saved {out_png}")
print(f"Saved {out_pdf}")
print(f"figsize = ({FIG_W}, {FIG_H})")

# Phase numbers for paper text
print("\n=== Hospi MAE imp vs FluSight-ens by phase ===")
print(phase_imp_table(hosp_phase).pivot(
    index="phase", columns="horizon", values="imp").reindex(PHASE_ORDER).round(1))
print("\n=== ILI MAE imp vs CW by phase ===")
print(phase_imp_table(ili_phase).pivot(
    index="phase", columns="horizon", values="imp").reindex(PHASE_ORDER).round(1))
