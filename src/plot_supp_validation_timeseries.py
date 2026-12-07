"""
src/plot_supp_validation_timeseries.py

Two supplementary figures, same styling as the performance-evaluation figure (src/plot_performance_figure_v2.py:
Science Advances 2-column width, 8 pt text, 6 pt minimum, no minor ticks).

  fig_S_wgms_test_glaciers   One panel per WGMS reference/benchmark testing glacier: the 24 glaciers of panel D of the
                             performance figure (>= MIN_N testing glacier-years; Parlung No. 94 and Pokalde have 3-4 and
                             are left out). WGMS in situ annual balance vs. ensemble mean +- 2 sigma, full record
                             1940-2025; text: testing-year metrics (years < 2000 or > 2019), identical to panel D
                             (asserted against performance_evaluation_v2_glacier_key.csv).
  fig_S_regional_mwe         One panel per RGI region: regional annual mass balance (m w.e./yr) of the ensemble
                             (mean +- 2 sigma), Dussaillant et al. (+- 2 sigma), OGGM (area-weighted mean of the
                             per-glacier pretraining targets) and GLaMBIE (combined estimate +- 2 sigma, 2000-2023),
                             with the number of glaciers measured in situ each year as grey bars on a right-hand axis.

Year labels of GLaMBIE: ceil(end_date) - 1, i.e. floor(end_date) for the hydrological-year regions (x.75 / x.25 end
dates, as in fine-tuning) and the start year for r16's calendar years (integer end dates; see the r16 GLaMBIE fix).
OGGM targets are mm w.e./yr and are divided by 1000; glacier areas are the RGI areas of main_features_r{NN}.csv. The
OGGM regional series is cached in outputs/fig_paper/supp_oggm_regional_mwe.csv (delete it to recompute).

Usage:
    python src/plot_supp_validation_timeseries.py --output_dir outputs/fig_paper
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.plot_performance_figure import (  # noqa: E402  (also applies its rcParams)
    WGMS_DIR, DUSS_DIR, PER_GLA_DIR, PALETTE, C_MODEL, C_OBS, C_WINDOW, C_INK, C_INK2, _f, _model_band,
    _data_range,
)
from src.plot_performance_figure_v2 import (  # noqa: E402
    FT_FIRST, FT_LAST, MIN_N, C_COUNT, C_COUNT_AX, _wgms_glacier_metrics,
)
from src.test_regional_duss import load_glacier_counts  # noqa: E402

DATA_DIR = Path("data_for_model")
ENS_DIR = Path("outputs/ensemble_pretrain_year")
X0, X1 = 1940, 2025
C_OGGM = PALETTE[2]          # green
C_GLAMBIE = PALETTE[6]       # violet
UNIT = "m w.e. yr$^{-1}$"
REGION_NAMES = {
    1: "Alaska", 2: "Western Canada & US", 3: "Arctic Canada North", 4: "Arctic Canada South",
    5: "Greenland periphery", 6: "Iceland", 7: "Svalbard & Jan Mayen", 8: "Scandinavia", 9: "Russian Arctic",
    10: "North Asia", 11: "Central Europe", 12: "Caucasus & Mid. East", 13: "Central Asia",
    14: "South Asia West", 15: "South Asia East", 16: "Low Latitudes", 17: "Southern Andes", 18: "New Zealand",
    19: "Antarctic & Subantarctic",
}
GLACIER_TITLE = {  # WGMS names (upper case) -> title case with diacritics
    "PEYTO": "Peyto", "PLACE": "Place", "SOUTH CASCADE": "South Cascade", "HOFSJÖKULL N": "Hofsjökull N",
    "HOFSJÖKULL SW": "Hofsjökull SW", "AUSTRE BROEGGERBREEN": "Austre Brøggerbreen",
    "MIDTRE LOVÉNBREEN": "Midtre Lovénbreen", "HELLSTUGUBREEN": "Hellstugubreen",
    "LANGFJORDJOEKELEN": "Langfjordjøkelen", "MARMAGLACIÄREN": "Mårmaglaciären",
    "RABOTS GLACIÄR": "Rabots glaciär", "REMBESDALSKAAKA": "Rembesdalskåka", "STORGLACIÄREN": "Storglaciären",
    "ALLALIN": "Allalin", "BASÒDINO": "Basòdino", "CIARDONEY": "Ciardoney", "MALADETA": "Maladeta",
    "PASTERZE": "Pasterze", "SAINT SORLIN": "Saint-Sorlin", "SILVRETTA": "Silvretta",
    "VERNAGTFERNER": "Vernagtferner", "WURTENKEES": "Wurtenkees", "ABRAMOV": "Abramov",
    "KARA-BATKAK": "Kara-Batkak",
}

H_MODEL = (mpatches.Patch(facecolor=C_MODEL, alpha=0.22, lw=0), Line2D([], [], color=C_MODEL, lw=1.0))
H_WINDOW = mpatches.Patch(facecolor=C_WINDOW, lw=0)


def _window(ax) -> None:
    ax.axvspan(FT_FIRST - 0.5, FT_LAST + 0.5, color=C_WINDOW, lw=0, zorder=0)


def _zero(ax) -> None:
    ax.axhline(0, color=C_INK2, lw=0.4, ls=(0, (3, 2)), zorder=1)


def _finish_x(axes) -> None:
    for ax in axes.flat:
        ax.set_xlim(X0 - 1, X1 + 1)
        ax.set_xticks([1940, 1980, 2020])


def _yticks(ax, lo: float, hi: float) -> None:
    """At most ~4 ticks, none in the headroom reserved for the panel text."""
    t = MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    ax.set_yticks(t[(t >= lo) & (t <= hi)])


def model_glacier_series(rgi_ids) -> pd.DataFrame:
    """Full 1940-2025 ensemble series (mean in median_mwe, as in test_wgms_glaciers.py) for the given glaciers."""
    out = []
    for reg in sorted({int(r[6:8]) for r in rgi_ids}):
        e = pd.read_csv(ENS_DIR / f"r{reg:02d}/combined/ensemble_glacier.csv",
                        usecols=["rgi_id", "year", "median_mwe", "std_total"])
        out.append(e[e["rgi_id"].isin(rgi_ids)])
    return pd.concat(out)


# ---------------------------------------------------------------------------
# Figure 1: WGMS testing glaciers
# ---------------------------------------------------------------------------

def fig_glaciers(output_dir: Path) -> None:
    j = pd.read_csv(WGMS_DIR / "wgms_test_joined.csv")
    per = pd.read_csv(WGMS_DIR / "wgms_test_metrics_per_glacier.csv")
    key = pd.read_csv(output_dir / "performance_evaluation_v2_glacier_key.csv")
    rows = []
    for _, g in per.iterrows():
        m = _wgms_glacier_metrics(j, g["rgi_id"])
        if m["n_years"] >= MIN_N:
            rows.append({"name": g["name"], "rgi_id": g["rgi_id"], "rgi_region": int(g["rgi_region"]), **m})
    sel = pd.DataFrame(rows).sort_values(["rgi_region", "name"]).reset_index(drop=True)
    # same 24 glaciers, order and n as panel D of the performance figure
    assert len(sel) == 24 and (sel["rgi_id"].values == key["rgi_id"].values).all(), "glacier set differs from panel D"
    assert (sel["n_years"].values == key["n_years"].values).all()

    model = model_glacier_series(set(sel["rgi_id"]))
    years = np.arange(X0, X1 + 1)

    fig, axes = plt.subplots(6, 4, figsize=(7.25, 9.0), sharex=True)
    for ax, (_, s) in zip(axes.flat, sel.iterrows()):
        mg = model[model["rgi_id"] == s["rgi_id"]].set_index("year").reindex(years)
        # the model in the joined testing file is this same series (checked where both exist)
        jj = j[j["rgi_id"] == s["rgi_id"]].dropna(subset=["model_mean_mwe"]).set_index("YEAR")
        jj = jj[jj.index.isin(years)]
        assert np.allclose(jj["model_mean_mwe"], mg.loc[jj.index, "median_mwe"], atol=1e-4), s["name"]
        obs = j[j["rgi_id"] == s["rgi_id"]].set_index("YEAR")["obs_mwe"].reindex(years)   # NaN breaks the line
        mean, std = mg["median_mwe"].to_numpy(), mg["std_total"].to_numpy()
        _window(ax)
        _zero(ax)
        _model_band(ax, years, mean, std)
        ax.plot(years, obs, color=C_OBS, lw=0.7, zorder=3)
        ax.plot(years, obs, "o", ms=2.0, mfc=C_OBS, mec="white", mew=0.3, ls="none", zorder=5)
        lo, hi = _data_range(obs, mean - 2 * std, mean + 2 * std)
        ax.set_ylim(lo, hi + (hi - lo) * 0.40 / 0.60)     # top 40 % for the text
        _yticks(ax, lo, hi)
        ax.text(0.02, 0.97, GLACIER_TITLE.get(s["name"], s["name"].title()),
                transform=ax.transAxes, fontsize=7, fontweight="bold", va="top", ha="left")
        ax.text(0.02, 0.84, f"RGI {s['rgi_region']:02d}   n = {int(s['n_years'])}   r = {_f(s['corr'])}\n"
                f"RMSE {_f(s['rmse'])}   cov. {s['coverage_2sig_pct']:.0f}%", transform=ax.transAxes,
                fontsize=6, va="top", ha="left", color=C_INK2, linespacing=1.25)
    _finish_x(axes)
    for ax in axes[:, 0]:
        ax.set_ylabel(UNIT, fontsize=7)
    H_WGMS = Line2D([], [], color=C_OBS, lw=0.7, marker="o", ms=2.6, mfc=C_OBS, mec="white", mew=0.4)
    fig.legend([H_MODEL, H_WGMS, H_WINDOW],
               ["Ensemble mean ± 2σ", "WGMS in situ annual balance",
                f"Fine-tuning window ({FT_FIRST}–{FT_LAST}; not scored)"],
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="lower center", ncol=3, frameon=False,
               fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.025, 1, 1), h_pad=0.6, w_pad=0.5)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"fig_S_wgms_test_glaciers.{ext}", dpi=300)
    plt.close(fig)
    sel.to_csv(output_dir / "fig_S_wgms_test_glaciers_metrics.csv", index=False, float_format="%.4f")
    print(f"  fig_S_wgms_test_glaciers: {len(sel)} glaciers, {int(sel['n_years'].sum())} testing glacier-years")


# ---------------------------------------------------------------------------
# Figure 2: regional annual mass balance
# ---------------------------------------------------------------------------

def oggm_regional(cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_csv(cache)
    out = []
    for r in range(1, 20):
        area = (pd.read_csv(DATA_DIR / f"r{r:02d}/main_features_r{r:02d}.csv", usecols=["rgi_id", "Area"])
                .drop_duplicates("rgi_id").set_index("rgi_id")["Area"])
        t = pd.read_csv(DATA_DIR / f"r{r:02d}/oggm_targets_r{r:02d}.csv")
        t["year"] = pd.to_numeric(t["year"].astype(str).str[:4])        # int, or date string (seasonal)
        t = t.dropna(subset=["mass_balance"])
        t["a"] = t["rgi_id"].map(area)
        missing = t["a"].isna().mean()
        assert missing < 0.01, (r, missing)
        t = t.dropna(subset=["a"])
        t["w"] = t["mass_balance"] / 1000.0 * t["a"]                       # mm w.e. -> m w.e., area-weighted
        s = t.groupby("year").agg(w=("w", "sum"), a=("a", "sum"))
        out.append(pd.DataFrame({"region_num": r, "year": s.index, "oggm_mwe": (s["w"] / s["a"]).values}))
        print(f"  OGGM r{r:02d}: {t['rgi_id'].nunique()} glaciers, {s.index.min()}-{s.index.max()}", flush=True)
    df = pd.concat(out)
    df.to_csv(cache, index=False, float_format="%.6f")
    return df


def glambie(r: int) -> pd.DataFrame:
    g = pd.read_csv(DATA_DIR / f"r{r:02d}/glambie_targets_r{r:02d}.csv").dropna(subset=["combined_mwe"])
    g["year"] = (np.ceil(g["end_date"]) - 1).astype(int)
    assert g["year"].is_unique, r
    return g[["year", "combined_mwe", "combined_mwe_errors"]]


def fig_regions(output_dir: Path) -> None:
    duss = pd.read_csv(DUSS_DIR / "regional_duss_joined.csv")
    counts = load_glacier_counts(PER_GLA_DIR)
    oggm = oggm_regional(output_dir / "supp_oggm_regional_mwe.csv")

    fig, axes = plt.subplots(5, 4, figsize=(7.25, 8.9), sharex=True)
    for r, ax in zip(range(1, 20), axes.flat):
        ens = pd.read_csv(ENS_DIR / f"r{r:02d}/combined/ensemble_regional_mwe.csv")
        ens = ens[ens["year"].between(X0, X1)]
        d = duss[(duss["region_num"] == r) & duss["year"].between(X0, X1)].sort_values("year")
        o = oggm[(oggm["region_num"] == r) & oggm["year"].between(X0, X1)].sort_values("year")
        gl = glambie(r)
        c = counts[(counts["region_key"] == f"{r:02d}") & counts["year"].between(X0, X1)]

        axc = ax.twinx()                     # in-situ counts behind the series, light grey right axis
        ax.set_zorder(axc.get_zorder() + 1)
        ax.patch.set_visible(False)
        _window(axc)
        axc.bar(c["year"], c["n_glaciers"], width=0.8, color=C_COUNT, lw=0, zorder=2)
        nmax = int(c["n_glaciers"].max()) if not c.empty else 0
        step = 1 if nmax <= 5 else (5 if nmax <= 25 else 10)
        top = max(step, int(np.ceil(nmax / step) * step))
        axc.set_ylim(0, top * 2.6)           # bars occupy the lower ~40 % of the panel
        axc.set_yticks([0, top])
        axc.spines["right"].set_visible(True)
        axc.spines["right"].set_color(C_COUNT_AX)
        axc.tick_params(axis="y", colors=C_COUNT_AX, labelsize=6, pad=1)

        _zero(ax)
        ax.fill_between(d["year"], d["mwe"] - 2 * d["mwe_sigma"], d["mwe"] + 2 * d["mwe_sigma"], color=C_OBS,
                        alpha=0.16, lw=0, zorder=1)
        ax.plot(d["year"], d["mwe"], color=C_OBS, lw=0.8, zorder=3)
        _model_band(ax, ens["year"].to_numpy(), ens["median_mwe"].to_numpy(), ens["std_total"].to_numpy())
        ax.plot(o["year"], o["oggm_mwe"], color=C_OGGM, lw=0.7, zorder=3.5)
        ax.errorbar(gl["year"], gl["combined_mwe"], yerr=2 * gl["combined_mwe_errors"], fmt="o", ms=2.2,
                    color=C_GLAMBIE, mec="white", mew=0.3, elinewidth=0.5, capsize=0, zorder=5)
        lo, hi = _data_range(d["mwe"] - 2 * d["mwe_sigma"], d["mwe"] + 2 * d["mwe_sigma"],
                             ens["median_mwe"] - 2 * ens["std_total"], ens["median_mwe"] + 2 * ens["std_total"],
                             o["oggm_mwe"], gl["combined_mwe"] - 2 * gl["combined_mwe_errors"],
                             gl["combined_mwe"] + 2 * gl["combined_mwe_errors"])
        ax.set_ylim(lo, hi + (hi - lo) * 0.18 / 0.82)    # top 18 % for the title
        _yticks(ax, lo, hi)
        ax.text(0.02, 0.97, f"{r:02d} {REGION_NAMES[r]}", transform=ax.transAxes, fontsize=6.5, fontweight="bold",
                va="top", ha="left")

    leg_ax = axes.flat[19]
    leg_ax.axis("off")
    _finish_x(axes)
    for ax in axes[:, 0]:
        ax.set_ylabel(UNIT, fontsize=7)
    H_DUSS = (mpatches.Patch(facecolor=C_OBS, alpha=0.16, lw=0), Line2D([], [], color=C_OBS, lw=0.8))
    H_OGGM = Line2D([], [], color=C_OGGM, lw=0.7)
    H_GL = Line2D([], [], color=C_GLAMBIE, lw=0.5, marker="o", ms=2.6, mec="white", mew=0.3)
    leg_ax.legend([H_MODEL, H_DUSS, H_OGGM, H_GL, mpatches.Patch(facecolor=C_COUNT, lw=0), H_WINDOW],
                  ["Ensemble mean ± 2σ", "Dussaillant et al. ± 2σ", "OGGM (pretraining target)",
                   "GLaMBIE combined ± 2σ", "Glaciers measured in situ\n(grey bars, right axis)", f"Fine-tuning window\n({FT_FIRST}–{FT_LAST})"],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="center", frameon=False, fontsize=7,
                  handlelength=2.0, labelspacing=0.6)
    fig.tight_layout(h_pad=0.6, w_pad=0.9)
    for ext in ("pdf", "png"):
        fig.savefig(output_dir / f"fig_S_regional_mwe.{ext}", dpi=300)
    plt.close(fig)
    print("  fig_S_regional_mwe: 19 regions")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", type=Path, default=Path("outputs/fig_paper"))
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    fig_glaciers(a.output_dir)
    fig_regions(a.output_dir)


if __name__ == "__main__":
    main()
