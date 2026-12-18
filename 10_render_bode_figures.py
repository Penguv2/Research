import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path("outputs")

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

BLUE = "#1f77b4"
ORANGE = "#d95f02"
TEAL = "#1b9e77"
PURPLE = "#7570b3"
GRAY = "#525252"
RED = "#c0392b"


def make_fig_act3():
    h_df = pd.read_csv(OUT_DIR / "act3_human_stationary_fits.csv")
    m_df = pd.read_csv(OUT_DIR / "act3_mouse_fits.csv")
    b_df = pd.read_csv(OUT_DIR / "act3_mouse_bode_curves.csv")
    s3 = json.loads((OUT_DIR / "act3_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    ax = axes[0, 0]
    lv = h_df[h_df["regime"] == "LV_stationary"]
    hv = h_df[h_df["regime"] == "HV_stationary"]
    groups = [
        ("LV\nFixed-Causal", lv["bic_fixed"] - lv["bic_causal"], BLUE),
        ("LV\nFixed-Split", lv["bic_fixed"] - lv["bic_split"], "#6baed6"),
        ("HV\nFixed-Causal", hv["bic_fixed"] - hv["bic_causal"], ORANGE),
        ("HV\nFixed-Split", hv["bic_fixed"] - hv["bic_split"], "#fdae6b"),
    ]
    rng = np.random.default_rng(1)
    for i, (lbl, vals, col) in enumerate(groups):
        v = vals.to_numpy(dtype=float)
        bp = ax.boxplot([v], positions=[i], widths=0.45, patch_artist=True, showfliers=False)
        bp["boxes"][0].set_facecolor(col)
        bp["boxes"][0].set_alpha(0.35)
        bp["medians"][0].set_color("black")
        jit = rng.uniform(-0.14, 0.14, size=len(v))
        ax.scatter(np.full(len(v), i) + jit, np.clip(v, -10.0, 12.0), s=10, color=col, alpha=0.55, edgecolors="none")
        n_fix = int(np.sum(v < 0))
        ax.text(i, 10.6, f"{n_fix}/{len(v)}\nFixed", ha="center", va="top", fontsize=7.5, color=GRAY)
    ax.axhline(0.0, color="black", ls="--", lw=1.0)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(-9.0, 11.5)
    ax.set_ylabel(r"$\Delta$BIC (Fixed $-$ Adaptive; $<0$ favors Fixed)")
    ax.set_title("A. Human Stationary Control (tjuxc, N=80)")

    ax = axes[0, 1]
    dandi = m_df[m_df["dataset"] == "DANDI_001767"]
    hh = m_df[m_df["dataset"] == "HanHou_Janelia"]
    for idx, (sub_m, col, lbl, x0) in enumerate([
        (dandi, TEAL, f"DANDI 001767 (N={len(dandi)})\np_w=0.323 | Fixed BIC 45/49", 0.0),
        (hh, PURPLE, f"HanHou Janelia (N={len(hh)})\np_w=0.135 | Fixed BIC 10/15", 2.0),
    ]):
        ts = np.log10(sub_m["tau_stable"].to_numpy())
        tv = np.log10(sub_m["tau_volatile"].to_numpy())
        for s_v, v_v in zip(ts, tv):
            ax.plot([x0, x0 + 0.7], [s_v, v_v], color=col, alpha=0.35, lw=1.0)
        ax.scatter(np.full(len(ts), x0), ts, color=col, s=16, alpha=0.75)
        ax.scatter(np.full(len(tv), x0 + 0.7), tv, color=col, s=16, alpha=0.75, marker="s")
        ax.plot([x0, x0 + 0.7], [np.median(ts), np.median(tv)], color="black", lw=2.4, marker="o", ms=5)
        ax.text(x0 + 0.35, 2.38, lbl, ha="center", va="top", fontsize=7.8, color=col)
    ax.set_xticks([0.0, 0.7, 2.0, 2.7])
    ax.set_xticklabels(["Stable", "Volatile", "Stable", "Volatile"])
    ax.set_ylim(-0.05, 2.48)
    ax.set_ylabel(r"$\log_{10}(\tau)$ (trials)")
    ax.set_title("B. Mouse Sustained-Volatility Foraging")

    d_bode = b_df[b_df["dataset"] == "DANDI_001767"].sort_values("omega")
    ax = axes[1, 0]
    w = d_bode["omega"].to_numpy()
    ax.plot(w, d_bode["emp_gain_norm"], "o-", color=TEAL, lw=2.0, ms=6, label="Empirical mouse")
    ax.plot(w, d_bode["sim_gain_norm"], "s--", color=GRAY, lw=1.8, ms=5, label="Frozen Fixed-RC pred")
    r2_d = s3["DANDI_001767"]["bode_fit_metrics"]["r2_gain_fixed"]
    ax.text(0.05, 0.92, f"Zero-free-param\n$R^2_{{\\mathrm{{gain}}}} = {r2_d:.3f}$", transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
    ax.set_xlabel(r"Reversal frequency $\omega = \pi / \bar{L}$ (rad/trial)")
    ax.set_ylabel("Normalized H1 Gain")
    ax.set_title("C. DANDI 001767 Bode Gain (N=49)")
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1, 1]
    ax.plot(w, d_bode["emp_phase_rad"], "o-", color=TEAL, lw=2.0, ms=6, label="Empirical phase (rad)")
    ax.plot(w, d_bode["sim_phase_rad"], "s--", color=GRAY, lw=1.8, ms=5, label="Frozen Fixed-RC pred")
    rmse_p = s3["DANDI_001767"]["bode_fit_metrics"]["rmse_phase_rad_fixed"]
    ax.text(0.05, 0.92, f"$\\mathrm{{RMSE}}_\\phi = {rmse_p:.3f}$ rad", transform=ax.transAxes, va="top", fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
    ax.set_xlabel(r"Reversal frequency $\omega = \pi / \bar{L}$ (rad/trial)")
    ax.set_ylabel("Phase lag $\\phi$ (rad)")
    ax.set_title("D. DANDI 001767 Bode Phase Lag (N=49)")
    ax.legend(frameon=False, loc="lower right")

    fig.savefig(OUT_DIR / "fig_act3_species_stationarity.png", dpi=300)
    plt.close(fig)


def make_fig_act4():
    e1 = pd.read_csv(OUT_DIR / "act4_exp1_fits.csv")
    e2 = pd.read_csv(OUT_DIR / "act4_exp2_fits.csv")
    bode = pd.read_csv(OUT_DIR / "act4_bode_curves.csv")
    s4 = json.loads((OUT_DIR / "act4_gagne_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    ax = axes[0, 0]
    e1_sub = e1[e1["group_bin"].isin(["HC", "MDD_GAD"])].copy()
    e1_pool = e1_sub.groupby(["MID", "group_bin"], as_index=False)["delta_log_tau"].mean()
    rng = np.random.default_rng(2)
    cats = [
        ("Pooled\nHC", e1_pool[e1_pool["group_bin"] == "HC"]["delta_log_tau"], BLUE, 0.0),
        ("Pooled\nMDD/GAD", e1_pool[e1_pool["group_bin"] == "MDD_GAD"]["delta_log_tau"], RED, 0.7),
        ("Gain\nHC", e1_sub[(e1_sub["group_bin"] == "HC") & (e1_sub["valence"] == "gain")]["delta_log_tau"], BLUE, 1.8),
        ("Gain\nMDD/GAD", e1_sub[(e1_sub["group_bin"] == "MDD_GAD") & (e1_sub["valence"] == "gain")]["delta_log_tau"], RED, 2.5),
        ("Loss\nHC", e1_sub[(e1_sub["group_bin"] == "HC") & (e1_sub["valence"] == "loss")]["delta_log_tau"], BLUE, 3.6),
        ("Loss\nMDD/GAD", e1_sub[(e1_sub["group_bin"] == "MDD_GAD") & (e1_sub["valence"] == "loss")]["delta_log_tau"], RED, 4.3),
    ]
    for lbl, vals, col, xp in cats:
        v = vals.to_numpy(dtype=float)
        m = float(np.mean(v))
        se = float(np.std(v, ddof=1) / np.sqrt(len(v)))
        ax.bar(xp, m, width=0.55, color=col, alpha=0.35, edgecolor=col, lw=1.2)
        ax.errorbar(xp, m, yerr=se, color="black", lw=1.4, capsize=3)
        jit = rng.uniform(-0.12, 0.12, size=len(v))
        ax.scatter(np.full(len(v), xp) + jit, np.clip(v, -2.35, 2.35), s=9, color=col, alpha=0.45, edgecolors="none")
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.text(0.35, 2.72, r"$p_t$ = .282" + "\n" + r"$p_U$ = .229, $d$ = 0.27", ha="center", fontsize=7.3, color=GRAY)
    ax.text(2.15, 2.72, r"$p_t$ = .142" + "\n" + r"$p_U$ = .011, $d$ = 0.38", ha="center", fontsize=7.3, color=GRAY)
    ax.text(3.95, 2.72, r"$p_t$ = .696" + "\n" + r"$p_U$ = .953, $d$ = 0.10", ha="center", fontsize=7.3, color=GRAY)
    ax.set_xticks([c[3] for c in cats])
    ax.set_xticklabels([c[0] for c in cats], fontsize=7.8)
    ax.set_ylim(-2.6, 3.35)
    ax.set_ylabel(r"Cutoff tuning $\Delta\ln\tau = \ln(\tau_{\mathrm{sta}}/\tau_{\mathrm{vol}})$")
    ax.set_title("A. Gagne Exp 1: HC (n=54) vs MDD/GAD (n=33)")

    def _n0(v):
        s = f"{v:.3f}"
        return s.replace("-0.", "-.").replace("0.", ".", 1) if abs(v) < 1 else s

    ax = axes[0, 1]
    for val, col, lbl, ypos in [
        ("gain", TEAL, rf"Gain ($r$ = {_n0(s4['exp2']['g_vs_delta_log_tau_gain']['pearson_r'])}, $p$ = .282)", 0.92),
        ("loss", ORANGE, rf"Loss ($r$ = {_n0(s4['exp2']['g_vs_delta_log_tau_loss']['pearson_r'])}, $p$ = .972)", 0.84),
    ]:
        sub = e2[e2["valence"] == val]
        x = sub["g"].to_numpy()
        y = np.clip(sub["delta_log_tau"].to_numpy(), -3.0, 3.0)
        ax.scatter(x, y, s=14, alpha=0.45, color=col, edgecolors="none")
        slope, intercept = np.polyfit(x, sub["delta_log_tau"].to_numpy(), 1)
        xs = np.linspace(x.min(), x.max(), 80)
        ax.plot(xs, slope * xs + intercept, color=col, lw=2.0, label=lbl)
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.text(0.04, 0.06, rf"Pooled $r$ = {_n0(s4['exp2']['g_vs_delta_log_tau_pooled']['pearson_r'])}, $\rho$ = {_n0(s4['exp2']['g_vs_delta_log_tau_pooled']['spearman_rho'])} ($p$ = .105)", transform=ax.transAxes, fontsize=7.8, color=GRAY)
    ax.set_xlabel("Internalizing $g$-factor (PC1 z-score)")
    ax.set_ylabel(r"$\Delta\ln\tau$")
    ax.set_ylim(-3.2, 3.2)
    ax.set_title("B. Gagne Exp 2: Dimensional $g$ vs Tuning (N=147)")
    ax.legend(frameon=False, loc="upper right", fontsize=7.8)

    b1 = bode[bode["dataset"] == "Exp1"].copy()
    ax = axes[1, 0]
    for grp, col, lbl in [("HC", BLUE, "HC"), ("MDD_GAD", RED, "MDD/GAD")]:
        g = b1[b1["group_val"] == grp].sort_values("omega")
        ax.plot(g["omega"], g["emp_amp_h1"], "o-", color=col, lw=2.0, ms=6, label=f"{lbl} empirical")
        ax.plot(g["omega"], g["fix_amp_h1"], "s--", color=col, lw=1.4, ms=5, alpha=0.75, label=f"{lbl} Fixed-RC pred")
    ax.set_xlabel(r"Frequency $\omega = \pi / L$ (rad/trial)")
    ax.set_ylabel("Residualized H1 Tracking Amp")
    ax.set_title("C. Exp 1 Bode Amplitude (Zero-Free-Param)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5, ncol=2)

    ax = axes[1, 1]
    for grp, col, lbl in [("HC", BLUE, "HC"), ("MDD_GAD", RED, "MDD/GAD")]:
        g = b1[b1["group_val"] == grp].sort_values("omega")
        ax.plot(g["omega"], g["emp_phase_rad"], "o-", color=col, lw=2.0, ms=6, label=f"{lbl} empirical")
        ax.plot(g["omega"], g["fix_phase_rad"], "s--", color=col, lw=1.4, ms=5, alpha=0.75, label=f"{lbl} Fixed-RC pred")
    ax.axhline(0.0, color="black", ls=":", lw=0.8)
    ax.set_xlabel(r"Frequency $\omega = \pi / L$ (rad/trial)")
    ax.set_ylabel("Phase lag $\\phi$ (rad)")
    ax.set_title("D. Exp 1 Bode Phase Lag (MDD/GAD Delayed at High $\\omega$)")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5, ncol=2)

    fig.savefig(OUT_DIR / "fig_act4_clinical_bode.png", dpi=300)
    plt.close(fig)


def make_fig_audits():
    a1_e1 = pd.read_csv(OUT_DIR / "audit1_benchmarks_exp1.csv")
    a1_e2 = pd.read_csv(OUT_DIR / "audit1_benchmarks_exp2.csv")
    rec = pd.read_csv(OUT_DIR / "audit2_recovery.csv")
    xt = pd.read_csv(OUT_DIR / "audit2_crosstalk.csv")
    sa = json.loads((OUT_DIR / "audits_summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2), constrained_layout=True)

    ax = axes[0, 0]
    models = ["fixed", "tunable", "hgf", "mos", "mos_tun"]
    labels = ["Fixed-RC", "Tunable-RC", "HGF-3L", "MOS", "MOS-Tun"]
    e1_dbic = [float((a1_e1[f"bic_{m}"] - a1_e1["bic_fixed"]).mean()) for m in models]
    e2_dbic = [float((a1_e2[f"bic_{m}"] - a1_e2["bic_fixed"]).mean()) for m in models]
    x = np.arange(len(models))
    w = 0.36
    ax.bar(x - w / 2, e1_dbic, width=w, color=BLUE, alpha=0.8, label="Exp 1 (n=171)")
    ax.bar(x + w / 2, e2_dbic, width=w, color=ORANGE, alpha=0.8, label="Exp 2 (n=294)")
    for i, m in enumerate(models):
        w1 = sa["audit1_benchmarks"]["exp1"]["bic_win_counts"][m]
        w2 = sa["audit1_benchmarks"]["exp2"]["bic_win_counts"][m]
        ax.text(i, max(e1_dbic[i], e2_dbic[i]) + 0.35, f"{w1}|{w2}", ha="center", va="bottom", fontsize=7.5, color=GRAY)
    ax.text(0.50, 0.96, "Fixed-RC pxp = 1.000\nExp 1 w_EU: HC=.53 vs. MDD/GAD=.40 (p=.010)".replace("w_EU", r"$w_{\mathrm{EU}}$"), transform=ax.transAxes, ha="center", va="top", fontsize=7.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0)
    ax.set_ylim(0, 14.5)
    ax.set_ylabel(r"Mean $\Delta$BIC vs. Fixed-RC (higher = worse)")
    ax.set_title("A. Clinical Benchmarks & BIC Wins (Exp 1 | Exp 2)")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[0, 1]
    r_8f = rec[(rec["schedule"] == "8mzuj") & (rec["generator"] == "fixed")]
    r_8t = rec[(rec["schedule"] == "8mzuj") & (rec["generator"] == "tunable")]
    _f3 = lambda v: f"{v:.3f}".replace("-0.", "-.").replace("0.", ".", 1) if abs(v) < 1 else f"{v:.3f}"
    ax.scatter(np.log(r_8f["tau_true"]), np.log(r_8f["tau_rec"]), s=18, alpha=0.65, color=BLUE, label=rf"$\ln\tau$ ($r$ = {_f3(sa['audit2_recovery_crosstalk']['recovery']['8mzuj']['log_tau_r'])})")
    ax.scatter(r_8t["dlt_true"], r_8t["dlt_rec"], s=18, alpha=0.65, color=ORANGE, marker="^", label=rf"$\Delta\ln\tau$ ($r$ = {_f3(sa['audit2_recovery_crosstalk']['recovery']['8mzuj']['dlt_r'])})")
    lims = [-1.5, 3.2]
    ax.plot(lims, lims, "k--", lw=1.0)
    ax.text(0.96, 0.06, r"IBL: $\ln\tau$ $r$ = .986, $\Delta\ln\tau$ $r$ = .751" + "\n" + r"McCoy–Lawson: $\ln\tau$ $r$ = .949, $\Delta\ln\tau$ $r$ = .698", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"))
    ax.set_xlim(lims)
    ax.set_ylim(-2.2, 3.6)
    ax.set_xlabel("True Parameter Value")
    ax.set_ylabel("Recovered Parameter Value")
    ax.set_title("B. Parameter Recovery: Gagne Schedule (180 Trials)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)

    ax = axes[1, 0]
    cm = sa["audit2_recovery_crosstalk"]["recovery"]["8mzuj"]["confusion_bic"]
    gens = ["fixed", "tunable", "mos"]
    mat = np.array([[cm[pred].get(true, 0.0) for pred in gens] for true in gens])
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=1.0)
    for i in range(3):
        for j in range(3):
            col_t = "white" if mat[i, j] > 0.55 else "black"
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color=col_t, fontsize=9.5, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(["Fixed-RC", "Tunable-RC", "MOS"])
    ax.set_yticklabels(["True Fixed", "True Tunable", "True MOS"])
    ax.set_xlabel("BIC Winning Model")
    ax.set_title("C. Gagne Model Confusion Matrix (Tunable → Fixed: 0.66)")

    ax = axes[1, 1]
    conds = ["vol_0.5x_beta", "vol_1.0x_null", "vol_2.0x_beta"]
    clabs = [r"$0.5\times\ \beta_{\mathrm{vol}}$", r"$1.0\times$ (null)", r"$2.0\times\ \beta_{\mathrm{vol}}$"]
    x_pos = np.arange(len(conds))
    series = [
        ("Gagne Shared-β", "8mzuj", "dlt_shared_beta", BLUE, -0.27),
        ("Gagne Free-β", "8mzuj", "dlt_free_beta", "#9ecae1", -0.09),
        ("McCoy–Lawson Shared-β", "tjuxc", "dlt_shared_beta", RED, 0.09),
        ("McCoy–Lawson Free-β", "tjuxc", "dlt_free_beta", "#fcae91", 0.27),
    ]
    for lbl, sch, col_name, col, dx in series:
        means = [float(xt[(xt["schedule"] == sch) & (xt["condition"] == c)][col_name].mean()) for c in conds]
        sems = [float(xt[(xt["schedule"] == sch) & (xt["condition"] == c)][col_name].std(ddof=1) / 10.0) for c in conds]
        ax.bar(x_pos + dx, means, width=0.17, color=col, yerr=sems, capsize=2, label=lbl, edgecolor="black", lw=0.5)
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(clabs)
    ax.set_ylabel(r"Spurious $\Delta\ln\tau$ ($\Delta\ln\tau_{\mathrm{true}} = 0$)")
    ax.set_title(r"D. $\beta \to \Delta\ln\tau$ Cross-Talk Stress Test")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)

    fig.savefig(OUT_DIR / "fig_audits_recovery_mos.png", dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig_act3()
    make_fig_act4()
    make_fig_audits()
    print("Generated fig_act3_species_stationarity.png, fig_act4_clinical_bode.png, fig_audits_recovery_mos.png")


if __name__ == "__main__":
    main()
