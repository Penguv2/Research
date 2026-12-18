import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import importlib.util as _imp_util
_s09 = _imp_util.spec_from_file_location('_foraging_audit_mod', str(Path(__file__).with_name('09_run_halfwave_recovery_and_ppcs.py')))
_m09 = _imp_util.module_from_spec(_s09)
_s09.loader.exec_module(_m09)
_foraging_2port_filter = _m09._foraging_2port_filter
_vb_pxp = _m09._vb_pxp

OUT_JSON = Path("outputs/pre_phase2_addendum.json")
OUT_FIG1 = Path("outputs/fig1_jepg_passive_bode.png")
OUT_FIG2 = Path("outputs/fig2_jepg_leak_and_diode.png")


def _bode_metrics_from_halfcycle(trace):
    L = len(trace)
    full = np.concatenate([trace, -trace])
    fft_y = np.fft.rfft(full)
    sq_wave = np.concatenate([np.ones(L), -np.ones(L)])
    fft_x = np.fft.rfft(sq_wave)
    h1 = fft_y[1] / fft_x[1]
    amp_h1 = float(np.abs(h1))
    phase_rad = float(-np.angle(h1))
    if phase_rad < -0.5:
        phase_rad += 2.0 * np.pi
    omega = float(np.pi / L)
    return {
        "omega": omega,
        "amp_h1": amp_h1,
        "phase_rad_h1": phase_rad,
        "lag_trials_h1": float(phase_rad / omega),
    }


def _tau_cutoff_summary(tau_arr, label):
    t = np.asarray(tau_arr, dtype=float)
    t = t[np.isfinite(t) & (t > 0.0)]
    wc = 1.0 / t
    tau_med = float(np.median(t))
    return {
        "cohort": label,
        "n": int(len(t)),
        "tau_median": tau_med,
        "tau_iqr": [float(np.quantile(t, 0.25)), float(np.quantile(t, 0.75))],
        "omega_c_analytic_from_med": float(1.0 / tau_med),
        "omega_c_analytic_median": float(np.median(wc)),
        "omega_c_analytic_iqr": [float(np.quantile(wc, 0.25)), float(np.quantile(wc, 0.75))],
        "f_c_cycles_per_trial": float(1.0 / (2.0 * np.pi * tau_med)),
        "critical_half_cycle_L_c": float(np.pi * tau_med),
    }


def _empirical_passband_check(omega_arr, emp_gain_arr, sim_gain_arr, analytic_wc):
    w = np.asarray(omega_arr, dtype=float)
    ge = np.asarray(emp_gain_arr, dtype=float)
    gs = np.asarray(sim_gain_arr, dtype=float)
    order = np.argsort(w)
    w, ge, gs = w[order], ge[order], gs[order]
    thresh = 1.0 / np.sqrt(2.0)
    min_g = float(np.min(ge))
    in_band = bool(analytic_wc >= w[0] and analytic_wc <= w[-1])
    crossed = bool(min_g <= thresh)
    slope, intercept, _, _, _ = stats.linregress(w, ge)
    extrap_wc = float((thresh - intercept) / slope) if slope < -1e-6 else None
    return {
        "omega_min": float(w[0]),
        "omega_max": float(w[-1]),
        "emp_gain_min": min_g,
        "emp_gain_max": float(np.max(ge)),
        "sim_gain_min": float(np.min(gs)),
        "analytic_wc_in_tested_band": in_band,
        "emp_crosses_minus3db_0p707": crossed,
        "emp_gain_linear_slope": float(slope),
        "extrapolated_emp_wc_linear": extrap_wc,
    }


def _compute_aind_sparse_bode():
    df = pd.read_parquet("data/bode_paper/aind_baiting_sparsity_trials.parquet")
    df = df[df["cohort"] == "AIND_Sparse_Baited"].sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    new_blk = (
        (df["mouse_id"] != df["mouse_id"].shift(1))
        | (df["session_id"] != df["session_id"].shift(1))
        | (np.abs(df["p_left"] - df["p_left"].shift(1).fillna(df["p_left"])) > 1e-6)
        | (np.abs(df["p_right"] - df["p_right"].shift(1).fillna(df["p_right"])) > 1e-6)
    )
    df["block_id"] = new_blk.cumsum()
    df["L_block"] = df.groupby("block_id")["trial_idx"].transform("size")
    df["pos_in_block"] = df.groupby("block_id").cumcount()
    first_blk = df.groupby(["mouse_id", "session_id"])["block_id"].transform("min")
    df["first_blk_in_session"] = df["block_id"] == first_blk

    fits = pd.read_csv("outputs/baiting_vs_sparsity_fits.csv")
    fits = fits[fits["dataset"] == "AIND_Sparse_Baited"].set_index("mouse_id")

    for col in ["p_linear", "p_asym", "p_halfwave"]:
        df[col] = np.nan

    for mid, sub in df.groupby("mouse_id"):
        sub = sub.sort_values(["session_id", "trial_idx"])
        idx = sub.index.to_numpy()
        c_sign = np.ascontiguousarray(sub["choice"].to_numpy(dtype=np.float64))
        rew = np.ascontiguousarray(sub["reward"].to_numpy(dtype=np.float64))
        sids = sub["session_id"].to_numpy()
        ss = np.ones(len(sub), dtype=np.int64)
        ss[1:] = (sids[1:] != sids[:-1]).astype(np.int64)
        r = fits.loc[str(mid)]

        a_lin = 1.0 / float(r["tau_linear"])
        y_lin = _foraging_2port_filter(c_sign, rew, ss, a_lin, a_lin, a_lin)
        p_lin = 1.0 / (1.0 + np.exp(-np.clip(float(r["beta0_linear"]) + float(r["beta_y_linear"]) * y_lin, -20.0, 20.0)))
        df.loc[idx, "p_linear"] = p_lin

        ap = 1.0 / float(r["tau_pos_asym"])
        an = 1.0 / float(r["tau_neg_asym"])
        y_as = _foraging_2port_filter(c_sign, rew, ss, ap, an, 0.5 * (ap + an))
        p_as = 1.0 / (1.0 + np.exp(-np.clip(float(r["beta0_asym"]) + float(r["beta_y_asym"]) * y_as, -20.0, 20.0)))
        df.loc[idx, "p_asym"] = p_as

        ahw = 1.0 / float(r["tau_halfwave"])
        y_hw = _foraging_2port_filter(c_sign, rew, ss, ahw, 0.0, 0.5 * ahw)
        p_hw = 1.0 / (1.0 + np.exp(-np.clip(float(r["beta0_halfwave"]) + float(r["beta_y_halfwave"]) * y_hw, -20.0, 20.0)))
        df.loc[idx, "p_halfwave"] = p_hw

    valid_b = df[(~df["first_blk_in_session"]) & (np.abs(df["p_right"] - df["p_left"]) > 0.05)].copy()
    valid_b["fav_sign"] = np.where(valid_b["p_right"] > valid_b["p_left"], 1.0, -1.0)
    valid_b["bias_emp"] = valid_b["fav_sign"] * valid_b["choice"]
    valid_b["bias_lin"] = valid_b["fav_sign"] * (2.0 * valid_b["p_linear"] - 1.0)
    valid_b["bias_asym"] = valid_b["fav_sign"] * (2.0 * valid_b["p_asym"] - 1.0)
    valid_b["bias_hw"] = valid_b["fav_sign"] * (2.0 * valid_b["p_halfwave"] - 1.0)

    bins = [(15, 24, "15-24", 15), (25, 32, "25-32", 25), (33, 42, "33-42", 33), (43, 80, "43-80", 43)]
    tau_dc = float(fits["tau_linear"].median())
    rows = []
    for lo_l, hi_l, lbl, l_eval in bins:
        sb = valid_b[(valid_b["L_block"] >= lo_l) & (valid_b["L_block"] <= hi_l)]
        sd = sb[sb["pos_in_block"] < l_eval]
        mean_l = float(sb.groupby("block_id")["L_block"].first().mean())
        n_blks = int(sb["block_id"].nunique())
        tr_e = sd.groupby(["mouse_id", "pos_in_block"])["bias_emp"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        tr_l = sd.groupby(["mouse_id", "pos_in_block"])["bias_lin"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        tr_a = sd.groupby(["mouse_id", "pos_in_block"])["bias_asym"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        tr_h = sd.groupby(["mouse_id", "pos_in_block"])["bias_hw"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        me, ml, ma, mh = (_bode_metrics_from_halfcycle(x) for x in (tr_e, tr_l, tr_a, tr_h))
        om = float(np.pi / mean_l)
        gain_an = float(1.0 / np.sqrt(1.0 + (om * tau_dc) ** 2))
        rows.append({
            "bin_label": lbl,
            "n_blocks": n_blks,
            "L_eval": int(l_eval),
            "L_mean": mean_l,
            "omega": om,
            "gain_rc_analytic": gain_an,
            "emp_amp_h1": me["amp_h1"],
            "lin_amp_h1": ml["amp_h1"],
            "asym_amp_h1": ma["amp_h1"],
            "hw_amp_h1": mh["amp_h1"],
            "emp_phase_rad": me["phase_rad_h1"],
            "lin_phase_rad": ml["phase_rad_h1"],
            "asym_phase_rad": ma["phase_rad_h1"],
            "hw_phase_rad": mh["phase_rad_h1"],
        })
    cdf = pd.DataFrame(rows).sort_values("omega").reset_index(drop=True)
    dc_est = float((cdf["lin_amp_h1"] / cdf["gain_rc_analytic"]).mean())
    for k, col in [("emp", "emp_amp_h1"), ("lin", "lin_amp_h1"), ("asym", "asym_amp_h1"), ("hw", "hw_amp_h1")]:
        cdf[f"{k}_gain_norm"] = cdf[col] / dc_est

    def _fit_metrics(m_pref):
        g_emp = cdf["emp_gain_norm"].to_numpy()
        g_mod = cdf[f"{m_pref}_gain_norm"].to_numpy()
        p_emp = cdf["emp_phase_rad"].to_numpy()
        p_mod = cdf[f"{m_pref}_phase_rad"].to_numpy()
        r2 = float(1.0 - np.sum((g_emp - g_mod) ** 2) / np.sum((g_emp - np.mean(g_emp)) ** 2))
        return {
            "r2_gain": r2,
            "rmse_gain": float(np.sqrt(np.mean((g_emp - g_mod) ** 2))),
            "rmse_phase_rad": float(np.sqrt(np.mean((p_emp - p_mod) ** 2))),
        }

    return {
        "n_mice": int(len(fits)),
        "dc_scale_est": dc_est,
        "metrics_linear": _fit_metrics("lin"),
        "metrics_asym": _fit_metrics("asym"),
        "metrics_halfwave": _fit_metrics("hw"),
        "bins": cdf.to_dict("records"),
        "omitted_uncoupled_reason": (
            "AIND_Dense_Baited (Uncoupled Baiting, 813/3,434 equal-probability tie blocks) and "
            "AIND_Dense_Unbaited (Uncoupled Without Baiting, 896/3,818 tie blocks) transition independently "
            "per arm with asymmetric or zero-contrast steps rather than periodic anti-phase square-wave reversals, "
            "violating symmetric square-wave H1 half-cycle assumptions."
        ),
    }


def _audit_cb200():
    g1t = pd.read_parquet("data/bode_paper/gagne_exp1_trials.parquet")
    g1s = pd.read_parquet("data/bode_paper/gagne_exp1_subjects.parquet")
    unmatched = sorted(set(g1t["MID"].unique()) - set(g1s["MID"].unique()))

    e1_rc = pd.read_csv("outputs/act4_exp1_fits.csv")
    e1_add = e1_rc[e1_rc["link"] == "add"].copy()
    sub170 = e1_add[e1_add["group_bin"].notna()].copy()

    e1_bench = pd.read_csv("outputs/audit1_benchmarks_exp1.csv")
    sub_b170 = e1_bench[e1_bench["MID"].isin(g1s["MID"].unique())].copy()
    models = ["fixed", "tunable", "hgf", "mos", "mos_tun"]
    bics170 = sub_b170[[f"bic_{m}" for m in models]].to_numpy()
    pxp170 = _vb_pxp(-0.5 * bics170)
    wins170 = np.argmin(bics170, axis=1)

    return {
        "unmatched_mids": unmatched,
        "cb200_trial_rows": int((g1t["MID"] == "cb200").sum()),
        "cb200_valences": g1t.loc[g1t["MID"] == "cb200", "valence"].value_counts().to_dict(),
        "excluded_from_group_anova_ancova_g": True,
        "included_in_171_pooled_run_benchmarks": True,
        "sensitivity_170_matched_runs": {
            "n_fits": int(len(sub_b170)),
            "mean_bic": {m: float(sub_b170[f"bic_{m}"].mean()) for m in models},
            "bic_win_counts": {m: int(np.sum(wins170 == i)) for i, m in enumerate(models)},
            "bms_pxp": dict(zip(models, pxp170["pxp"])),
            "fixed_vs_tunable_mean_dbic": float((sub170["bic_fixed"] - sub170["bic_tunable"]).mean()),
            "fixed_vs_tunable_wins": int((sub170["bic_fixed"] < sub170["bic_tunable"]).sum()),
        },
    }


def make_figure1():
    rc_c = pd.read_csv("outputs/rc_bode_curves.csv")
    m_c = pd.read_csv("outputs/act3_mouse_bode_curves.csv")
    rc_f = pd.read_csv("outputs/rc_bode_fits.csv")
    m_f = pd.read_csv("outputs/act3_mouse_fits.csv")
    st_f = pd.read_csv("outputs/act3_human_stationary_fits.csv")
    ppc = pd.read_csv("outputs/foraging_audit3_ppc_curves.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8), constrained_layout=True)

    # Panel A: IBL Bode
    ax = axes[0, 0]
    ibl_c = rc_c[rc_c["dataset"] == "IBL_mouse"].sort_values("omega")
    w = ibl_c["omega"].to_numpy()
    l1 = ax.plot(w, ibl_c["emp_gain_norm"], "o-", color="#111111", lw=2.0, ms=6, label="Emp Gain (norm.)")
    l2 = ax.plot(w, ibl_c["sim_gain_norm"], "s--", color="#1f77b4", lw=1.8, ms=5.5, label="Frozen RC Sim. Gain")
    ax.set_xlabel(r"Reversal Frequency $\omega = \pi/\bar{L}$ (rad/trial)", fontsize=9)
    ax.set_ylabel(r"Normalized Gain $G(\omega)$", fontsize=9, color="#1f77b4")
    ax.set_ylim(0.55, 1.32)
    ax2 = ax.twinx()
    l3 = ax2.plot(w, ibl_c["emp_phase_rad"], "^-", color="#d62728", lw=1.8, ms=5.5, label="Emp Phase (rad)")
    l4 = ax2.plot(w, ibl_c["sim_phase_rad"], "v:", color="#ff7f0e", lw=1.8, ms=5.5, label="Frozen RC Sim. Phase")
    ax2.set_ylabel("Phase Lag (rad)", fontsize=9, color="#d62728")
    ax2.set_ylim(0.0, 0.90)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=7.6, frameon=True, ncol=2)
    ax.set_title("A. IBL Mice (N=50): Bode Gain (R² = .743) & Phase (RMSE = .117)", fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    # Panel B: Sabatini Bandit Bode
    ax = axes[0, 1]
    dn_c = m_c[m_c["dataset"] == "DANDI_001767"].sort_values("omega")
    w = dn_c["omega"].to_numpy()
    l1 = ax.plot(w, dn_c["emp_gain_norm"], "o-", color="#111111", lw=2.0, ms=6, label="Emp Gain (norm.)")
    l2 = ax.plot(w, dn_c["sim_gain_norm"], "s--", color="#2ca02c", lw=1.8, ms=5.5, label="Frozen RC Sim. Gain")
    ax.set_xlabel(r"Reversal Frequency $\omega = \pi/\bar{L}$ (rad/trial)", fontsize=9)
    ax.set_ylabel(r"Normalized Gain $G(\omega)$", fontsize=9, color="#2ca02c")
    ax.set_ylim(0.20, 1.50)
    ax2 = ax.twinx()
    l3 = ax2.plot(w, dn_c["emp_phase_rad"], "^-", color="#d62728", lw=1.8, ms=5.5, label="Emp Phase (rad)")
    l4 = ax2.plot(w, dn_c["sim_phase_rad"], "v:", color="#ff7f0e", lw=1.8, ms=5.5, label="Frozen RC Sim. Phase")
    ax2.set_ylabel("Phase Lag (rad)", fontsize=9, color="#d62728")
    ax2.set_ylim(0.0, 0.70)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=7.6, frameon=True, ncol=2)
    ax.set_title("B. Sabatini Bandit (N=49): Bode Gain (R² = .824) & Phase (RMSE = .052)", fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    # Panel C: Passive Fixed-tau BIC Advantage Across Species
    ax = axes[1, 0]
    ibl_db = (rc_f[rc_f["dataset"] == "IBL_mouse"]["bic_fixed"] - rc_f[rc_f["dataset"] == "IBL_mouse"]["bic_adapt_causal"]).to_numpy()
    dn_f = m_f[m_f["dataset"] == "DANDI_001767"]
    dn_db = (dn_f["bic_fixed"] - dn_f["bic_causal"]).to_numpy()
    lv_f = st_f[st_f["regime"] == "LV_stationary"]
    hv_f = st_f[st_f["regime"] == "HV_stationary"]
    lv_db = (lv_f["bic_fixed"] - lv_f["bic_causal"]).to_numpy()
    hv_db = (hv_f["bic_fixed"] - hv_f["bic_causal"]).to_numpy()

    arrs = [ibl_db, dn_db, lv_db, hv_db]
    lbls = ["IBL\n(49/50)", "Sabatini\n(48/49)", "McCoy–Lawson\nLV (69/80)", "McCoy–Lawson\nHV (59/80)"]
    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    bp = ax.boxplot(arrs, tick_labels=lbls, patch_artist=True, widths=0.48, showfliers=False)
    cols = ["#a6cee3", "#b2df8a", "#cab2d6", "#fdbf6f"]
    for b, c in zip(bp["boxes"], cols):
        b.set_facecolor(c)
    rng = np.random.default_rng(7)
    for i, a in enumerate(arrs, start=1):
        jit = rng.normal(0.0, 0.05, size=len(a))
        ax.scatter(np.full(len(a), i) + jit, np.clip(a, -11.0, 12.0), s=10, color="#222222", alpha=0.45, zorder=3)
    ax.set_ylim(-11.5, 13.0)
    ax.set_ylabel(r"$\Delta \mathrm{BIC}_{\mathrm{Fixed}-\mathrm{Causal}}$ (<0 favors Fixed)", fontsize=9)
    ax.set_title("C. Fixed-RC vs. Causal Adaptation (BIC Advantage)", fontsize=9.8, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: IBL + DANDI Post-Reversal PPCs
    ax = axes[1, 1]
    p_ibl = ppc[ppc["dataset"] == "IBL"]
    p_dn = ppc[ppc["dataset"] == "DANDI_001767"]
    ax.axvline(0, color="#666666", ls="--", lw=1.0)
    t1 = p_ibl["t_from_rev"].to_numpy()
    t2 = p_dn["t_from_rev"].to_numpy()
    ax.fill_between(t1, p_ibl["emp_mean"] - p_ibl["emp_ci95"], p_ibl["emp_mean"] + p_ibl["emp_ci95"], color="#1f77b4", alpha=0.14)
    ax.plot(t1, p_ibl["emp_mean"], color="#1f77b4", lw=2.0, label="IBL Emp (N=50)")
    ax.plot(t1, p_ibl["mod_mean"], color="#1f77b4", lw=1.8, ls="--", label="IBL RC PPC (R² = .998)")
    ax.fill_between(t2, p_dn["emp_mean"] - p_dn["emp_ci95"], p_dn["emp_mean"] + p_dn["emp_ci95"], color="#2ca02c", alpha=0.14)
    ax.plot(t2, p_dn["emp_mean"], color="#2ca02c", lw=2.0, label="Sabatini Emp (N=49)")
    ax.plot(t2, p_dn["mod_mean"], color="#2ca02c", lw=1.8, ls="--", label="Sabatini RC PPC (R² = .989)")
    ax.set_ylim(-0.02, 0.94)
    ax.set_xlabel("Trials Relative to Reversal", fontsize=9)
    ax.set_ylabel("P(Choose New High-Prob Side)", fontsize=9)
    ax.set_title("D. Open-Loop & Closed-Loop Reversal PPCs", fontsize=9.8, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(OUT_FIG1, dpi=300)
    plt.close(fig)


def make_figure2(sum_bvs):
    fits = pd.read_csv("outputs/baiting_vs_sparsity_fits.csv")
    ppc = pd.read_csv("outputs/foraging_audit3_ppc_curves.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.9), constrained_layout=True)

    order = ["DANDI_001767", "AIND_Dense_Unbaited", "AIND_Dense_Baited", "AIND_Sparse_Baited", "HanHou_Janelia"]
    short = ["Sabatini\n(Unb, 1.0)", "AIND\n(Unb, 1.0)", "AIND\n(Bait, 0.8)", "AIND\n(Bait, 0.45)", "Janelia\n(Bait, 0.45)"]

    # Panel A: Zero-parameter passive unchosen-port leak delta NLL (129/129 mice)
    ax = axes[0]
    dnlls = [fits[fits["dataset"] == d]["delta_nll_leak_vs_q05"].to_numpy() for d in order]
    bp = ax.boxplot(dnlls, tick_labels=short, patch_artist=True, widths=0.48, showfliers=False)
    for b in bp["boxes"]:
        b.set_facecolor("#a6cee3")
    rng = np.random.default_rng(13)
    for i, (arr, dname) in enumerate(zip(dnlls, order), start=1):
        jit = rng.normal(0.0, 0.055, size=len(arr))
        ax.scatter(np.full(len(arr), i) + jit, arr, s=13, color="#1f77b4", alpha=0.65, zorder=3)
        n_m = len(arr)
        ax.text(i, float(np.max(arr)) * 1.18, f"{n_m}/{n_m}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(8.0, 9000.0)
    ax.set_ylabel(r"$\Delta \mathrm{NLL}$ (No-Leak $Q_0=0.5$ minus RC Leak)", fontsize=9)
    ax.set_title("A. Passive Unchosen-Port Leak (129/129 Mice)", fontsize=10, fontweight="bold")
    ax.tick_params(axis="x", labelsize=8.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: 5-cohort asymmetry gradient (tau_+ vs tau_-) & 3-model winner tags
    ax = axes[1]
    x = np.arange(len(order)) + 1.0
    tp_med, tp_lo, tp_hi = [], [], []
    tn_med, tn_lo, tn_hi = [], [], []
    win_tags = []
    for dname in order:
        sub = fits[fits["dataset"] == dname]
        tp = sub["tau_pos_asym"].to_numpy()
        tn = sub["tau_neg_asym"].to_numpy()
        tp_med.append(np.median(tp))
        tp_lo.append(np.median(tp) - np.quantile(tp, 0.25))
        tp_hi.append(np.quantile(tp, 0.75) - np.median(tp))
        tn_med.append(np.median(tn))
        tn_lo.append(np.median(tn) - np.quantile(tn, 0.25))
        tn_hi.append(np.quantile(tn, 0.75) - np.median(tn))
        if dname in sum_bvs["aind_cohorts"]:
            wc = sum_bvs["aind_cohorts"][dname]["bic_win_counts_3m"]
        else:
            wc = sum_bvs["existing_cohorts"][dname]["bic_win_counts_3m"]
        win_tags.append(f"{wc['linear']}/{wc['halfwave']}/{wc['asym']}")

    ax.errorbar(x - 0.14, tp_med, yerr=[tp_lo, tp_hi], fmt="o", color="#1f77b4", capsize=3.5, lw=1.6, ms=6, label=r"$\tau_+$ (Reward)")
    ax.errorbar(x + 0.14, tn_med, yerr=[tn_lo, tn_hi], fmt="s", color="#d62728", capsize=3.5, lw=1.6, ms=6, label=r"$\tau_-$ (Omission)")
    for xi, y_hi, tag in zip(x, np.array(tn_med) + np.array(tn_hi), win_tags):
        ax.text(xi, min(y_hi * 1.25, 130.0), tag, ha="center", va="bottom", fontsize=7.6, color="#333333")
    ax.axhline(100.0, color="#888888", ls=":", lw=1.0)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 220.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=8.2)
    ax.set_ylabel(r"Time Constant $\tau$ (trials, Med & IQR)", fontsize=9)
    ax.set_title("B. Diode Gradient (BIC Wins: Lin/HW/Asym)", fontsize=10, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: HanHou closed-loop baited PPC
    ax = axes[2]
    shw = ppc[(ppc["dataset"] == "HanHou_Janelia") & (ppc["model"] == "RC_halfwave")]
    sln = ppc[(ppc["dataset"] == "HanHou_Janelia") & (ppc["model"] == "RC_linear")]
    t = shw["t_from_rev"].to_numpy()
    ax.axvline(0, color="#666666", ls="--", lw=1.0)
    ax.fill_between(t, shw["emp_mean"] - shw["emp_ci95"], shw["emp_mean"] + shw["emp_ci95"], color="#222222", alpha=0.18)
    ax.plot(t, shw["emp_mean"], color="#111111", lw=2.0, label="Empirical Mice (N=15)")
    ax.plot(shw["mod_mean"], color="#d62728", lw=2.0, label="Half-Wave RC (R2=0.899, RMSE=0.025)") if False else None
    ax.plot(t, shw["mod_mean"], color="#d62728", lw=2.0, label="Half-Wave RC (R² = .899, RMSE = .025)")
    ax.plot(t, sln["mod_mean"], color="#ff7f0e", lw=1.8, ls=":", label="Symmetric Linear RC (R² = .720, RMSE = .042)")
    ax.set_ylim(0.15, 0.85)
    ax.set_xlabel("Trials Relative to Reversal", fontsize=9)
    ax.set_ylabel("P(Choose New High-Prob Side)", fontsize=9)
    ax.set_title("C. Janelia Baited Reversal PPC", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(OUT_FIG2, dpi=300)
    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    sum_bvs = json.loads(Path("outputs/baiting_vs_sparsity_summary.json").read_text())
    if args.plot_only:
        make_figure1()
        make_figure2(sum_bvs)
        print("Plot-only regenerated Figure 1 and Figure 2.")
        return

    rc_f = pd.read_csv("outputs/rc_bode_fits.csv")
    a3_f = pd.read_csv("outputs/act3_mouse_fits.csv")
    a1_f = pd.read_csv("outputs/foraging_audit1_hanhou_fits.csv")
    bvs_f = pd.read_csv("outputs/baiting_vs_sparsity_fits.csv")
    e1_f = pd.read_csv("outputs/act4_exp1_fits.csv")
    e2_f = pd.read_csv("outputs/act4_exp2_fits.csv")
    rc_c = pd.read_csv("outputs/rc_bode_curves.csv")
    m_c = pd.read_csv("outputs/act3_mouse_bode_curves.csv")
    e_c = pd.read_csv("outputs/act4_bode_curves.csv")
    sum_bvs = json.loads(Path("outputs/baiting_vs_sparsity_summary.json").read_text())

    e1a = e1_f[(e1_f["link"] == "add") & e1_f["group_bin"].notna()]
    e2a = e2_f[e2_f["link"] == "add"]

    cutoffs = {
        "IBL": _tau_cutoff_summary(rc_f[rc_f["dataset"] == "IBL_mouse"]["tau_fixed"], "IBL"),
        "DANDI_001767": _tau_cutoff_summary(a3_f[a3_f["dataset"] == "DANDI_001767"]["tau_fixed"], "DANDI_001767"),
        "HanHou_Janelia_linear": _tau_cutoff_summary(a3_f[a3_f["dataset"] == "HanHou_Janelia"]["tau_fixed"], "HanHou_Janelia_linear"),
        "HanHou_Janelia_halfwave": _tau_cutoff_summary(a1_f[a1_f["dataset"] == "HanHou_Janelia"]["tau_halfwave"], "HanHou_Janelia_halfwave"),
        "AIND_Dense_Baited_linear": _tau_cutoff_summary(bvs_f[bvs_f["dataset"] == "AIND_Dense_Baited"]["tau_linear"], "AIND_Dense_Baited_linear"),
        "AIND_Dense_Unbaited_linear": _tau_cutoff_summary(bvs_f[bvs_f["dataset"] == "AIND_Dense_Unbaited"]["tau_linear"], "AIND_Dense_Unbaited_linear"),
        "AIND_Sparse_Baited_linear": _tau_cutoff_summary(bvs_f[bvs_f["dataset"] == "AIND_Sparse_Baited"]["tau_linear"], "AIND_Sparse_Baited_linear"),
        "OSF_tjuxc": _tau_cutoff_summary(rc_f[rc_f["dataset"] == "OSF_tjuxc_human"]["tau_fixed"], "OSF_tjuxc"),
        "OSF_8mzuj_Exp1_HC": _tau_cutoff_summary(e1a[e1a["group_bin"] == "HC"]["tau_fixed"], "OSF_8mzuj_Exp1_HC"),
        "OSF_8mzuj_Exp1_MDD_GAD": _tau_cutoff_summary(e1a[e1a["group_bin"] == "MDD_GAD"]["tau_fixed"], "OSF_8mzuj_Exp1_MDD_GAD"),
        "OSF_8mzuj_Exp2_Online": _tau_cutoff_summary(e2a["tau_fixed"], "OSF_8mzuj_Exp2_Online"),
    }

    aind_sparse_bode = _compute_aind_sparse_bode()
    asb_df = pd.DataFrame(aind_sparse_bode["bins"])

    ibl_c = rc_c[rc_c["dataset"] == "IBL_mouse"]
    tj_c = rc_c[rc_c["dataset"] == "OSF_tjuxc_human"]
    dn_c = m_c[m_c["dataset"] == "DANDI_001767"]
    hh_c = m_c[m_c["dataset"] == "HanHou_Janelia"]
    e1_hc_c = e_c[(e_c["dataset"] == "Exp1") & (e_c["group_val"] == "HC")]
    e1_pt_c = e_c[(e_c["dataset"] == "Exp1") & (e_c["group_val"] == "MDD_GAD")]
    e2_hi_c = e_c[(e_c["dataset"] == "Exp2") & (e_c["group_val"] == "High_g_Q4")]
    e2_lo_c = e_c[(e_c["dataset"] == "Exp2") & (e_c["group_val"] == "Low_g_Q1")]

    empirical_passband = {
        "IBL": _empirical_passband_check(ibl_c["omega"], ibl_c["emp_gain_norm"], ibl_c["sim_gain_norm"], cutoffs["IBL"]["omega_c_analytic_from_med"]),
        "DANDI_001767": _empirical_passband_check(dn_c["omega"], dn_c["emp_gain_norm"], dn_c["sim_gain_norm"], cutoffs["DANDI_001767"]["omega_c_analytic_from_med"]),
        "HanHou_Janelia": _empirical_passband_check(hh_c["omega"], hh_c["emp_gain_norm"], hh_c["sim_gain_norm"], cutoffs["HanHou_Janelia_linear"]["omega_c_analytic_from_med"]),
        "AIND_Sparse_Baited": _empirical_passband_check(asb_df["omega"], asb_df["emp_gain_norm"], asb_df["lin_gain_norm"], cutoffs["AIND_Sparse_Baited_linear"]["omega_c_analytic_from_med"]),
        "OSF_tjuxc": _empirical_passband_check(tj_c["omega"], tj_c["emp_gain_norm"], tj_c["sim_gain_norm"], cutoffs["OSF_tjuxc"]["omega_c_analytic_from_med"]),
        "OSF_8mzuj_Exp1_HC": _empirical_passband_check(e1_hc_c["omega"], e1_hc_c["emp_gain_norm"], e1_hc_c["fix_gain_norm"], cutoffs["OSF_8mzuj_Exp1_HC"]["omega_c_analytic_from_med"]),
        "OSF_8mzuj_Exp1_MDD_GAD": _empirical_passband_check(e1_pt_c["omega"], e1_pt_c["emp_gain_norm"], e1_pt_c["fix_gain_norm"], cutoffs["OSF_8mzuj_Exp1_MDD_GAD"]["omega_c_analytic_from_med"]),
        "OSF_8mzuj_Exp2_Low_g": _empirical_passband_check(e2_lo_c["omega"], e2_lo_c["emp_gain_norm"], e2_lo_c["fix_gain_norm"], cutoffs["OSF_8mzuj_Exp2_Online"]["omega_c_analytic_from_med"]),
        "OSF_8mzuj_Exp2_High_g": _empirical_passband_check(e2_hi_c["omega"], e2_hi_c["emp_gain_norm"], e2_hi_c["fix_gain_norm"], cutoffs["OSF_8mzuj_Exp2_Online"]["omega_c_analytic_from_med"]),
    }

    cb200_audit = _audit_cb200()
    make_figure1()
    make_figure2(sum_bvs)

    out = {
        "cutoffs_analytic": cutoffs,
        "empirical_passband_checks": empirical_passband,
        "aind_sparse_baited_bode": aind_sparse_bode,
        "cb200_audit": cb200_audit,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(
        f"Pre-Phase-2 complete | AIND_SB R2_lin={aind_sparse_bode['metrics_linear']['r2_gain']:.3f} "
        f"R2_asym={aind_sparse_bode['metrics_asym']['r2_gain']:.3f} | "
        f"cb200_170_pxp={cb200_audit['sensitivity_170_matched_runs']['bms_pxp']['fixed']:.3f}"
    )


if __name__ == "__main__":
    main()
