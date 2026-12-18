import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

TJUXC_PATH = Path("data/v4_datasets/tjuxc_reversal.parquet")
OUT_FITS = Path("outputs/tjuxc_free_beta_fits.csv")
OUT_SUMMARY = Path("outputs/tjuxc_free_beta_summary.json")
OUT_FIG = Path("outputs/fig_tjuxc_free_beta.png")

TAU_MIN = 1.0
TAU_MAX = 100.0
COND_NAMES = ["lowvol_lownoise", "lowvol_highnoise", "highvol_lownoise", "highvol_highnoise"]
COND_LABELS = ["LVLN", "LVHN", "HVLN", "HVHN"]


@numba.njit
def _rc_filter_fixed(u, sess_start, tau):
    n = len(u)
    y = np.zeros(n, dtype=np.float64)
    alpha = 1.0 / tau
    curr = 0.0
    for i in range(n):
        if sess_start[i] == 1:
            curr = 0.0
        else:
            curr = curr + alpha * (u[i - 1] - curr)
        y[i] = curr
    return y


@numba.njit
def _rc_filter_regime(u, sess_start, regime, tau_arr):
    n = len(u)
    y = np.zeros(n, dtype=np.float64)
    curr = 0.0
    for i in range(n):
        if sess_start[i] == 1:
            curr = 0.0
        else:
            curr = curr + (1.0 / tau_arr[regime[i]]) * (u[i - 1] - curr)
        y[i] = curr
    return y


def _logistic_nll(X, y_bin, valid_mask, l2=1e-4):
    Xv = X[valid_mask]
    yv = y_bin[valid_mask]
    p_dim = Xv.shape[1]
    beta = np.zeros(p_dim, dtype=np.float64)
    for _ in range(18):
        z = np.clip(Xv @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        w = np.maximum(p * (1.0 - p), 1e-8)
        grad = Xv.T @ (p - yv) + l2 * beta
        hess = (Xv.T * w) @ Xv + l2 * np.eye(p_dim)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        beta = beta - step
        if np.max(np.abs(step)) < 1e-6:
            break
    z = np.clip(Xv @ beta, -20.0, 20.0)
    p = 1.0 / (1.0 + np.exp(-z))
    nll = float(-np.sum(yv * np.log(np.maximum(p, 1e-12)) + (1.0 - yv) * np.log(np.maximum(1.0 - p, 1e-12))))
    return nll, beta, p


def _paired_stats(diff_arr):
    arr = np.asarray(diff_arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 3:
        return {"n": int(n)}
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    t_stat, p_t = stats.ttest_1samp(arr, 0.0)
    try:
        _, p_w = stats.wilcoxon(arr)
    except ValueError:
        p_w = np.nan
    n_pos = int(np.sum(arr > 0))
    n_neg = int(np.sum(arr < 0))
    n_nz = n_pos + n_neg
    p_sign = float(stats.binomtest(n_pos, n_nz, 0.5).pvalue) if n_nz > 0 else np.nan
    return {
        "n": int(n),
        "mean": mean,
        "median": float(np.median(arr)),
        "sd": sd,
        "sem": float(sd / np.sqrt(n)),
        "dz": float(mean / sd) if sd > 0 else np.nan,
        "t": float(t_stat),
        "p_t": float(p_t),
        "wilcoxon_p": float(p_w),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "sign_p": p_sign,
    }


def _vb_pxp(log_evid_matrix, n_mc=50000, seed=11):
    L = np.asarray(log_evid_matrix, dtype=float)
    n_subj, k_mod = L.shape
    alpha0 = np.ones(k_mod, dtype=float)
    alpha = alpha0.copy()
    for _ in range(500):
        psi_a = special.digamma(alpha) - special.digamma(np.sum(alpha))
        u_nk = np.exp(L + psi_a[None, :] - np.max(L + psi_a[None, :], axis=1, keepdims=True))
        g_nk = u_nk / np.sum(u_nk, axis=1, keepdims=True)
        alpha_new = alpha0 + np.sum(g_nk, axis=0)
        if np.max(np.abs(alpha_new - alpha)) < 1e-8:
            alpha = alpha_new
            break
        alpha = alpha_new
    rng = np.random.default_rng(seed)
    draws = rng.dirichlet(alpha, size=n_mc)
    xp = np.bincount(np.argmax(draws, axis=1), minlength=k_mod) / float(n_mc)
    g_null = np.full((n_subj, k_mod), 1.0 / k_mod)
    f_h1 = float(
        np.sum(g_nk * (L + (special.digamma(alpha) - special.digamma(np.sum(alpha)))[None, :] - np.log(np.maximum(g_nk, 1e-16))))
        + special.gammaln(np.sum(alpha0))
        - np.sum(special.gammaln(alpha0))
        - special.gammaln(np.sum(alpha))
        + np.sum(special.gammaln(alpha))
    )
    f_h0 = float(np.sum(g_null * (L - np.log(1.0 / k_mod))))
    bor = float(1.0 / (1.0 + np.exp(np.clip(f_h1 - f_h0, -50.0, 50.0))))
    pxp = (1.0 - bor) * xp + bor * (1.0 / k_mod)
    return {"pxp": pxp.tolist(), "bor": bor}


def _bode_metrics_from_halfcycle(trace):
    L = len(trace)
    full = np.concatenate([trace, -trace])
    fft_y = np.fft.rfft(full)
    sq = np.concatenate([np.ones(L), -np.ones(L)])
    fft_x = np.fft.rfft(sq)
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


def _fit_1d_grid(eval_fn, tau_grid):
    vals = [eval_fn(t)[0] for t in tau_grid]
    bi = int(np.argmin(vals))
    lo = tau_grid[max(0, bi - 1)]
    hi = tau_grid[min(len(tau_grid) - 1, bi + 1)]
    opt = optimize.minimize_scalar(lambda lt: eval_fn(np.exp(lt))[0], bounds=(np.log(lo), np.log(hi)), method="bounded")
    tau_opt = float(np.exp(opt.x))
    nll, beta, p = eval_fn(tau_opt)
    return tau_opt, float(nll), beta, p


def _fit_subject(sub, add_intercept=True):
    u = sub["u_blue"].to_numpy(dtype=np.float64)
    blk = sub["block_nr"].to_numpy()
    sess_start = np.ones(len(sub), dtype=np.int64)
    sess_start[1:] = (blk[1:] != blk[:-1]).astype(np.int64)
    cb = sub["choice_blue"].to_numpy(dtype=np.float64)
    valid = np.isin(cb, [-1.0, 1.0])
    c_bin = (cb == 1.0).astype(np.float64)
    cond_arr = sub["cond_idx"].to_numpy(dtype=np.int64)
    vol_arr = sub["vol_idx"].to_numpy(dtype=np.int64)
    n_obs = int(valid.sum())
    log_n = np.log(n_obs)

    ones = np.ones((len(sub), 1), dtype=np.float64)
    cond_masks = [(cond_arr == c).astype(np.float64) for c in range(4)]
    vol_masks = [(vol_arr == v).astype(np.float64) for v in range(2)]
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 35)

    def make_X_shared(y):
        return np.column_stack([ones, y]) if add_intercept else y[:, None]

    def make_X_freeB(y):
        cols = [y * m for m in cond_masks]
        return np.column_stack([ones] + cols) if add_intercept else np.column_stack(cols)

    def make_X_volB(y):
        cols = [y * m for m in vol_masks]
        return np.column_stack([ones] + cols) if add_intercept else np.column_stack(cols)

    tau_fs, nll_fs, b_fs, p_fs = _fit_1d_grid(lambda t: _logistic_nll(make_X_shared(_rc_filter_fixed(u, sess_start, t)), c_bin, valid), tau_grid)
    tau_ff, nll_ff, b_ff, p_ff = _fit_1d_grid(lambda t: _logistic_nll(make_X_freeB(_rc_filter_fixed(u, sess_start, t)), c_bin, valid), tau_grid)

    init_block_taus = []
    for c in range(4):
        mc = valid & (cond_arr == c)
        t_c, _, _, _ = _fit_1d_grid(lambda t: _logistic_nll(make_X_shared(_rc_filter_fixed(u, sess_start, t)), c_bin, mc), tau_grid)
        init_block_taus.append(t_c)
    init_block_taus = np.asarray(init_block_taus, dtype=float)

    def eval_tun_shared(log_taus):
        t_arr = np.exp(np.clip(log_taus, np.log(TAU_MIN), np.log(TAU_MAX)))
        y = _rc_filter_regime(u, sess_start, cond_arr, t_arr)
        return _logistic_nll(make_X_shared(y), c_bin, valid)

    best_ts = None
    for init_lt in (np.full(4, np.log(tau_fs)), np.log(init_block_taus)):
        res = optimize.minimize(
            lambda lt: eval_tun_shared(lt)[0],
            init_lt,
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX))] * 4,
            options={"maxiter": 400, "ftol": 1e-5},
        )
        if best_ts is None or res.fun < best_ts[0]:
            best_ts = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_ts, taus_ts = best_ts
    if nll_ts > nll_fs:
        nll_ts, taus_ts = nll_fs, np.full(4, tau_fs)
    _, b_ts, p_ts = eval_tun_shared(np.log(taus_ts))

    def eval_tun_free(log_taus):
        t_arr = np.exp(np.clip(log_taus, np.log(TAU_MIN), np.log(TAU_MAX)))
        y = _rc_filter_regime(u, sess_start, cond_arr, t_arr)
        return _logistic_nll(make_X_freeB(y), c_bin, valid)

    best_tf = None
    for init_lt in (np.log(init_block_taus), np.log(taus_ts), np.full(4, np.log(tau_ff)), np.full(4, np.log(tau_fs))):
        res = optimize.minimize(
            lambda lt: eval_tun_free(lt)[0],
            init_lt,
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX))] * 4,
            options={"maxiter": 450, "ftol": 1e-5},
        )
        if best_tf is None or res.fun < best_tf[0]:
            best_tf = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_tf, taus_tf = best_tf
    lt_cur = np.log(taus_tf)
    for c_idx in range(4):
        def _obj1(v, ci=c_idx, base=lt_cur):
            lt_try = base.copy()
            lt_try[ci] = v
            return eval_tun_free(lt_try)[0]
        opt1 = optimize.minimize_scalar(_obj1, bounds=(np.log(TAU_MIN), np.log(TAU_MAX)), method="bounded")
        if opt1.fun < nll_tf:
            nll_tf = float(opt1.fun)
            lt_cur[c_idx] = float(opt1.x)
    taus_tf = np.exp(lt_cur)
    if nll_tf > min(nll_ff, nll_ts):
        if nll_ff <= nll_ts:
            taus_tf = np.full(4, tau_ff)
        else:
            taus_tf = taus_ts.copy()
    nll_tf, b_tf, p_tf = eval_tun_free(np.log(taus_tf))

    def eval_vol_free(log_taus):
        t_arr = np.exp(np.clip(log_taus, np.log(TAU_MIN), np.log(TAU_MAX)))
        y = _rc_filter_regime(u, sess_start, vol_arr, t_arr)
        return _logistic_nll(make_X_volB(y), c_bin, valid)

    best_vf = None
    for init_lt in ([np.log(tau_fs), np.log(tau_fs)], [np.log(np.mean(init_block_taus[:2])), np.log(np.mean(init_block_taus[2:]))]):
        res = optimize.minimize(
            lambda lt: eval_vol_free(lt)[0],
            init_lt,
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX))] * 2,
            options={"maxiter": 220, "ftol": 1e-4},
        )
        if best_vf is None or res.fun < best_vf[0]:
            best_vf = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_vf, taus_vf = best_vf
    _, b_vf, _ = eval_vol_free(np.log(taus_vf))

    k_offset = 1 if add_intercept else 0
    k_map = {
        "fixed_sharedB": 2 + k_offset,
        "fixed_freeB": 5 + k_offset,
        "tunable_sharedB": 5 + k_offset,
        "tunable_freeB": 8 + k_offset,
        "vol_freeB": 4 + k_offset,
    }
    b0_idx = 1 if add_intercept else 0
    beta_ff = b_ff[b0_idx:]
    beta_tf = b_tf[b0_idx:]

    row = {
        "participant_id": str(sub["participant_id"].iloc[0]),
        "n_trials": n_obs,
        "tau_fixed_sharedB": tau_fs,
        "beta_fixed_sharedB": float(b_fs[b0_idx]),
        "nll_fixed_sharedB": nll_fs,
        "aic_fixed_sharedB": 2.0 * nll_fs + 2.0 * k_map["fixed_sharedB"],
        "bic_fixed_sharedB": 2.0 * nll_fs + k_map["fixed_sharedB"] * log_n,
        "tau_fixed_freeB": tau_ff,
        "nll_fixed_freeB": nll_ff,
        "aic_fixed_freeB": 2.0 * nll_ff + 2.0 * k_map["fixed_freeB"],
        "bic_fixed_freeB": 2.0 * nll_ff + k_map["fixed_freeB"] * log_n,
        "beta_tunable_sharedB": float(b_ts[b0_idx]),
        "nll_tunable_sharedB": nll_ts,
        "aic_tunable_sharedB": 2.0 * nll_ts + 2.0 * k_map["tunable_sharedB"],
        "bic_tunable_sharedB": 2.0 * nll_ts + k_map["tunable_sharedB"] * log_n,
        "nll_tunable_freeB": nll_tf,
        "aic_tunable_freeB": 2.0 * nll_tf + 2.0 * k_map["tunable_freeB"],
        "bic_tunable_freeB": 2.0 * nll_tf + k_map["tunable_freeB"] * log_n,
        "tau_vol_lv_freeB": float(taus_vf[0]),
        "tau_vol_hv_freeB": float(taus_vf[1]),
        "beta_vol_lv_freeB": float(b_vf[b0_idx]),
        "beta_vol_hv_freeB": float(b_vf[b0_idx + 1]),
        "nll_vol_freeB": nll_vf,
        "aic_vol_freeB": 2.0 * nll_vf + 2.0 * k_map["vol_freeB"],
        "bic_vol_freeB": 2.0 * nll_vf + k_map["vol_freeB"] * log_n,
    }
    for i, cl in enumerate(COND_LABELS):
        row[f"tau_ts_{cl}"] = float(taus_ts[i])
        row[f"tau_tf_{cl}"] = float(taus_tf[i])
        row[f"beta_ff_{cl}"] = float(beta_ff[i])
        row[f"beta_tf_{cl}"] = float(beta_tf[i])

    preds = {
        "fixed_sharedB": p_fs,
        "fixed_freeB": p_ff,
        "tunable_sharedB": p_ts,
        "tunable_freeB": p_tf,
    }
    return row, preds


def _directional_effects(fdf, prefix):
    lv = 0.5 * (np.log(fdf[f"tau_{prefix}_LVLN"]) + np.log(fdf[f"tau_{prefix}_LVHN"]))
    hv = 0.5 * (np.log(fdf[f"tau_{prefix}_HVLN"]) + np.log(fdf[f"tau_{prefix}_HVHN"]))
    ln = 0.5 * (np.log(fdf[f"tau_{prefix}_LVLN"]) + np.log(fdf[f"tau_{prefix}_HVLN"]))
    hn = 0.5 * (np.log(fdf[f"tau_{prefix}_LVHN"]) + np.log(fdf[f"tau_{prefix}_HVHN"]))
    return {
        "medians": {cl: float(fdf[f"tau_{prefix}_{cl}"].median()) for cl in COND_LABELS},
        "vol_log_tau_lv_minus_hv": _paired_stats(lv - hv),
        "noise_log_tau_hn_minus_ln": _paired_stats(hn - ln),
    }


def _beta_effects(fdf, prefix):
    lv = 0.5 * (fdf[f"beta_{prefix}_LVLN"] + fdf[f"beta_{prefix}_LVHN"])
    hv = 0.5 * (fdf[f"beta_{prefix}_HVLN"] + fdf[f"beta_{prefix}_HVHN"])
    ln = 0.5 * (fdf[f"beta_{prefix}_LVLN"] + fdf[f"beta_{prefix}_HVLN"])
    hn = 0.5 * (fdf[f"beta_{prefix}_LVHN"] + fdf[f"beta_{prefix}_HVHN"])
    return {
        "medians": {cl: float(fdf[f"beta_{prefix}_{cl}"].median()) for cl in COND_LABELS},
        "means": {cl: float(fdf[f"beta_{prefix}_{cl}"].mean()) for cl in COND_LABELS},
        "vol_beta_lv_minus_hv": _paired_stats(lv - hv),
        "noise_beta_ln_minus_hn": _paired_stats(ln - hn),
    }


def _compute_bode(df, pred_cols, tau_ref):
    rev = df[df["miniblock_nr"] >= 2].copy()
    rev["bias_emp"] = rev["true_blue_state"] * rev["choice_blue"]
    for mc in pred_cols:
        rev[f"bias_{mc}"] = rev["true_blue_state"] * (2.0 * rev[f"p_{mc}"] - 1.0)
    mb_bins = [
        ("HV_15-16", (rev["volatility_cond"] == "HV") & (rev["L_block"] <= 16), 15),
        ("HV_17-19", (rev["volatility_cond"] == "HV") & (rev["L_block"] >= 17), 17),
        ("LV_30", (rev["volatility_cond"] == "LV") & (rev["L_block"] == 30), 30),
        ("LV_35", (rev["volatility_cond"] == "LV") & (rev["L_block"] == 35), 35),
    ]
    rows = []
    for lbl, mask, l_eval in mb_bins:
        sub_m = rev[mask]
        sub_d = sub_m[sub_m["pos_in_mb"] < l_eval]
        mean_l = float(sub_m.groupby(["participant_id", "block_nr", "miniblock_nr"])["L_block"].first().mean())
        tr_emp = sub_d.groupby(["participant_id", "pos_in_mb"])["bias_emp"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        m_emp = _bode_metrics_from_halfcycle(tr_emp)
        omega = float(np.pi / mean_l)
        gain_an = float(1.0 / np.sqrt(1.0 + (omega * tau_ref) ** 2))
        entry = {
            "bin_label": lbl,
            "L_mean": mean_l,
            "omega": omega,
            "emp_amp_h1": m_emp["amp_h1"],
            "emp_phase_rad": m_emp["phase_rad_h1"],
            "gain_rc_analytic": gain_an,
        }
        for mc in pred_cols:
            tr_m = sub_d.groupby(["participant_id", "pos_in_mb"])[f"bias_{mc}"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
            mm = _bode_metrics_from_halfcycle(tr_m)
            entry[f"{mc}_amp_h1"] = mm["amp_h1"]
            entry[f"{mc}_phase_rad"] = mm["phase_rad_h1"]
        rows.append(entry)
    bdf = pd.DataFrame(rows).sort_values("omega").reset_index(drop=True)
    dc_est = float((bdf["fixed_sharedB_amp_h1"] / bdf["gain_rc_analytic"]).mean())
    bdf["emp_gain_norm"] = bdf["emp_amp_h1"] / dc_est
    metrics = {}
    for mc in pred_cols:
        bdf[f"{mc}_gain_norm"] = bdf[f"{mc}_amp_h1"] / dc_est
        r2 = float(1.0 - np.sum((bdf["emp_gain_norm"] - bdf[f"{mc}_gain_norm"]) ** 2) / np.sum((bdf["emp_gain_norm"] - bdf["emp_gain_norm"].mean()) ** 2))
        rmse_g = float(np.sqrt(np.mean((bdf["emp_gain_norm"] - bdf[f"{mc}_gain_norm"]) ** 2)))
        rmse_p = float(np.sqrt(np.mean((bdf["emp_phase_rad"] - bdf[f"{mc}_phase_rad"]) ** 2)))
        metrics[mc] = {"r2_gain": r2, "rmse_gain": rmse_g, "rmse_phase_rad": rmse_p}
    return bdf, metrics


def make_figure(fdf, bdf, summary):
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0), constrained_layout=True)

    models = ["fixed_sharedB", "fixed_freeB", "tunable_sharedB", "tunable_freeB"]
    mlabs = ["Fixed\nShared-β", "Fixed\nFree-β", "Tunable\nShared-β", "Tunable\nFree-β"]
    BLUE, ORANGE, TEAL, PURPLE = "#1f77b4", "#d95f02", "#1b9e77", "#7570b3"

    ax = axes[0, 0]
    daic = [float((fdf[f"aic_{m}"] - fdf["aic_fixed_sharedB"]).mean()) for m in models]
    dbic = [float((fdf[f"bic_{m}"] - fdf["bic_fixed_sharedB"]).mean()) for m in models]
    x = np.arange(len(models))
    w = 0.35
    ax.bar(x - w / 2, daic, width=w, color=BLUE, alpha=0.85, label="Mean ΔAIC vs. Fixed Shared-β")
    ax.bar(x + w / 2, dbic, width=w, color=ORANGE, alpha=0.85, label="Mean ΔBIC vs. Fixed Shared-β")
    wins = summary["model_comparison"]["bic_win_counts"]
    for i, m in enumerate(models):
        y_top = max(daic[i], dbic[i], 0.0) + 0.9
        ax.text(i, y_top, f"BIC wins:\n{wins[m]}/80", ha="center", va="bottom", fontsize=7.5, color="#444444")
    ax.axhline(0.0, color="black", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=8.2)
    ax.set_ylim(-17.5, 22.0)
    ax.set_ylabel("Mean ΔIC (lower = better)")
    ax.set_title("A. 4-Model AIC/BIC Comparison (McCoy–Lawson, N=80)")
    ax.legend(frameon=False, loc="upper left", fontsize=8.0)

    ax = axes[0, 1]
    xc = np.arange(4)
    for prefix, col, lbl, dx in [("ts", BLUE, "Tunable Shared-β", -0.15), ("tf", TEAL, "Tunable Free-β", 0.15)]:
        meds = [float(np.median(np.log10(fdf[f"tau_{prefix}_{cl}"]))) for cl in COND_LABELS]
        q25 = [float(np.quantile(np.log10(fdf[f"tau_{prefix}_{cl}"]), 0.25)) for cl in COND_LABELS]
        q75 = [float(np.quantile(np.log10(fdf[f"tau_{prefix}_{cl}"]), 0.75)) for cl in COND_LABELS]
        yerr = [np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)]
        ax.errorbar(xc + dx, meds, yerr=yerr, fmt="o-", color=col, lw=1.8, ms=6, capsize=3, label=lbl)
    ef = summary["directional_effects_tunable_freeB"]
    def _p_apa(val: float) -> str:
        s = f"{val:.3f}"
        return s.replace("0.", ".", 1) if 0 <= val < 1 else s

    ax.text(
        0.50,
        0.96,
        rf"Free-$\beta$ Vol (LV–HV): $p$ = {_p_apa(ef['vol_log_tau_lv_minus_hv']['wilcoxon_p'])}, $d_z$ = {ef['vol_log_tau_lv_minus_hv']['dz']:.2f}" + "\n"
        + rf"Free-$\beta$ Noise (HN–LN): $p$ = {_p_apa(ef['noise_log_tau_hn_minus_ln']['wilcoxon_p'])}, $d_z$ = {ef['noise_log_tau_hn_minus_ln']['dz']:.2f}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.7,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS)
    ax.set_ylim(0.0, 1.62)
    ax.set_ylabel(r"$\log_{10}(\tau_c)$ median [IQR]")
    ax.set_title("B. Cutoff Time Constants Under Shared vs. Free β")
    ax.legend(frameon=False, loc="lower left", fontsize=8.0)

    ax = axes[1, 0]
    for prefix, col, lbl, dx in [("ff", ORANGE, "Fixed Free-β", -0.15), ("tf", PURPLE, "Tunable Free-β", 0.15)]:
        meds = [float(fdf[f"beta_{prefix}_{cl}"].median()) for cl in COND_LABELS]
        q25 = [float(fdf[f"beta_{prefix}_{cl}"].quantile(0.25)) for cl in COND_LABELS]
        q75 = [float(fdf[f"beta_{prefix}_{cl}"].quantile(0.75)) for cl in COND_LABELS]
        yerr = [np.array(meds) - np.array(q25), np.array(q75) - np.array(meds)]
        ax.errorbar(xc + dx, meds, yerr=yerr, fmt="s-", color=col, lw=1.8, ms=5.5, capsize=3, label=lbl)
    bf = summary["beta_shifts_tunable_freeB"]
    ax.text(
        0.50,
        0.96,
        "Tunable Free-β shifts:\n"
        + rf"Vol (LV–HV): $p$ = {_p_apa(bf['vol_beta_lv_minus_hv']['wilcoxon_p'])} | Noise (LN–HN): $p$ = {_p_apa(bf['noise_beta_ln_minus_hn']['wilcoxon_p'])}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc"),
    )
    ax.set_xticks(xc)
    ax.set_xticklabels(COND_LABELS)
    max_q75 = max(float(fdf[f"beta_{prefix}_{cl}"].quantile(0.75)) for prefix in ("ff", "tf") for cl in COND_LABELS)
    ax.set_ylim(0.0, max(6.4, max_q75 * 1.18))
    ax.set_ylabel(r"Inverse temperature $\beta_c$ median [IQR]")
    ax.set_title("C. Condition Decision Sensitivity (β)")
    ax.legend(frameon=False, loc="lower left", fontsize=8.0)

    ax = axes[1, 1]
    w_arr = bdf["omega"].to_numpy()
    ax.plot(w_arr, bdf["emp_gain_norm"], "ko-", lw=2.2, ms=6, label="Empirical Human")
    bm = summary["bode_metrics"]
    for mc, col, ls, lbl in [
        ("fixed_sharedB", "#666666", "--", f"Fixed Shared-β (R² = {_p_apa(bm['fixed_sharedB']['r2_gain'])})"),
        ("fixed_freeB", ORANGE, "-.", f"Fixed Free-β (R² = {_p_apa(bm['fixed_freeB']['r2_gain'])})"),
        ("tunable_sharedB", BLUE, ":", f"Tunable Shared-β (R² = {_p_apa(bm['tunable_sharedB']['r2_gain'])})"),
        ("tunable_freeB", TEAL, "-", f"Tunable Free-β (R² = {_p_apa(bm['tunable_freeB']['r2_gain'])})"),
    ]:
        ax.plot(w_arr, bdf[f"{mc}_gain_norm"], ls=ls, marker="s", ms=4.5, lw=1.6, color=col, label=lbl)
    ax.set_xlabel(r"Reversal frequency $\omega = \pi/\bar{L}$ (rad/trial)")
    ax.set_ylabel(r"Normalized Gain $G(\omega)$")
    ax.set_ylim(0.55, 1.25)
    ax.set_title("D. Frozen-Param Bode Gain Across Models")
    ax.legend(frameon=False, loc="lower left", fontsize=7.5)

    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()

    OUT_FITS.parent.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        fdf = pd.read_csv(OUT_FITS)
        summary = json.loads(OUT_SUMMARY.read_text())
        bdf = pd.DataFrame(summary["bode_bins"])
        make_figure(fdf, bdf, summary)
        print("Re-rendered fig_tjuxc_free_beta.png (--plot-only)")
        return
    df = pd.read_parquet(TJUXC_PATH)
    df = df.sort_values(["participant_id", "block_nr", "trial_nr"]).reset_index(drop=True)
    df["pos_in_mb"] = df.groupby(["participant_id", "block_nr", "miniblock_nr"]).cumcount()
    mb_len = df.groupby(["participant_id", "block_nr", "miniblock_nr"]).size().rename("L_block")
    df = df.join(mb_len, on=["participant_id", "block_nr", "miniblock_nr"])
    cond_map = {nm: i for i, nm in enumerate(COND_NAMES)}
    df["cond_idx"] = df["block_cond"].map(cond_map).astype(np.int64)
    df["vol_idx"] = (df["volatility_cond"] == "HV").astype(np.int64)

    models = ["fixed_sharedB", "fixed_freeB", "tunable_sharedB", "tunable_freeB"]
    for m in models:
        df[f"p_{m}"] = np.nan

    rows = []
    rows_noint = []
    for pid, sub in df.groupby("participant_id"):
        sub = sub.sort_values(["block_nr", "trial_nr"])
        idx_g = sub.index.to_numpy()
        valid = np.isin(sub["choice_blue"].to_numpy(dtype=float), [-1.0, 1.0])
        row, preds = _fit_subject(sub, add_intercept=True)
        assert row["nll_tunable_freeB"] <= row["nll_tunable_sharedB"] + 1e-3, f"Convergence check failed on {pid}"
        assert row["nll_tunable_freeB"] <= row["nll_fixed_freeB"] + 1e-3, f"Nesting check failed on {pid}"
        rows.append(row)
        for m in models:
            df.loc[idx_g[valid], f"p_{m}"] = preds[m]

        row_ni, _ = _fit_subject(sub, add_intercept=False)
        rows_noint.append(row_ni)

    fdf = pd.DataFrame(rows)
    fdf_ni = pd.DataFrame(rows_noint)
    fdf.to_csv(OUT_FITS, index=False)

    bic_mat = np.column_stack([-0.5 * fdf[f"bic_{m}"].to_numpy() for m in models])
    bms = _vb_pxp(bic_mat)
    win_idx = np.argmin(np.column_stack([fdf[f"bic_{m}"].to_numpy() for m in models]), axis=1)
    win_counts = {models[i]: int(np.sum(win_idx == i)) for i in range(len(models))}

    tau_ref = float(fdf["tau_fixed_sharedB"].median())
    bdf, bode_metrics = _compute_bode(df, models, tau_ref)

    eff_ts = _directional_effects(fdf, "ts")
    eff_tf = _directional_effects(fdf, "tf")
    eff_tf_ni = _directional_effects(fdf_ni, "tf")

    lv_vf = np.log(fdf["tau_vol_lv_freeB"])
    hv_vf = np.log(fdf["tau_vol_hv_freeB"])
    eff_vf = _paired_stats(lv_vf - hv_vf)

    non_bound_mask = np.ones(len(fdf), dtype=bool)
    for cl in COND_LABELS:
        non_bound_mask &= (fdf[f"tau_tf_{cl}"] > 1.05) & (fdf[f"tau_tf_{cl}"] < 98.0)
    eff_tf_nb = _directional_effects(fdf[non_bound_mask], "tf")

    beta_ff_eff = _beta_effects(fdf, "ff")
    beta_tf_eff = _beta_effects(fdf, "tf")

    vol_pass = (eff_tf["vol_log_tau_lv_minus_hv"]["wilcoxon_p"] < 0.05) and (eff_tf["vol_log_tau_lv_minus_hv"]["mean"] > 0)
    noise_pass = (eff_tf["noise_log_tau_hn_minus_ln"]["wilcoxon_p"] < 0.05) and (eff_tf["noise_log_tau_hn_minus_ln"]["mean"] > 0)
    if vol_pass and noise_pass:
        verdict = "PASS"
    elif vol_pass or noise_pass:
        verdict = "PARTIAL PASS"
    else:
        verdict = "FAIL"

    summary = {
        "n_subjects": int(len(fdf)),
        "verdict": verdict,
        "vol_pass": bool(vol_pass),
        "noise_pass": bool(noise_pass),
        "model_comparison": {
            "sum_aic": {m: float(fdf[f"aic_{m}"].sum()) for m in models + ["vol_freeB"]},
            "sum_bic": {m: float(fdf[f"bic_{m}"].sum()) for m in models + ["vol_freeB"]},
            "mean_aic": {m: float(fdf[f"aic_{m}"].mean()) for m in models + ["vol_freeB"]},
            "mean_bic": {m: float(fdf[f"bic_{m}"].mean()) for m in models + ["vol_freeB"]},
            "bic_win_counts": win_counts,
            "bms_pxp": dict(zip(models, bms["pxp"])),
            "bms_bor": bms["bor"],
            "tunable_freeB_vs_fixed_freeB_aic": _paired_stats(fdf["aic_fixed_freeB"] - fdf["aic_tunable_freeB"]),
            "tunable_freeB_vs_fixed_freeB_bic": _paired_stats(fdf["bic_fixed_freeB"] - fdf["bic_tunable_freeB"]),
            "vol_freeB_vs_fixed_sharedB_bic": _paired_stats(fdf["bic_fixed_sharedB"] - fdf["bic_vol_freeB"]),
        },
        "model_comparison_no_intercept": {
            "sum_aic": {m: float(fdf_ni[f"aic_{m}"].sum()) for m in models},
            "sum_bic": {m: float(fdf_ni[f"bic_{m}"].sum()) for m in models},
        },
        "directional_effects_tunable_sharedB": eff_ts,
        "directional_effects_tunable_freeB": eff_tf,
        "directional_effects_tunable_freeB_no_intercept": eff_tf_ni,
        "directional_effects_tunable_freeB_nonboundary": eff_tf_nb,
        "vol_only_freeB_lv_minus_hv": {
            "tau_lv_med": float(fdf["tau_vol_lv_freeB"].median()),
            "tau_hv_med": float(fdf["tau_vol_hv_freeB"].median()),
            "stats": eff_vf,
        },
        "beta_shifts_fixed_freeB": beta_ff_eff,
        "beta_shifts_tunable_freeB": beta_tf_eff,
        "bode_metrics": bode_metrics,
        "bode_bins": bdf.to_dict(orient="records"),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))
    make_figure(fdf, bdf, summary)

    ev = eff_tf["vol_log_tau_lv_minus_hv"]
    en = eff_tf["noise_log_tau_hn_minus_ln"]
    print(
        f"Verdict={verdict} | Tunable-FreeB Vol (LV-HV): dlog_tau mean={ev['mean']:.3f}, med={ev['median']:.3f}, dz={ev['dz']:.3f}, p_w={ev['wilcoxon_p']:.4g}, p_t={ev['p_t']:.4g} | "
        f"Noise (HN-LN): mean={en['mean']:.3f}, med={en['median']:.3f}, dz={en['dz']:.3f}, p_w={en['wilcoxon_p']:.4g}, p_t={en['p_t']:.4g}"
    )
    print("Sum BIC:", {k: round(v, 1) for k, v in summary["model_comparison"]["sum_bic"].items()})
    print("Sum AIC:", {k: round(v, 1) for k, v in summary["model_comparison"]["sum_aic"].items()})


if __name__ == "__main__":
    main()
