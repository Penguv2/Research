import json
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from scipy import optimize, stats

IBL_PATH = Path("data/ibl_trials.parquet")
TJUXC_PATH = Path("data/v4_datasets/tjuxc_reversal.parquet")
OUT_FITS = Path("outputs/rc_bode_fits.csv")
OUT_CURVES = Path("outputs/rc_bode_curves.csv")
OUT_SUMMARY = Path("outputs/rc_bode_summary.json")

TAU_MIN = 1.0
TAU_MAX = 100.0
CONTRAST_COLS = [-1.0, -0.25, -0.125, -0.0625, 0.0625, 0.125, 0.25, 1.0]


@numba.njit
def _rc_filter_fixed(u, session_start, tau):
    n = len(u)
    y = np.zeros(n, dtype=np.float64)
    alpha = 1.0 / tau
    curr = 0.0
    for i in range(n):
        if session_start[i] == 1:
            curr = 0.0
        else:
            curr = curr + alpha * (u[i - 1] - curr)
        y[i] = curr
    return y


@numba.njit
def _rc_filter_regime(u, session_start, regime, tau_arr):
    n = len(u)
    y = np.zeros(n, dtype=np.float64)
    curr = 0.0
    for i in range(n):
        if session_start[i] == 1:
            curr = 0.0
        else:
            tau = tau_arr[regime[i]]
            curr = curr + (1.0 / tau) * (u[i - 1] - curr)
        y[i] = curr
    return y


@numba.njit
def _rc_filter_causal_vol(u, session_start, tau0, eta):
    n = len(u)
    y = np.zeros(n, dtype=np.float64)
    curr = 0.0
    v_err = 1.0
    alpha_v = 0.05
    for i in range(n):
        if session_start[i] == 1:
            curr = 0.0
            v_err = 1.0
        else:
            err2 = (u[i - 1] - curr) ** 2
            v_err = (1.0 - alpha_v) * v_err + alpha_v * err2
            tau_t = tau0 * np.exp(eta * (v_err - 1.0))
            if tau_t < TAU_MIN:
                tau_t = TAU_MIN
            elif tau_t > TAU_MAX:
                tau_t = TAU_MAX
            curr = curr + (1.0 / tau_t) * (u[i - 1] - curr)
        y[i] = curr
    return y


def _logistic_nll(X, choice_bin, valid_mask, l2=1e-4):
    Xv = X[valid_mask]
    yv = choice_bin[valid_mask]
    p_dim = Xv.shape[1]
    beta = np.zeros(p_dim, dtype=np.float64)
    for _ in range(12):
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


def _bode_metrics_from_halfcycle(trace):
    L = len(trace)
    full = np.concatenate([trace, -trace])
    n_fft = len(full)
    fft_y = np.fft.rfft(full)
    sq_wave = np.concatenate([np.ones(L), -np.ones(L)])
    fft_x = np.fft.rfft(sq_wave)
    h1 = fft_y[1] / fft_x[1]
    amp_h1 = float(np.abs(h1))
    phase_rad = float(-np.angle(h1))
    if phase_rad < -0.5:
        phase_rad += 2.0 * np.pi
    omega = float(np.pi / L)
    lag_trials_h1 = float(phase_rad / omega)

    smooth = pd.Series(trace).rolling(3, min_periods=1, center=True).mean().to_numpy()
    idx_pos = np.where(smooth >= 0.0)[0]
    half_max_lag = float(idx_pos[0]) if len(idx_pos) > 0 else float(L)
    tail_n = min(5, max(1, L // 4))
    asymp_amp = float(np.mean(trace[-tail_n:]))
    return {
        "omega": omega,
        "amp_h1": amp_h1,
        "phase_rad_h1": phase_rad,
        "lag_trials_h1": lag_trials_h1,
        "half_max_lag": half_max_lag,
        "asymp_amp": asymp_amp,
        "n_fft": int(n_fft),
    }


def run_ibl_track():
    df = pd.read_parquet(IBL_PATH)
    df = df.sort_values(["eid", "trial_idx"]).reset_index(drop=True)
    df["pl"] = np.round(df["probabilityLeft"], 1)
    biased = df[df["pl"].isin([0.2, 0.8])].copy().reset_index(drop=True)

    biased["stim_side"] = np.where(biased["contrastLeft"].notna(), 1.0, -1.0)
    cl_val = biased["contrastLeft"].fillna(0.0).to_numpy(dtype=float)
    cr_val = biased["contrastRight"].fillna(0.0).to_numpy(dtype=float)
    signed_c = np.where(biased["contrastLeft"].notna(), cl_val, -cr_val)
    biased["signed_contrast"] = signed_c
    biased["abs_contrast"] = np.abs(signed_c)

    biased["blk_change"] = biased.groupby("eid")["pl"].transform(lambda s: (s != s.shift(1)).cumsum())
    blk_sizes = biased.groupby(["eid", "blk_change"]).size().rename("L_block")
    biased = biased.join(blk_sizes, on=["eid", "blk_change"])
    biased["pos_in_blk"] = biased.groupby(["eid", "blk_change"]).cumcount()
    biased["first_blk_in_session"] = biased["blk_change"] == biased.groupby("eid")["blk_change"].transform("min")

    neutral = df[df["pl"] == 0.5].copy()
    neutral_cl = neutral["contrastLeft"].fillna(0.0).to_numpy(dtype=float)
    neutral_cr = neutral["contrastRight"].fillna(0.0).to_numpy(dtype=float)
    neutral["signed_contrast"] = np.where(neutral["contrastLeft"].notna(), neutral_cl, -neutral_cr)

    fit_rows = []
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 30)
    pred_p_all = np.full(len(biased), np.nan, dtype=float)
    subj_tau_map = {}

    for subject, sub in biased.groupby("subject"):
        sub = sub.sort_values(["eid", "trial_idx"])
        idx_global = sub.index.to_numpy()
        u = sub["stim_side"].to_numpy(dtype=np.float64)
        eids = sub["eid"].to_numpy()
        sess_start = np.ones(len(sub), dtype=np.int64)
        sess_start[1:] = (eids[1:] != eids[:-1]).astype(np.int64)

        choice = sub["choice"].to_numpy(dtype=np.float64)
        valid = np.isin(choice, [-1.0, 1.0])
        c_bin = (choice == 1.0).astype(np.float64)
        sc = sub["signed_contrast"].to_numpy(dtype=np.float64)
        X_base = np.column_stack(
            [np.ones(len(sub))] + [(np.abs(sc - c) < 1e-4).astype(np.float64) for c in CONTRAST_COLS]
        )
        n_obs = int(valid.sum())
        if n_obs < 100:
            continue

        def eval_fixed(tau_val):
            y = _rc_filter_fixed(u, sess_start, float(tau_val))
            X = np.column_stack([X_base, y])
            nll, beta, p = _logistic_nll(X, c_bin, valid)
            return nll, beta, p

        grid_nlls = [eval_fixed(t)[0] for t in tau_grid]
        best_idx = int(np.argmin(grid_nlls))
        lo = tau_grid[max(0, best_idx - 1)]
        hi = tau_grid[min(len(tau_grid) - 1, best_idx + 1)]
        opt_f = optimize.minimize_scalar(lambda lt: eval_fixed(np.exp(lt))[0], bounds=(np.log(lo), np.log(hi)), method="bounded")
        tau_fixed = float(np.exp(opt_f.x))
        nll_fixed, beta_fixed, p_fixed = eval_fixed(tau_fixed)
        pred_p_all[idx_global[valid]] = p_fixed
        subj_tau_map[subject] = tau_fixed

        k_base = X_base.shape[1] + 1
        bic_fixed = 2.0 * nll_fixed + k_base * np.log(n_obs)
        aic_fixed = 2.0 * nll_fixed + 2.0 * k_base

        regime = (sub["L_block"].to_numpy() > 44).astype(np.int64)

        def eval_split(log_taus):
            t_arr = np.exp(np.clip(log_taus, np.log(TAU_MIN), np.log(TAU_MAX)))
            y = _rc_filter_regime(u, sess_start, regime, t_arr)
            X = np.column_stack([X_base, y])
            return _logistic_nll(X, c_bin, valid)[0]

        best_split = None
        for init_pair in ([np.log(tau_fixed), np.log(tau_fixed)], [np.log(max(tau_fixed * 0.6, 1.5)), np.log(min(tau_fixed * 1.5, 80.0))]):
            res_s = optimize.minimize(
                eval_split,
                init_pair,
                method="Nelder-Mead",
                options={"maxiter": 180, "xatol": 1e-2, "fatol": 1e-3},
            )
            if best_split is None or res_s.fun < best_split[0]:
                best_split = (float(res_s.fun), np.exp(np.clip(res_s.x, np.log(TAU_MIN), np.log(TAU_MAX))))

        nll_split, (tau_fast, tau_slow) = best_split
        k_split = k_base + 1
        bic_split = 2.0 * nll_split + k_split * np.log(n_obs)
        aic_split = 2.0 * nll_split + 2.0 * k_split

        def eval_causal(params):
            lt0, eta = params
            t0 = float(np.exp(np.clip(lt0, np.log(TAU_MIN), np.log(TAU_MAX))))
            eta_c = float(np.clip(eta, -4.0, 4.0))
            y = _rc_filter_causal_vol(u, sess_start, t0, eta_c)
            X = np.column_stack([X_base, y])
            return _logistic_nll(X, c_bin, valid)[0]

        best_causal = None
        for init_c in ([np.log(tau_fixed), 0.0], [np.log(tau_fixed), -0.8], [np.log(tau_fixed), 0.8]):
            res_c = optimize.minimize(
                eval_causal,
                init_c,
                method="Nelder-Mead",
                options={"maxiter": 180, "xatol": 1e-2, "fatol": 1e-3},
            )
            if best_causal is None or res_c.fun < best_causal[0]:
                best_causal = (float(res_c.fun), res_c.x)

        nll_causal, (lt0_c, eta_c) = best_causal
        tau0_causal = float(np.exp(np.clip(lt0_c, np.log(TAU_MIN), np.log(TAU_MAX))))
        eta_causal = float(np.clip(eta_c, -4.0, 4.0))
        bic_causal = 2.0 * nll_causal + k_split * np.log(n_obs)
        aic_causal = 2.0 * nll_causal + 2.0 * k_split

        n_s = neutral[neutral["subject"] == subject]
        if len(n_s) >= 20:
            n_val = np.isin(n_s["choice"].to_numpy(), [-1.0, 1.0])
            n_cbin = (n_s["choice"].to_numpy() == 1.0).astype(float)
            n_sc = n_s["signed_contrast"].to_numpy(dtype=float)
            Xn = np.column_stack(
                [np.ones(len(n_s))] + [(np.abs(n_sc - c) < 1e-4).astype(float) for c in CONTRAST_COLS]
            )
            _, beta_stim, _ = _logistic_nll(Xn, n_cbin, n_val)
            p_stim_biased = 1.0 / (1.0 + np.exp(-np.clip(X_base @ beta_stim, -20.0, 20.0)))
        else:
            p_stim_biased = 1.0 / (1.0 + np.exp(-np.clip(X_base @ beta_fixed[:-1], -20.0, 20.0)))

        biased.loc[idx_global, "p_stim_only"] = p_stim_biased
        biased.loc[idx_global, "p_rc_pred"] = np.nan
        biased.loc[idx_global[valid], "p_rc_pred"] = p_fixed

        fit_rows.append(
            {
                "dataset": "IBL_mouse",
                "subject_id": subject,
                "n_trials": n_obs,
                "tau_fixed": tau_fixed,
                "beta_y": float(beta_fixed[-1]),
                "nll_fixed": nll_fixed,
                "aic_fixed": aic_fixed,
                "bic_fixed": bic_fixed,
                "tau_fast": float(tau_fast),
                "tau_slow": float(tau_slow),
                "nll_adapt_split": nll_split,
                "aic_adapt_split": aic_split,
                "bic_adapt_split": bic_split,
                "tau0_causal": tau0_causal,
                "eta_causal": eta_causal,
                "nll_adapt_causal": nll_causal,
                "aic_adapt_causal": aic_causal,
                "bic_adapt_causal": bic_causal,
            }
        )

    fit_df = pd.DataFrame(fit_rows)

    valid_b = biased[
        biased["choice"].isin([-1.0, 1.0])
        & (~biased["first_blk_in_session"])
        & (biased["L_block"] >= 20)
        & (biased["p_rc_pred"].notna())
    ].copy()
    valid_b["fav_sign"] = np.where(valid_b["pl"] == 0.8, 1.0, -1.0)
    valid_b["c_bin"] = (valid_b["choice"] == 1.0).astype(float)
    valid_b["bias_emp"] = valid_b["fav_sign"] * (valid_b["c_bin"] - valid_b["p_stim_only"])
    valid_b["bias_sim"] = valid_b["fav_sign"] * (valid_b["p_rc_pred"] - valid_b["p_stim_only"])

    dc_tau = float(fit_df["tau_fixed"].median())
    dc_L = 400
    dc_sim = _bode_metrics_from_halfcycle(
        _rc_filter_fixed(np.ones(dc_L), np.zeros(dc_L, dtype=np.int64), dc_tau)
    )
    dc_y = np.zeros(2 * dc_L, dtype=float)
    cur = -1.0
    a_dc = 1.0 / dc_tau
    for i in range(dc_L):
        cur = cur + a_dc * (1.0 - cur)
        dc_y[i] = cur
    for i in range(dc_L):
        cur = cur + a_dc * (-1.0 - cur)
        dc_y[dc_L + i] = cur
    dc_amp_scale = float(np.abs(np.fft.rfft(dc_y)[1] / np.fft.rfft(np.concatenate([np.ones(dc_L), -np.ones(dc_L)]))[1]))

    bins = [(20, 30, "20-30"), (31, 45, "31-45"), (46, 65, "46-65"), (66, 100, "66-100")]
    curve_rows = []
    raw_bin_traces = {}

    for lo_l, hi_l, lbl in bins:
        sub_b = valid_b[(valid_b["L_block"] >= lo_l) & (valid_b["L_block"] <= hi_l)]
        sub_d = sub_b[sub_b["pos_in_blk"] < lo_l]
        n_blks = int(sub_b[["eid", "blk_change"]].drop_duplicates().shape[0])
        mean_l = float(sub_b.groupby(["eid", "blk_change"])["L_block"].first().mean())

        subj_emp = sub_d.groupby(["subject", "pos_in_blk"])["bias_emp"].mean().unstack()
        subj_sim = sub_d.groupby(["subject", "pos_in_blk"])["bias_sim"].mean().unstack()
        trace_emp = subj_emp.mean(axis=0).to_numpy(dtype=float)
        trace_sim = subj_sim.mean(axis=0).to_numpy(dtype=float)

        m_emp = _bode_metrics_from_halfcycle(trace_emp)
        m_sim = _bode_metrics_from_halfcycle(trace_sim)
        omega_eff = float(np.pi / mean_l)

        sim_dc_norm = float(np.mean(np.abs(trace_sim[-5:])))
        dc_norm_factor = max(sim_dc_norm / (1.0 / np.sqrt(1.0 + (omega_eff * dc_tau) ** 2)), 1e-6)

        gain_rc_analytic = float(1.0 / np.sqrt(1.0 + (omega_eff * dc_tau) ** 2))
        phase_rc_analytic = float(np.arctan(omega_eff * dc_tau))
        lag_rc_analytic = float(phase_rc_analytic / omega_eff)

        sim_scale_ref = float(m_sim["amp_h1"] / gain_rc_analytic) if gain_rc_analytic > 0 else m_sim["amp_h1"]
        if lbl == "66-100":
            ref_scale_slow = sim_scale_ref

        curve_rows.append(
            {
                "dataset": "IBL_mouse",
                "bin_label": lbl,
                "n_blocks": n_blks,
                "L_eval": int(lo_l),
                "L_mean": mean_l,
                "omega": omega_eff,
                "emp_amp_h1": m_emp["amp_h1"],
                "sim_amp_h1": m_sim["amp_h1"],
                "emp_phase_rad": m_emp["phase_rad_h1"],
                "sim_phase_rad": m_sim["phase_rad_h1"],
                "rc_phase_analytic": phase_rc_analytic,
                "emp_lag_trials_h1": m_emp["lag_trials_h1"],
                "sim_lag_trials_h1": m_sim["lag_trials_h1"],
                "rc_lag_trials_analytic": lag_rc_analytic,
                "emp_half_max_lag": m_emp["half_max_lag"],
                "sim_half_max_lag": m_sim["half_max_lag"],
                "emp_asymp_amp": m_emp["asymp_amp"],
                "sim_asymp_amp": m_sim["asymp_amp"],
                "gain_rc_analytic": gain_rc_analytic,
            }
        )
        raw_bin_traces[lbl] = (trace_emp, trace_sim)

    cdf = pd.DataFrame([r for r in curve_rows if r["dataset"] == "IBL_mouse"]).sort_values("omega")
    dc_est = float((cdf["sim_amp_h1"] / cdf["gain_rc_analytic"]).mean())
    cdf["emp_gain_norm"] = cdf["emp_amp_h1"] / dc_est
    cdf["sim_gain_norm"] = cdf["sim_amp_h1"] / dc_est

    r2_gain = float(1.0 - np.sum((cdf["emp_gain_norm"] - cdf["sim_gain_norm"]) ** 2) / np.sum((cdf["emp_gain_norm"] - cdf["emp_gain_norm"].mean()) ** 2))
    rmse_gain = float(np.sqrt(np.mean((cdf["emp_gain_norm"] - cdf["sim_gain_norm"]) ** 2)))
    rmse_phase = float(np.sqrt(np.mean((cdf["emp_phase_rad"] - cdf["sim_phase_rad"]) ** 2)))
    rmse_lag = float(np.sqrt(np.mean((cdf["emp_lag_trials_h1"] - cdf["sim_lag_trials_h1"]) ** 2)))

    summary = {
        "n_mice": int(len(fit_df)),
        "tau_fixed_median": float(fit_df["tau_fixed"].median()),
        "tau_fixed_iqr": float(fit_df["tau_fixed"].quantile(0.75) - fit_df["tau_fixed"].quantile(0.25)),
        "tau_fixed_mean": float(fit_df["tau_fixed"].mean()),
        "tau_fast_median": float(fit_df["tau_fast"].median()),
        "tau_slow_median": float(fit_df["tau_slow"].median()),
        "log_tau_slow_minus_fast": _paired_stats(np.log(fit_df["tau_slow"]) - np.log(fit_df["tau_fast"])),
        "eta_causal_stats": _paired_stats(fit_df["eta_causal"]),
        "delta_bic_fixed_minus_split": _paired_stats(fit_df["bic_fixed"] - fit_df["bic_adapt_split"]),
        "delta_aic_fixed_minus_split": _paired_stats(fit_df["aic_fixed"] - fit_df["aic_adapt_split"]),
        "delta_bic_fixed_minus_causal": _paired_stats(fit_df["bic_fixed"] - fit_df["bic_adapt_causal"]),
        "delta_aic_fixed_minus_causal": _paired_stats(fit_df["aic_fixed"] - fit_df["aic_adapt_causal"]),
        "bode_fit_metrics": {
            "dc_scale_est": dc_est,
            "r2_gain_emp_vs_sim": r2_gain,
            "rmse_gain_emp_vs_sim": rmse_gain,
            "rmse_phase_rad_emp_vs_sim": rmse_phase,
            "rmse_lag_trials_emp_vs_sim": rmse_lag,
            "emp_gain_slope_vs_omega": float(np.polyfit(cdf["omega"], cdf["emp_gain_norm"], 1)[0]),
            "sim_gain_slope_vs_omega": float(np.polyfit(cdf["omega"], cdf["sim_gain_norm"], 1)[0]),
        },
        "bode_bins": cdf.to_dict(orient="records"),
    }
    return fit_df, cdf, summary


def run_human_tjuxc_track():
    df = pd.read_parquet(TJUXC_PATH)
    df = df.sort_values(["participant_id", "block_nr", "trial_nr"]).reset_index(drop=True)
    df["pos_in_mb"] = df.groupby(["participant_id", "block_nr", "miniblock_nr"]).cumcount()
    mb_len = df.groupby(["participant_id", "block_nr", "miniblock_nr"]).size().rename("L_block")
    df = df.join(mb_len, on=["participant_id", "block_nr", "miniblock_nr"])

    cond_map = {
        "lowvol_lownoise": 0,
        "lowvol_highnoise": 1,
        "highvol_lownoise": 2,
        "highvol_highnoise": 3,
    }
    df["cond_idx"] = df["block_cond"].map(cond_map).astype(np.int64)
    df["vol_idx"] = (df["volatility_cond"] == "HV").astype(np.int64)

    fit_rows = []
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 35)
    pred_fixed_all = np.full(len(df), np.nan, dtype=float)
    pred_vol_all = np.full(len(df), np.nan, dtype=float)

    for pid, sub in df.groupby("participant_id"):
        sub = sub.sort_values(["block_nr", "trial_nr"])
        idx_g = sub.index.to_numpy()
        u = sub["u_blue"].to_numpy(dtype=np.float64)
        blk = sub["block_nr"].to_numpy()
        sess_start = np.ones(len(sub), dtype=np.int64)
        sess_start[1:] = (blk[1:] != blk[:-1]).astype(np.int64)

        cb = sub["choice_blue"].to_numpy(dtype=np.float64)
        valid = np.isin(cb, [-1.0, 1.0])
        c_bin = (cb == 1.0).astype(np.float64)
        prev_c = np.zeros(len(sub), dtype=np.float64)
        prev_c[1:] = np.where(sess_start[1:] == 1, 0.0, cb[:-1])
        X_one = np.ones((len(sub), 1), dtype=np.float64)
        n_obs = int(valid.sum())

        def eval_fixed(tau_val, add_rep=False):
            y = _rc_filter_fixed(u, sess_start, float(tau_val))
            X = np.column_stack([X_one, y, prev_c]) if add_rep else np.column_stack([X_one, y])
            return _logistic_nll(X, c_bin, valid)

        grid_nlls = [eval_fixed(t)[0] for t in tau_grid]
        bi = int(np.argmin(grid_nlls))
        lo = tau_grid[max(0, bi - 1)]
        hi = tau_grid[min(len(tau_grid) - 1, bi + 1)]
        opt_f = optimize.minimize_scalar(lambda lt: eval_fixed(np.exp(lt))[0], bounds=(np.log(lo), np.log(hi)), method="bounded")
        tau_fixed = float(np.exp(opt_f.x))
        nll_fixed, beta_fixed, p_fixed = eval_fixed(tau_fixed)
        pred_fixed_all[idx_g[valid]] = p_fixed

        k_f = 3
        aic_fixed = 2.0 * nll_fixed + 2.0 * k_f
        bic_fixed = 2.0 * nll_fixed + k_f * np.log(n_obs)

        opt_fr = optimize.minimize_scalar(lambda lt: eval_fixed(np.exp(lt), add_rep=True)[0], bounds=(np.log(TAU_MIN), np.log(TAU_MAX)), method="bounded")
        nll_fixed_rep = float(opt_fr.fun)
        bic_fixed_rep = 2.0 * nll_fixed_rep + 4.0 * np.log(n_obs)

        vol_arr = sub["vol_idx"].to_numpy(dtype=np.int64)

        def eval_vol(log_taus, add_rep=False):
            t_arr = np.exp(np.clip(log_taus, np.log(TAU_MIN), np.log(TAU_MAX)))
            y = _rc_filter_regime(u, sess_start, vol_arr, t_arr)
            X = np.column_stack([X_one, y, prev_c]) if add_rep else np.column_stack([X_one, y])
            return _logistic_nll(X, c_bin, valid)

        best_vol = None
        for init_v in ([np.log(tau_fixed), np.log(tau_fixed)], [np.log(min(tau_fixed * 1.5, 60.0)), np.log(max(tau_fixed * 0.6, 1.5))]):
            res_v = optimize.minimize(
                lambda lt: eval_vol(lt)[0],
                init_v,
                method="Nelder-Mead",
                options={"maxiter": 200, "xatol": 1e-2, "fatol": 1e-3},
            )
            if best_vol is None or res_v.fun < best_vol[0]:
                t_pair = np.exp(np.clip(res_v.x, np.log(TAU_MIN), np.log(TAU_MAX)))
                best_vol = (float(res_v.fun), t_pair)

        nll_vol, t_vol_pair = best_vol
        _, beta_vol, p_vol = eval_vol(np.log(t_vol_pair))
        pred_vol_all[idx_g[valid]] = p_vol
        k_v = 4
        aic_vol = 2.0 * nll_vol + 2.0 * k_v
        bic_vol = 2.0 * nll_vol + k_v * np.log(n_obs)

        res_vr = optimize.minimize(
            lambda lt: eval_vol(lt, add_rep=True)[0],
            np.log(t_vol_pair),
            method="Nelder-Mead",
            options={"maxiter": 200, "xatol": 1e-2, "fatol": 1e-3},
        )
        bic_vol_rep = 2.0 * float(res_vr.fun) + 5.0 * np.log(n_obs)

        cond_arr = sub["cond_idx"].to_numpy(dtype=np.int64)

        def eval_4c(log_taus):
            t_arr = np.exp(np.clip(log_taus, np.log(TAU_MIN), np.log(TAU_MAX)))
            y = _rc_filter_regime(u, sess_start, cond_arr, t_arr)
            X = np.column_stack([X_one, y])
            return _logistic_nll(X, c_bin, valid)[0]

        t4_init = np.array([t_vol_pair[0], t_vol_pair[0], t_vol_pair[1], t_vol_pair[1]])
        res_4c = optimize.minimize(
            eval_4c,
            np.log(t4_init),
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX))] * 4,
            options={"maxiter": 250, "ftol": 1e-3},
        )
        nll_4c = float(res_4c.fun)
        t_lvln, t_lvhn, t_hvln, t_hvhn = np.exp(np.clip(res_4c.x, np.log(TAU_MIN), np.log(TAU_MAX)))
        k_4c = 6
        aic_4c = 2.0 * nll_4c + 2.0 * k_4c
        bic_4c = 2.0 * nll_4c + k_4c * np.log(n_obs)

        fit_rows.append(
            {
                "dataset": "OSF_tjuxc_human",
                "subject_id": str(pid),
                "n_trials": n_obs,
                "tau_fixed": tau_fixed,
                "beta_y": float(beta_fixed[1]),
                "nll_fixed": nll_fixed,
                "aic_fixed": aic_fixed,
                "bic_fixed": bic_fixed,
                "bic_fixed_rep": bic_fixed_rep,
                "tau_lv": float(t_vol_pair[0]),
                "tau_hv": float(t_vol_pair[1]),
                "nll_adapt_vol": nll_vol,
                "aic_adapt_vol": aic_vol,
                "bic_adapt_vol": bic_vol,
                "bic_vol_rep": bic_vol_rep,
                "tau_lvln": float(t_lvln),
                "tau_lvhn": float(t_lvhn),
                "tau_hvln": float(t_hvln),
                "tau_hvhn": float(t_hvhn),
                "nll_adapt_4c": nll_4c,
                "aic_adapt_4c": aic_4c,
                "bic_adapt_4c": bic_4c,
            }
        )

    fit_df = pd.DataFrame(fit_rows)
    df["p_rc_fixed"] = pred_fixed_all
    df["p_rc_vol"] = pred_vol_all
    rev = df[df["miniblock_nr"] >= 2].copy()
    rev["bias_emp"] = rev["true_blue_state"] * (rev["choice_blue"] - 0.0)
    rev["bias_sim_fixed"] = rev["true_blue_state"] * (2.0 * rev["p_rc_fixed"] - 1.0)
    rev["bias_sim_vol"] = rev["true_blue_state"] * (2.0 * rev["p_rc_vol"] - 1.0)

    mb_bins = [
        ("HV_15-16", (rev["volatility_cond"] == "HV") & (rev["L_block"] <= 16), 15),
        ("HV_17-19", (rev["volatility_cond"] == "HV") & (rev["L_block"] >= 17), 17),
        ("LV_30", (rev["volatility_cond"] == "LV") & (rev["L_block"] == 30), 30),
        ("LV_35", (rev["volatility_cond"] == "LV") & (rev["L_block"] == 35), 35),
    ]

    dc_tau = float(fit_df["tau_fixed"].median())
    curve_rows = []
    for lbl, mask, l_eval in mb_bins:
        sub_m = rev[mask]
        sub_d = sub_m[sub_m["pos_in_mb"] < l_eval]
        n_blks = int(sub_m[["participant_id", "block_nr", "miniblock_nr"]].drop_duplicates().shape[0])
        mean_l = float(sub_m.groupby(["participant_id", "block_nr", "miniblock_nr"])["L_block"].first().mean())

        tr_emp = sub_d.groupby(["participant_id", "pos_in_mb"])["bias_emp"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        tr_fix = sub_d.groupby(["participant_id", "pos_in_mb"])["bias_sim_fixed"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        tr_vol = sub_d.groupby(["participant_id", "pos_in_mb"])["bias_sim_vol"].mean().unstack().mean(axis=0).to_numpy(dtype=float)

        m_emp = _bode_metrics_from_halfcycle(tr_emp)
        m_fix = _bode_metrics_from_halfcycle(tr_fix)
        m_vol = _bode_metrics_from_halfcycle(tr_vol)
        omega_eff = float(np.pi / mean_l)
        gain_rc_analytic = float(1.0 / np.sqrt(1.0 + (omega_eff * dc_tau) ** 2))
        phase_rc_analytic = float(np.arctan(omega_eff * dc_tau))

        curve_rows.append(
            {
                "dataset": "OSF_tjuxc_human",
                "bin_label": lbl,
                "n_blocks": n_blks,
                "L_eval": int(l_eval),
                "L_mean": mean_l,
                "omega": omega_eff,
                "emp_amp_h1": m_emp["amp_h1"],
                "sim_amp_h1": m_fix["amp_h1"],
                "vol_sim_amp_h1": m_vol["amp_h1"],
                "emp_phase_rad": m_emp["phase_rad_h1"],
                "sim_phase_rad": m_fix["phase_rad_h1"],
                "vol_sim_phase_rad": m_vol["phase_rad_h1"],
                "rc_phase_analytic": phase_rc_analytic,
                "emp_lag_trials_h1": m_emp["lag_trials_h1"],
                "sim_lag_trials_h1": m_fix["lag_trials_h1"],
                "vol_sim_lag_trials_h1": m_vol["lag_trials_h1"],
                "rc_lag_trials_analytic": float(phase_rc_analytic / omega_eff),
                "emp_half_max_lag": m_emp["half_max_lag"],
                "sim_half_max_lag": m_fix["half_max_lag"],
                "emp_asymp_amp": m_emp["asymp_amp"],
                "sim_asymp_amp": m_fix["asymp_amp"],
                "gain_rc_analytic": gain_rc_analytic,
            }
        )

    cdf = pd.DataFrame(curve_rows).sort_values("omega")
    dc_est = float((cdf["sim_amp_h1"] / cdf["gain_rc_analytic"]).mean())
    cdf["emp_gain_norm"] = cdf["emp_amp_h1"] / dc_est
    cdf["sim_gain_norm"] = cdf["sim_amp_h1"] / dc_est
    cdf["vol_sim_gain_norm"] = cdf["vol_sim_amp_h1"] / dc_est

    r2_gain_fix = float(1.0 - np.sum((cdf["emp_gain_norm"] - cdf["sim_gain_norm"]) ** 2) / np.sum((cdf["emp_gain_norm"] - cdf["emp_gain_norm"].mean()) ** 2))
    r2_gain_vol = float(1.0 - np.sum((cdf["emp_gain_norm"] - cdf["vol_sim_gain_norm"]) ** 2) / np.sum((cdf["emp_gain_norm"] - cdf["emp_gain_norm"].mean()) ** 2))
    rmse_gain_fix = float(np.sqrt(np.mean((cdf["emp_gain_norm"] - cdf["sim_gain_norm"]) ** 2)))
    rmse_gain_vol = float(np.sqrt(np.mean((cdf["emp_gain_norm"] - cdf["vol_sim_gain_norm"]) ** 2)))
    rmse_phase_fix = float(np.sqrt(np.mean((cdf["emp_phase_rad"] - cdf["sim_phase_rad"]) ** 2)))
    rmse_phase_vol = float(np.sqrt(np.mean((cdf["emp_phase_rad"] - cdf["vol_sim_phase_rad"]) ** 2)))

    log_tau_ln = 0.5 * (np.log(fit_df["tau_lvln"]) + np.log(fit_df["tau_hvln"]))
    log_tau_hn = 0.5 * (np.log(fit_df["tau_lvhn"]) + np.log(fit_df["tau_hvhn"]))
    log_tau_lv_4c = 0.5 * (np.log(fit_df["tau_lvln"]) + np.log(fit_df["tau_lvhn"]))
    log_tau_hv_4c = 0.5 * (np.log(fit_df["tau_hvln"]) + np.log(fit_df["tau_hvhn"]))

    summary = {
        "n_subjects": int(len(fit_df)),
        "tau_fixed_median": float(fit_df["tau_fixed"].median()),
        "tau_fixed_iqr": float(fit_df["tau_fixed"].quantile(0.75) - fit_df["tau_fixed"].quantile(0.25)),
        "tau_lv_median": float(fit_df["tau_lv"].median()),
        "tau_hv_median": float(fit_df["tau_hv"].median()),
        "tau_4c_medians": {
            "LVLN": float(fit_df["tau_lvln"].median()),
            "LVHN": float(fit_df["tau_lvhn"].median()),
            "HVLN": float(fit_df["tau_hvln"].median()),
            "HVHN": float(fit_df["tau_hvhn"].median()),
        },
        "log_tau_lv_minus_hv": _paired_stats(np.log(fit_df["tau_lv"]) - np.log(fit_df["tau_hv"])),
        "log_tau_4c_vol_lv_minus_hv": _paired_stats(log_tau_lv_4c - log_tau_hv_4c),
        "log_tau_4c_noise_hn_minus_ln": _paired_stats(log_tau_hn - log_tau_ln),
        "delta_bic_fixed_minus_vol": _paired_stats(fit_df["bic_fixed"] - fit_df["bic_adapt_vol"]),
        "delta_aic_fixed_minus_vol": _paired_stats(fit_df["aic_fixed"] - fit_df["aic_adapt_vol"]),
        "delta_bic_fixed_minus_vol_with_rep": _paired_stats(fit_df["bic_fixed_rep"] - fit_df["bic_vol_rep"]),
        "delta_bic_fixed_minus_4c": _paired_stats(fit_df["bic_fixed"] - fit_df["bic_adapt_4c"]),
        "delta_aic_fixed_minus_4c": _paired_stats(fit_df["aic_fixed"] - fit_df["aic_adapt_4c"]),
        "bode_fit_metrics": {
            "dc_scale_est": dc_est,
            "r2_gain_fixed_rc": r2_gain_fix,
            "r2_gain_adaptive_vol": r2_gain_vol,
            "rmse_gain_fixed_rc": rmse_gain_fix,
            "rmse_gain_adaptive_vol": rmse_gain_vol,
            "rmse_phase_rad_fixed_rc": rmse_phase_fix,
            "rmse_phase_rad_adaptive_vol": rmse_phase_vol,
            "emp_gain_slope_vs_omega": float(np.polyfit(cdf["omega"], cdf["emp_gain_norm"], 1)[0]),
            "sim_fixed_gain_slope_vs_omega": float(np.polyfit(cdf["omega"], cdf["sim_gain_norm"], 1)[0]),
        },
        "bode_bins": cdf.to_dict(orient="records"),
    }
    return fit_df, cdf, summary


def main():
    OUT_FITS.parent.mkdir(parents=True, exist_ok=True)
    fit_ibl, curve_ibl, sum_ibl = run_ibl_track()
    fit_hum, curve_hum, sum_hum = run_human_tjuxc_track()

    pd.concat([fit_ibl, fit_hum], ignore_index=True).to_csv(OUT_FITS, index=False)
    pd.concat([curve_ibl, curve_hum], ignore_index=True).to_csv(OUT_CURVES, index=False)
    out = {"IBL_mouse": sum_ibl, "OSF_tjuxc_human": sum_hum}
    OUT_SUMMARY.write_text(json.dumps(out, indent=2))

    print(
        f"IBL (N={sum_ibl['n_mice']}): tau_fixed med={sum_ibl['tau_fixed_median']:.2f}, "
        f"tau_fast={sum_ibl['tau_fast_median']:.2f}, tau_slow={sum_ibl['tau_slow_median']:.2f} | "
        f"dBIC(Fixed-Split) mean={sum_ibl['delta_bic_fixed_minus_split']['mean']:.2f} "
        f"(p={sum_ibl['delta_bic_fixed_minus_split']['p_t']:.4g}, pos={sum_ibl['delta_bic_fixed_minus_split']['n_pos']}/{sum_ibl['n_mice']}) | "
        f"Bode R2_gain={sum_ibl['bode_fit_metrics']['r2_gain_emp_vs_sim']:.3f}, RMSE_phase={sum_ibl['bode_fit_metrics']['rmse_phase_rad_emp_vs_sim']:.3f} rad"
    )
    print(
        f"Human tjuxc (N={sum_hum['n_subjects']}): tau_fixed med={sum_hum['tau_fixed_median']:.2f}, "
        f"tau_LV={sum_hum['tau_lv_median']:.2f}, tau_HV={sum_hum['tau_hv_median']:.2f} "
        f"(log diff p={sum_hum['log_tau_lv_minus_hv']['p_t']:.4g}) | "
        f"dBIC(Fixed-Vol) mean={sum_hum['delta_bic_fixed_minus_vol']['mean']:.2f} "
        f"(p={sum_hum['delta_bic_fixed_minus_vol']['p_t']:.4g}, pos={sum_hum['delta_bic_fixed_minus_vol']['n_pos']}/{sum_hum['n_subjects']}) | "
        f"Bode R2_gain Fixed={sum_hum['bode_fit_metrics']['r2_gain_fixed_rc']:.3f} vs Vol={sum_hum['bode_fit_metrics']['r2_gain_adaptive_vol']:.3f}"
    )


if __name__ == "__main__":
    main()
