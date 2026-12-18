import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numba
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

IBL_PATH = Path("data/ibl_trials.parquet")
DANDI_PATH = Path("data/bode_paper/mouse_foraging_trials.parquet")
HANHOU_PATH = Path("data/bode_paper/mouse_hanhou_foraging.parquet")
TJUXC_PATH = Path("data/v4_datasets/tjuxc_reversal.parquet")
TJUXC_FITS_PATH = Path("outputs/tjuxc_free_beta_fits.csv")

OUT_JSON = Path("outputs/foraging_audits_summary.json")
OUT_AUDIT1_CSV = Path("outputs/foraging_audit1_hanhou_fits.csv")
OUT_AUDIT3_CSV = Path("outputs/foraging_audit3_ppc_curves.csv")
OUT_FIG_REC = Path("outputs/fig_foraging_audit_recovery.png")
OUT_FIG_PPC = Path("outputs/fig_foraging_audit_ppc.png")

TAU_MIN = 1.0
TAU_MAX = 100.0
PIN_HI = 99.0
PIN_LO = 1.01
CONTRAST_COLS = [-1.0, -0.25, -0.125, -0.0625, 0.0625, 0.125, 0.25, 1.0]
COND_NAMES = ["lowvol_lownoise", "lowvol_highnoise", "highvol_lownoise", "highvol_highnoise"]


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


@numba.njit
def _foraging_2port_filter(choice_sign, reward, sess_start, a_pos, a_neg, a_leak):
    n = len(choice_sign)
    y = np.zeros(n, dtype=np.float64)
    ql = 0.0
    qr = 0.0
    for i in range(n):
        if sess_start[i] == 1:
            ql = 0.0
            qr = 0.0
        y[i] = qr - ql
        c = choice_sign[i]
        r = reward[i]
        alpha = a_pos if r > 0.5 else a_neg
        if c > 0.0:
            qr = qr + alpha * (r - qr)
            ql = ql * (1.0 - a_leak)
        elif c < 0.0:
            ql = ql + alpha * (r - ql)
            qr = qr * (1.0 - a_leak)
    return y


@numba.njit
def _logistic_nll_nb(Xv, yv, l2=1e-4):
    """Fit binary logistic regression via damped Newton steps."""
    n, p_dim = Xv.shape
    beta = np.zeros(p_dim, dtype=np.float64)
    grad = np.zeros(p_dim, dtype=np.float64)
    hess = np.zeros((p_dim, p_dim), dtype=np.float64)
    for _ in range(18):
        for j in range(p_dim):
            grad[j] = l2 * beta[j]
            for k in range(p_dim):
                hess[j, k] = l2 if j == k else 0.0
        for i in range(n):
            z = 0.0
            for j in range(p_dim):
                z += Xv[i, j] * beta[j]
            if z > 20.0:
                z = 20.0
            elif z < -20.0:
                z = -20.0
            p = 1.0 / (1.0 + np.exp(-z))
            w = p * (1.0 - p)
            if w < 1e-8:
                w = 1e-8
            diff = p - yv[i]
            for j in range(p_dim):
                xij = Xv[i, j]
                grad[j] += xij * diff
                for k in range(j, p_dim):
                    hess[j, k] += w * xij * Xv[i, k]
        for j in range(p_dim):
            for k in range(j):
                hess[j, k] = hess[k, j]
        step = np.linalg.solve(hess, grad)
        max_step = 0.0
        for j in range(p_dim):
            beta[j] -= step[j]
            a_s = abs(step[j])
            if a_s > max_step:
                max_step = a_s
        if max_step < 1e-6:
            break
    nll = 0.0
    probs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        z = 0.0
        for j in range(p_dim):
            z += Xv[i, j] * beta[j]
        if z > 20.0:
            z = 20.0
        elif z < -20.0:
            z = -20.0
        p = 1.0 / (1.0 + np.exp(-z))
        probs[i] = p
        p_hi = p if p > 1e-12 else 1e-12
        p_lo = (1.0 - p) if (1.0 - p) > 1e-12 else 1e-12
        nll -= yv[i] * np.log(p_hi) + (1.0 - yv[i]) * np.log(p_lo)
    return nll, beta, probs


def _logistic_nll(X, y_bin, valid_mask, l2=1e-4):
    Xv = np.ascontiguousarray(X[valid_mask], dtype=np.float64)
    yv = np.ascontiguousarray(y_bin[valid_mask], dtype=np.float64)
    try:
        nll, beta, probs = _logistic_nll_nb(Xv, yv, l2)
        return float(nll), beta, probs
    except Exception:
        p_dim = Xv.shape[1]
        return float(len(yv) * np.log(2.0)), np.zeros(p_dim), np.full(len(yv), 0.5)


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


def _fit_1d_grid(eval_fn, tau_grid):
    vals = [eval_fn(t)[0] for t in tau_grid]
    bi = int(np.argmin(vals))
    lo = tau_grid[max(0, bi - 1)]
    hi = tau_grid[min(len(tau_grid) - 1, bi + 1)]
    opt = optimize.minimize_scalar(
        lambda lt: eval_fn(np.exp(lt))[0],
        bounds=(np.log(lo), np.log(hi)),
        method="bounded",
    )
    tau_opt = float(np.exp(opt.x))
    nll, beta, p = eval_fn(tau_opt)
    return tau_opt, float(nll), beta, p


def _fit_mouse_foraging_models(c_sign, rew, sess_start):
    """Fit RC_linear, RC_halfwave, RC_halfwave_fullLeak, RC_asym_free, and RC_linear_freeLeak."""
    valid = np.isin(c_sign, [-1.0, 1.0])
    c_bin = (c_sign == 1.0).astype(np.float64)
    n_obs = int(valid.sum())
    log_n = float(np.log(n_obs))
    X_one = np.ones((len(c_sign), 1), dtype=np.float64)
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 36)

    def eval_lin(t):
        a = 1.0 / float(t)
        y = _foraging_2port_filter(c_sign, rew, sess_start, a, a, a)
        return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)

    def eval_hw(t, leak_scale=0.5):
        a = 1.0 / float(t)
        y = _foraging_2port_filter(c_sign, rew, sess_start, a, 0.0, leak_scale * a)
        return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)

    def eval_asym(lt_pair):
        tp, tn = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
        ap = 1.0 / float(tp)
        an = 1.0 / float(tn)
        y = _foraging_2port_filter(c_sign, rew, sess_start, ap, an, 0.5 * (ap + an))
        return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)

    def eval_fl(lt_pair):
        t_up, t_lk = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
        a = 1.0 / float(t_up)
        al = 1.0 / float(t_lk)
        y = _foraging_2port_filter(c_sign, rew, sess_start, a, a, al)
        return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)

    tau_lin, nll_lin, b_lin, _ = _fit_1d_grid(eval_lin, tau_grid)
    tau_hw, nll_hw, b_hw, _ = _fit_1d_grid(lambda t: eval_hw(t, 0.5), tau_grid)
    tau_hw_full, nll_hw_full, b_hw_full, _ = _fit_1d_grid(lambda t: eval_hw(t, 1.0), tau_grid)

    bounds_2d = [(np.log(TAU_MIN), np.log(TAU_MAX)), (np.log(TAU_MIN), np.log(TAU_MAX))]
    best_a = None
    inits_a = [
        [np.log(tau_lin), np.log(tau_lin)],
        [np.log(tau_hw), np.log(TAU_MAX)],
        [np.log(max(tau_hw, 1.5)), np.log(20.0)],
        [np.log(max(tau_lin * 0.6, 1.2)), np.log(min(tau_lin * 2.0, 90.0))],
    ]
    for init_a in inits_a:
        res = optimize.minimize(
            lambda x: eval_asym(x)[0],
            init_a,
            method="Powell",
            bounds=bounds_2d,
            options={"maxiter": 260, "ftol": 1e-5},
        )
        if best_a is None or res.fun < best_a[0]:
            best_a = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))

    lt_a = np.log(best_a[1]).copy()
    for d in range(2):
        opt_c = optimize.minimize_scalar(
            lambda v: eval_asym([v if d == 0 else lt_a[0], v if d == 1 else lt_a[1]])[0],
            bounds=(np.log(TAU_MIN), np.log(TAU_MAX)),
            method="bounded",
        )
        if opt_c.fun < best_a[0]:
            lt_a[d] = float(opt_c.x)
            best_a = (float(opt_c.fun), np.exp(lt_a))

    nll_asym, (tau_pos_asym, tau_neg_asym) = best_a
    if nll_lin < nll_asym:
        nll_asym, tau_pos_asym, tau_neg_asym = nll_lin, tau_lin, tau_lin
    if nll_hw < nll_asym:
        # Check asym at upper bound tau_neg=100 where alpha_neg=0.01 approx 0
        nll_edge = eval_asym([np.log(tau_hw), np.log(TAU_MAX)])[0]
        if nll_edge <= nll_asym:
            nll_asym, tau_pos_asym, tau_neg_asym = float(nll_edge), tau_hw, TAU_MAX
    _, b_asym, _ = eval_asym(np.log([tau_pos_asym, tau_neg_asym]))

    best_fl = None
    inits_fl = [
        [np.log(tau_lin), np.log(tau_lin)],
        [np.log(tau_hw), np.log(min(tau_hw * 2.0, TAU_MAX))],
        [np.log(max(tau_lin * 0.7, 1.2)), np.log(min(tau_lin * 3.0, TAU_MAX))],
    ]
    for init_fl in inits_fl:
        res = optimize.minimize(
            lambda x: eval_fl(x)[0],
            init_fl,
            method="Powell",
            bounds=bounds_2d,
            options={"maxiter": 260, "ftol": 1e-5},
        )
        if best_fl is None or res.fun < best_fl[0]:
            best_fl = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))

    lt_fl = np.log(best_fl[1]).copy()
    for d in range(2):
        opt_c = optimize.minimize_scalar(
            lambda v: eval_fl([v if d == 0 else lt_fl[0], v if d == 1 else lt_fl[1]])[0],
            bounds=(np.log(TAU_MIN), np.log(TAU_MAX)),
            method="bounded",
        )
        if opt_c.fun < best_fl[0]:
            lt_fl[d] = float(opt_c.x)
            best_fl = (float(opt_c.fun), np.exp(lt_fl))

    nll_fl, (tau_upd_fl, tau_leak_fl) = best_fl
    if nll_lin < nll_fl:
        nll_fl, tau_upd_fl, tau_leak_fl = nll_lin, tau_lin, tau_lin
    _, b_fl, _ = eval_fl(np.log([tau_upd_fl, tau_leak_fl]))

    return {
        "n_trials": n_obs,
        "tau_linear": float(tau_lin),
        "beta0_linear": float(b_lin[0]),
        "beta_y_linear": float(b_lin[1]),
        "nll_linear": float(nll_lin),
        "aic_linear": float(2.0 * nll_lin + 2.0 * 3),
        "bic_linear": float(2.0 * nll_lin + 3.0 * log_n),
        "tau_halfwave": float(tau_hw),
        "beta0_halfwave": float(b_hw[0]),
        "beta_y_halfwave": float(b_hw[1]),
        "nll_halfwave": float(nll_hw),
        "aic_halfwave": float(2.0 * nll_hw + 2.0 * 3),
        "bic_halfwave": float(2.0 * nll_hw + 3.0 * log_n),
        "tau_halfwave_full": float(tau_hw_full),
        "beta0_halfwave_full": float(b_hw_full[0]),
        "beta_y_halfwave_full": float(b_hw_full[1]),
        "nll_halfwave_full": float(nll_hw_full),
        "aic_halfwave_full": float(2.0 * nll_hw_full + 2.0 * 3),
        "bic_halfwave_full": float(2.0 * nll_hw_full + 3.0 * log_n),
        "tau_pos_asym": float(tau_pos_asym),
        "tau_neg_asym": float(tau_neg_asym),
        "beta0_asym": float(b_asym[0]),
        "beta_y_asym": float(b_asym[1]),
        "nll_asym": float(nll_asym),
        "aic_asym": float(2.0 * nll_asym + 2.0 * 4),
        "bic_asym": float(2.0 * nll_asym + 4.0 * log_n),
        "tau_upd_freeLeak": float(tau_upd_fl),
        "tau_leak_freeLeak": float(tau_leak_fl),
        "beta0_freeLeak": float(b_fl[0]),
        "beta_y_freeLeak": float(b_fl[1]),
        "nll_freeLeak": float(nll_fl),
        "aic_freeLeak": float(2.0 * nll_fl + 2.0 * 4),
        "bic_freeLeak": float(2.0 * nll_fl + 4.0 * log_n),
    }


def _summarize_mouse_cohort(df_fits):
    m3 = ["linear", "halfwave", "asym"]
    m4 = ["linear", "halfwave", "asym", "freeLeak"]
    bics3 = df_fits[[f"bic_{m}" for m in m3]].to_numpy()
    bics4 = df_fits[[f"bic_{m}" for m in m4]].to_numpy()
    w3 = np.argmin(bics3, axis=1)
    w4 = np.argmin(bics4, axis=1)
    pxp3 = _vb_pxp(-0.5 * bics3)
    pxp4 = _vb_pxp(-0.5 * bics4)

    return {
        "n_mice": int(len(df_fits)),
        "sum_aic": {m: float(df_fits[f"aic_{m}"].sum()) for m in ["linear", "halfwave", "halfwave_full", "asym", "freeLeak"]},
        "sum_bic": {m: float(df_fits[f"bic_{m}"].sum()) for m in ["linear", "halfwave", "halfwave_full", "asym", "freeLeak"]},
        "bic_win_counts_3m": {m: int(np.sum(w3 == i)) for i, m in enumerate(m3)},
        "bic_win_counts_4m": {m: int(np.sum(w4 == i)) for i, m in enumerate(m4)},
        "pxp_3m": dict(zip(m3, pxp3["pxp"])),
        "pxp_4m": dict(zip(m4, pxp4["pxp"])),
        "pin_counts": {
            "tau_neg_asym_ge_99": int((df_fits["tau_neg_asym"] >= PIN_HI).sum()),
            "tau_halfwave_ge_99": int((df_fits["tau_halfwave"] >= PIN_HI).sum()),
            "tau_halfwave_le_1p01": int((df_fits["tau_halfwave"] <= PIN_LO).sum()),
            "tau_leak_freeLeak_ge_99": int((df_fits["tau_leak_freeLeak"] >= PIN_HI).sum()),
        },
        "tau_medians": {
            "tau_linear": float(df_fits["tau_linear"].median()),
            "tau_halfwave": float(df_fits["tau_halfwave"].median()),
            "tau_halfwave_iqr": [float(df_fits["tau_halfwave"].quantile(0.25)), float(df_fits["tau_halfwave"].quantile(0.75))],
            "tau_pos_asym": float(df_fits["tau_pos_asym"].median()),
            "tau_neg_asym": float(df_fits["tau_neg_asym"].median()),
            "tau_upd_freeLeak": float(df_fits["tau_upd_freeLeak"].median()),
            "tau_leak_freeLeak": float(df_fits["tau_leak_freeLeak"].median()),
        },
        "delta_bic_linear_minus_halfwave": _paired_stats(df_fits["bic_linear"] - df_fits["bic_halfwave"]),
        "delta_bic_asym_minus_halfwave": _paired_stats(df_fits["bic_asym"] - df_fits["bic_halfwave"]),
        "delta_bic_freeLeak_minus_halfwave": _paired_stats(df_fits["bic_freeLeak"] - df_fits["bic_halfwave"]),
        "delta_bic_halfwaveFull_minus_halfwave": _paired_stats(df_fits["bic_halfwave_full"] - df_fits["bic_halfwave"]),
    }


def run_audit1():
    hh = pd.read_parquet(HANHOU_PATH).sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    dn = pd.read_parquet(DANDI_PATH).sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)

    rows = []
    for ds_name, df in [("HanHou_Janelia", hh), ("DANDI_001767", dn)]:
        for mid, sub in df.groupby("mouse_id"):
            sub = sub.sort_values(["session_id", "trial_idx"])
            c_sign = np.ascontiguousarray(sub["choice"].to_numpy(dtype=np.float64))
            rew = np.ascontiguousarray(sub["reward"].to_numpy(dtype=np.float64))
            sids = sub["session_id"].to_numpy()
            sess_start = np.ones(len(sub), dtype=np.int64)
            sess_start[1:] = (sids[1:] != sids[:-1]).astype(np.int64)
            res = _fit_mouse_foraging_models(c_sign, rew, sess_start)
            assert res["nll_freeLeak"] <= res["nll_linear"] + 1e-3, f"Nesting failure freeLeak on {ds_name} {mid}"
            res["dataset"] = ds_name
            res["mouse_id"] = str(mid)
            rows.append(res)

    fits_df = pd.DataFrame(rows)
    fits_df.to_csv(OUT_AUDIT1_CSV, index=False)

    hh_sum = _summarize_mouse_cohort(fits_df[fits_df["dataset"] == "HanHou_Janelia"])
    dn_sum = _summarize_mouse_cohort(fits_df[fits_df["dataset"] == "DANDI_001767"])

    passed = (
        hh_sum["sum_bic"]["halfwave"] <= hh_sum["sum_bic"]["asym"]
        and hh_sum["pin_counts"]["tau_halfwave_ge_99"] == 0
        and hh_sum["pin_counts"]["tau_halfwave_le_1p01"] == 0
        and hh_sum["delta_bic_linear_minus_halfwave"]["mean"] > 0
    )
    return fits_df, {
        "verdict": "PASS" if passed else "FAIL",
        "HanHou_Janelia": hh_sum,
        "DANDI_001767_control": dn_sum,
    }


def _fit_tjuxc_array(u, sess_start, cb, cond_arr, vol_arr):
    """Fit M_fixed_sharedB, M_fixed_freeB, M_vol_freeB, and M_tunable_freeB to a 540-trial sequence."""
    valid = np.isin(cb, [-1.0, 1.0])
    c_bin = (cb == 1.0).astype(np.float64)
    n_obs = int(valid.sum())
    log_n = float(np.log(n_obs))
    ones = np.ones((len(u), 1), dtype=np.float64)
    cond_masks = [(cond_arr == c).astype(np.float64) for c in range(4)]
    vol_masks = [(vol_arr == v).astype(np.float64) for v in range(2)]
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 32)

    def make_X_shared(y):
        return np.column_stack([ones, y])

    def make_X_freeB(y):
        return np.column_stack([ones] + [y * m for m in cond_masks])

    def make_X_volB(y):
        return np.column_stack([ones] + [y * m for m in vol_masks])

    tau_fs, nll_fs, b_fs, _ = _fit_1d_grid(
        lambda t: _logistic_nll(make_X_shared(_rc_filter_fixed(u, sess_start, t)), c_bin, valid),
        tau_grid,
    )
    tau_ff, nll_ff, b_ff, _ = _fit_1d_grid(
        lambda t: _logistic_nll(make_X_freeB(_rc_filter_fixed(u, sess_start, t)), c_bin, valid),
        tau_grid,
    )

    # Pooled volatility model (2 taus, 2 betas)
    def eval_vol(lt_pair):
        t_arr = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
        y = _rc_filter_regime(u, sess_start, vol_arr, t_arr)
        return _logistic_nll(make_X_volB(y), c_bin, valid)

    init_vol = []
    for v in range(2):
        mv = valid & (vol_arr == v)
        tv, _, _, _ = _fit_1d_grid(
            lambda t: _logistic_nll(make_X_shared(_rc_filter_fixed(u, sess_start, t)), c_bin, mv),
            tau_grid,
        )
        init_vol.append(tv)

    best_vol = None
    for init_v in (np.log(init_vol), np.full(2, np.log(tau_fs))):
        res = optimize.minimize(
            lambda lt: eval_vol(lt)[0],
            init_v,
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX))] * 2,
            options={"maxiter": 260, "ftol": 1e-5},
        )
        if best_vol is None or res.fun < best_vol[0]:
            best_vol = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))

    lt_v = np.log(best_vol[1]).copy()
    for d in range(2):
        opt_c = optimize.minimize_scalar(
            lambda val: eval_vol([val if d == 0 else lt_v[0], val if d == 1 else lt_v[1]])[0],
            bounds=(np.log(TAU_MIN), np.log(TAU_MAX)),
            method="bounded",
        )
        if opt_c.fun < best_vol[0]:
            lt_v[d] = float(opt_c.x)
            best_vol = (float(opt_c.fun), np.exp(lt_v))

    nll_vol, taus_vol = best_vol
    if nll_fs < nll_vol:
        nll_vol, taus_vol = nll_fs, np.array([tau_fs, tau_fs])
    _, b_vol, _ = eval_vol(np.log(taus_vol))

    # Full 4-cell tunable model (4 taus, 4 betas)
    init_4 = []
    for c in range(4):
        mc = valid & (cond_arr == c)
        tc, _, _, _ = _fit_1d_grid(
            lambda t: _logistic_nll(make_X_shared(_rc_filter_fixed(u, sess_start, t)), c_bin, mc),
            tau_grid,
        )
        init_4.append(tc)
    init_4 = np.asarray(init_4, dtype=float)

    def eval_tf(log_taus):
        t_arr = np.exp(np.clip(log_taus, np.log(TAU_MIN), np.log(TAU_MAX)))
        y = _rc_filter_regime(u, sess_start, cond_arr, t_arr)
        return _logistic_nll(make_X_freeB(y), c_bin, valid)

    best_tf = None
    inits_tf = (
        np.log(init_4),
        np.full(4, np.log(tau_ff)),
        np.array([np.log(taus_vol[0]), np.log(taus_vol[0]), np.log(taus_vol[1]), np.log(taus_vol[1])]),
    )
    for init_lt in inits_tf:
        res = optimize.minimize(
            lambda lt: eval_tf(lt)[0],
            init_lt,
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX))] * 4,
            options={"maxiter": 220, "ftol": 1e-4},
        )
        if best_tf is None or res.fun < best_tf[0]:
            best_tf = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))

    lt_f = np.log(best_tf[1]).copy()
    for d in range(4):
        opt_c = optimize.minimize_scalar(
            lambda val: eval_tf(np.array([val if j == d else lt_f[j] for j in range(4)]))[0],
            bounds=(np.log(TAU_MIN), np.log(TAU_MAX)),
            method="bounded",
        )
        if opt_c.fun < best_tf[0]:
            lt_f[d] = float(opt_c.x)
            best_tf = (float(opt_c.fun), np.exp(lt_f))

    nll_tf, taus_tf = best_tf
    if nll_ff < nll_tf:
        nll_tf, taus_tf = nll_ff, np.full(4, tau_ff)
    if nll_vol < nll_tf:
        nll_tf = nll_vol
        taus_tf = np.array([taus_vol[0], taus_vol[0], taus_vol[1], taus_vol[1]])
    _, b_tf, _ = eval_tf(np.log(taus_tf))

    return {
        "tau_fs": float(tau_fs),
        "beta_fs": float(b_fs[1]),
        "bic_fs": float(2.0 * nll_fs + 3.0 * log_n),
        "tau_ff": float(tau_ff),
        "betas_ff": b_ff[1:5].tolist(),
        "bic_ff": float(2.0 * nll_ff + 6.0 * log_n),
        "tau_vol_lv": float(taus_vol[0]),
        "tau_vol_hv": float(taus_vol[1]),
        "betas_vol": b_vol[1:3].tolist(),
        "bic_vol": float(2.0 * nll_vol + 5.0 * log_n),
        "taus_tf": taus_tf.tolist(),
        "betas_tf": b_tf[1:5].tolist(),
        "bic_tf": float(2.0 * nll_tf + 9.0 * log_n),
    }


@numba.njit
def _sim_baited_nb(p_left, p_right, sess_start, p_r2, a_pos, a_neg, a_leak, beta0, beta_y, u1, u2, u3, u4):
    n = len(p_left)
    c_sign = np.zeros(n, dtype=np.float64)
    rew = np.zeros(n, dtype=np.float64)
    ql = 0.0
    qr = 0.0
    bait_l = 0
    bait_r = 0
    for i in range(n):
        if sess_start[i] == 1:
            ql = 0.0
            qr = 0.0
            bait_l = 0
            bait_r = 0
        if u1[i] < p_left[i]:
            bait_l = 1
        if u2[i] < p_right[i]:
            bait_r = 1
        z = beta0 + beta_y * (qr - ql)
        if z > 20.0:
            z = 20.0
        elif z < -20.0:
            z = -20.0
        p_r = 1.0 / (1.0 + np.exp(-z))
        choose_r = u3[i] < p_r
        c = 1.0 if choose_r else -1.0
        c_sign[i] = c
        if choose_r:
            has_rew = bait_r == 1
            bait_r = 0
        else:
            has_rew = bait_l == 1
            bait_l = 0
        r = (2.0 if u4[i] < p_r2 else 1.0) if has_rew else 0.0
        rew[i] = r
        alpha = a_pos if r > 0.5 else a_neg
        if c > 0.0:
            qr = qr + alpha * (r - qr)
            ql = ql * (1.0 - a_leak)
        else:
            ql = ql + alpha * (r - ql)
            qr = qr * (1.0 - a_leak)
    return c_sign, rew


def _simulate_baited_hanhou(p_left, p_right, sess_start, p_r2, tau_pos, tau_neg, a_leak, beta0, beta_y, rng):
    n = len(p_left)
    a_pos = 1.0 / tau_pos
    a_neg = 0.0 if np.isinf(tau_neg) else (1.0 / tau_neg)
    return _sim_baited_nb(
        p_left, p_right, sess_start, float(p_r2), float(a_pos), float(a_neg), float(a_leak),
        float(beta0), float(beta_y),
        rng.random(n), rng.random(n), rng.random(n), rng.random(n),
    )


def _safe_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    if np.sum(mask) < 5 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return {"pearson_r": np.nan, "spearman_r": np.nan, "n": int(np.sum(mask))}
    return {
        "pearson_r": float(stats.pearsonr(x[mask], y[mask])[0]),
        "spearman_r": float(stats.spearmanr(x[mask], y[mask])[0]),
        "n": int(np.sum(mask)),
    }


def run_audit2(hh_fits_df, n_rep=100, seed=42):
    rng = np.random.default_rng(seed)

    # Human tjuxc schedules and empirical IQR sampling
    tj_df = pd.read_parquet(TJUXC_PATH).sort_values(["participant_id", "block_nr", "trial_nr"]).reset_index(drop=True)
    cond_map = {name: i for i, name in enumerate(COND_NAMES)}
    tj_df["cond_idx"] = tj_df["block_cond"].map(cond_map).astype(np.int64)
    tj_df["vol_idx"] = (tj_df["volatility_cond"] == "HV").astype(np.int64)

    tj_schedules = []
    for _, sub in tj_df.groupby("participant_id"):
        sub = sub.sort_values(["block_nr", "trial_nr"])
        blk = sub["block_nr"].to_numpy()
        ss = np.ones(len(sub), dtype=np.int64)
        ss[1:] = (blk[1:] != blk[:-1]).astype(np.int64)
        tj_schedules.append((
            np.ascontiguousarray(sub["u_blue"].to_numpy(dtype=np.float64)),
            ss,
            np.ascontiguousarray(sub["cond_idx"].to_numpy(dtype=np.int64)),
            np.ascontiguousarray(sub["vol_idx"].to_numpy(dtype=np.int64)),
        ))

    emp_tj = pd.read_csv(TJUXC_FITS_PATH)
    clean_vol = emp_tj[(emp_tj["tau_vol_lv_freeB"] < PIN_HI) & (emp_tj["tau_vol_hv_freeB"] < PIN_HI)]
    iqr_fs_tau = emp_tj["tau_fixed_sharedB"].quantile([0.25, 0.75]).to_numpy()
    iqr_fs_beta = emp_tj["beta_fixed_sharedB"].clip(0.3, 8.0).quantile([0.25, 0.75]).to_numpy()
    iqr_ff_tau = emp_tj["tau_fixed_freeB"].quantile([0.25, 0.75]).to_numpy()
    iqr_ff_betas = [emp_tj[f"beta_ff_{c}"].clip(0.3, 8.0).quantile([0.25, 0.75]).to_numpy() for c in ["LVLN", "LVHN", "HVLN", "HVHN"]]
    iqr_vol_tlv = clean_vol["tau_vol_lv_freeB"].quantile([0.25, 0.75]).to_numpy()
    iqr_vol_dlt = (np.log(clean_vol["tau_vol_lv_freeB"]) - np.log(clean_vol["tau_vol_hv_freeB"])).quantile([0.25, 0.75]).to_numpy()
    iqr_vol_blv = clean_vol["beta_vol_lv_freeB"].clip(0.3, 8.0).quantile([0.25, 0.75]).to_numpy()
    iqr_vol_bhv = clean_vol["beta_vol_hv_freeB"].clip(0.3, 8.0).quantile([0.25, 0.75]).to_numpy()
    iqr_tf_taus = [emp_tj[emp_tj[f"tau_tf_{c}"] < PIN_HI][f"tau_tf_{c}"].quantile([0.25, 0.75]).to_numpy() for c in ["LVLN", "LVHN", "HVLN", "HVHN"]]
    iqr_tf_betas = [emp_tj[emp_tj[f"tau_tf_{c}"] < PIN_HI][f"beta_tf_{c}"].clip(0.3, 8.0).quantile([0.25, 0.75]).to_numpy() for c in ["LVLN", "LVHN", "HVLN", "HVHN"]]

    tj_gens = ["M_fixed_sharedB", "M_fixed_freeB", "M_vol_freeB", "M_tunable_freeB"]
    tj_conf = np.zeros((4, 4), dtype=int)
    tj_recs = []

    for gi, gname in enumerate(tj_gens):
        for i in range(n_rep):
            u, ss, cond_arr, vol_arr = tj_schedules[i % len(tj_schedules)]
            beta0 = float(rng.uniform(-0.25, 0.25))
            if gname == "M_fixed_sharedB":
                tau_t = float(np.exp(rng.uniform(np.log(iqr_fs_tau[0]), np.log(iqr_fs_tau[1]))))
                beta_t = float(rng.uniform(iqr_fs_beta[0], iqr_fs_beta[1]))
                y = _rc_filter_fixed(u, ss, tau_t)
                z = beta0 + beta_t * y
                t_lv_true, t_hv_true = tau_t, tau_t
                b_true_arr = [beta_t, beta_t, beta_t, beta_t]
            elif gname == "M_fixed_freeB":
                tau_t = float(np.exp(rng.uniform(np.log(iqr_ff_tau[0]), np.log(iqr_ff_tau[1]))))
                b_true_arr = [float(rng.uniform(lo, hi)) for lo, hi in iqr_ff_betas]
                y = _rc_filter_fixed(u, ss, tau_t)
                z = beta0 + np.array([b_true_arr[c] for c in cond_arr]) * y
                t_lv_true, t_hv_true = tau_t, tau_t
            elif gname == "M_vol_freeB":
                t_lv_true = float(np.exp(rng.uniform(np.log(iqr_vol_tlv[0]), np.log(iqr_vol_tlv[1]))))
                dlt_true = float(rng.uniform(iqr_vol_dlt[0], iqr_vol_dlt[1]))
                t_hv_true = float(np.clip(t_lv_true * np.exp(-dlt_true), 1.05, 80.0))
                b_lv = float(rng.uniform(iqr_vol_blv[0], iqr_vol_blv[1]))
                b_hv = float(rng.uniform(iqr_vol_bhv[0], iqr_vol_bhv[1]))
                y = _rc_filter_regime(u, ss, vol_arr, np.array([t_lv_true, t_hv_true]))
                z = beta0 + np.where(vol_arr == 0, b_lv, b_hv) * y
                b_true_arr = [b_lv, b_lv, b_hv, b_hv]
            else:
                taus_true = [float(np.exp(rng.uniform(np.log(lo), np.log(hi)))) for lo, hi in iqr_tf_taus]
                b_true_arr = [float(rng.uniform(lo, hi)) for lo, hi in iqr_tf_betas]
                y = _rc_filter_regime(u, ss, cond_arr, np.asarray(taus_true))
                z = beta0 + np.array([b_true_arr[c] for c in cond_arr]) * y
                t_lv_true = float(np.sqrt(taus_true[0] * taus_true[1]))
                t_hv_true = float(np.sqrt(taus_true[2] * taus_true[3]))

            p_sim = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            cb_sim = np.where(rng.random(len(u)) < p_sim, 1.0, -1.0)
            fit = _fit_tjuxc_array(u, ss, cb_sim, cond_arr, vol_arr)
            bics = [fit["bic_fs"], fit["bic_ff"], fit["bic_vol"], fit["bic_tf"]]
            win = int(np.argmin(bics))
            tj_conf[gi, win] += 1
            tj_recs.append({
                "gen": gname,
                "true_log_t_lv": float(np.log(t_lv_true)),
                "true_log_t_hv": float(np.log(t_hv_true)),
                "true_dlog_tau": float(np.log(t_lv_true) - np.log(t_hv_true)),
                "true_beta_lv": float(np.mean(b_true_arr[:2])),
                "true_beta_hv": float(np.mean(b_true_arr[2:])),
                "rec_fs_log_tau": float(np.log(fit["tau_fs"])),
                "rec_fs_beta": float(fit["beta_fs"]),
                "rec_ff_log_tau": float(np.log(fit["tau_ff"])),
                "rec_ff_betas": fit["betas_ff"],
                "rec_vol_log_t_lv": float(np.log(fit["tau_vol_lv"])),
                "rec_vol_log_t_hv": float(np.log(fit["tau_vol_hv"])),
                "rec_vol_dlog_tau": float(np.log(fit["tau_vol_lv"]) - np.log(fit["tau_vol_hv"])),
                "rec_vol_beta_lv": float(fit["betas_vol"][0]),
                "rec_vol_beta_hv": float(fit["betas_vol"][1]),
                "rec_tf_taus": fit["taus_tf"],
                "rec_tf_betas": fit["betas_tf"],
                "rec_tf_dlog_tau": float(0.5 * (np.log(fit["taus_tf"][0]) + np.log(fit["taus_tf"][1])) - 0.5 * (np.log(fit["taus_tf"][2]) + np.log(fit["taus_tf"][3]))),
                "win": tj_gens[win],
                "pin_vol": int(fit["tau_vol_lv"] >= PIN_HI or fit["tau_vol_hv"] >= PIN_HI),
                "pin_tf": int(any(t >= PIN_HI for t in fit["taus_tf"])),
            })

    tj_df_rec = pd.DataFrame(tj_recs)
    sub_fs = tj_df_rec[tj_df_rec["gen"] == "M_fixed_sharedB"]
    sub_ff = tj_df_rec[tj_df_rec["gen"] == "M_fixed_freeB"]
    sub_vol = tj_df_rec[tj_df_rec["gen"] == "M_vol_freeB"]
    sub_tf = tj_df_rec[tj_df_rec["gen"] == "M_tunable_freeB"]

    tj_summary = {
        "n_per_gen": int(n_rep),
        "generators": tj_gens,
        "confusion_matrix_bic": tj_conf.tolist(),
        "confusion_accuracy": float(np.trace(tj_conf) / np.sum(tj_conf)),
        "recovery": {
            "M_fixed_sharedB_log_tau": _safe_corr(sub_fs["true_log_t_lv"], sub_fs["rec_fs_log_tau"]),
            "M_fixed_sharedB_beta": _safe_corr(sub_fs["true_beta_lv"], sub_fs["rec_fs_beta"]),
            "M_fixed_freeB_log_tau": _safe_corr(sub_ff["true_log_t_lv"], sub_ff["rec_ff_log_tau"]),
            "M_vol_freeB_log_tau_lv": _safe_corr(sub_vol["true_log_t_lv"], sub_vol["rec_vol_log_t_lv"]),
            "M_vol_freeB_log_tau_hv": _safe_corr(sub_vol["true_log_t_hv"], sub_vol["rec_vol_log_t_hv"]),
            "M_vol_freeB_dlog_tau": _safe_corr(sub_vol["true_dlog_tau"], sub_vol["rec_vol_dlog_tau"]),
            "M_vol_freeB_beta_lv": _safe_corr(sub_vol["true_beta_lv"], sub_vol["rec_vol_beta_lv"]),
            "M_vol_freeB_beta_hv": _safe_corr(sub_vol["true_beta_hv"], sub_vol["rec_vol_beta_hv"]),
            "M_tunable_freeB_dlog_tau": _safe_corr(sub_tf["true_dlog_tau"], sub_tf["rec_tf_dlog_tau"]),
        },
        "crosstalk_check_M_fixed_freeB_fitted_with_M_vol_freeB": _paired_stats(sub_ff["rec_vol_dlog_tau"]),
        "boundary_pin_rates": {
            "M_vol_freeB_gen_pin_rate": float(sub_vol["pin_vol"].mean()),
            "M_tunable_freeB_gen_pin_rate": float(sub_tf["pin_tf"].mean()),
        },
    }

    # Mouse HanHou closed-loop recovery and 3x3 confusion matrix
    hh = pd.read_parquet(HANHOU_PATH).sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    hh_schedules = []
    for _, sub in hh.groupby("mouse_id"):
        sub = sub.sort_values(["session_id", "trial_idx"])
        sids = sub["session_id"].to_numpy()
        ss = np.ones(len(sub), dtype=np.int64)
        ss[1:] = (sids[1:] != sids[:-1]).astype(np.int64)
        pos_r = sub["reward"] > 0
        p_r2 = float((sub.loc[pos_r, "reward"] == 2.0).mean()) if pos_r.any() else 0.5
        hh_schedules.append((
            np.ascontiguousarray(sub["p_left"].to_numpy(dtype=np.float64)),
            np.ascontiguousarray(sub["p_right"].to_numpy(dtype=np.float64)),
            ss,
            p_r2,
        ))

    hh_emp = hh_fits_df[hh_fits_df["dataset"] == "HanHou_Janelia"]
    iqr_hh_lin_t = hh_emp["tau_linear"].quantile([0.25, 0.75]).to_numpy()
    iqr_hh_lin_b = hh_emp["beta_y_linear"].quantile([0.25, 0.75]).to_numpy()
    iqr_hh_hw_t = hh_emp["tau_halfwave"].quantile([0.25, 0.75]).to_numpy()
    iqr_hh_hw_b = hh_emp["beta_y_halfwave"].quantile([0.25, 0.75]).to_numpy()
    clean_fl = hh_emp[(hh_emp["tau_upd_freeLeak"] < PIN_HI) & (hh_emp["tau_leak_freeLeak"] < PIN_HI)]
    iqr_hh_fl_tu = (clean_fl["tau_upd_freeLeak"] if len(clean_fl) >= 3 else hh_emp["tau_upd_freeLeak"]).quantile([0.25, 0.75]).to_numpy()
    iqr_hh_fl_tl = (clean_fl["tau_leak_freeLeak"] if len(clean_fl) >= 3 else hh_emp["tau_leak_freeLeak"]).quantile([0.25, 0.75]).to_numpy()
    iqr_hh_fl_b = (clean_fl["beta_y_freeLeak"] if len(clean_fl) >= 3 else hh_emp["beta_y_freeLeak"]).quantile([0.25, 0.75]).to_numpy()

    hh_gens = ["RC_linear", "RC_halfwave", "RC_linear_freeLeak"]
    hh_conf3 = np.zeros((3, 3), dtype=int)
    hh_conf2 = np.zeros((2, 2), dtype=int)
    hh_recs = []

    for gi, gname in enumerate(hh_gens):
        for i in range(n_rep):
            pl, pr, ss, p_r2 = hh_schedules[i % len(hh_schedules)]
            beta0 = float(rng.uniform(-0.25, 0.25))
            if gname == "RC_linear":
                t_up = float(np.exp(rng.uniform(np.log(iqr_hh_lin_t[0]), np.log(iqr_hh_lin_t[1]))))
                t_dn = t_up
                a_lk = 1.0 / t_up
                b_y = float(rng.uniform(iqr_hh_lin_b[0], iqr_hh_lin_b[1]))
            elif gname == "RC_halfwave":
                t_up = float(np.exp(rng.uniform(np.log(iqr_hh_hw_t[0]), np.log(iqr_hh_hw_t[1]))))
                t_dn = np.inf
                a_lk = 0.5 / t_up
                b_y = float(rng.uniform(iqr_hh_hw_b[0], iqr_hh_hw_b[1]))
            else:
                t_up = float(np.exp(rng.uniform(np.log(iqr_hh_fl_tu[0]), np.log(iqr_hh_fl_tu[1]))))
                t_dn = t_up
                t_lk = float(np.exp(rng.uniform(np.log(iqr_hh_fl_tl[0]), np.log(iqr_hh_fl_tl[1]))))
                a_lk = 1.0 / t_lk
                b_y = float(rng.uniform(iqr_hh_fl_b[0], iqr_hh_fl_b[1]))

            c_sim, r_sim = _simulate_baited_hanhou(pl, pr, ss, p_r2, t_up, t_dn, a_lk, beta0, b_y, rng)
            fit = _fit_mouse_foraging_models(c_sim, r_sim, ss)
            bics3 = [fit["bic_linear"], fit["bic_halfwave"], fit["bic_freeLeak"]]
            win3 = int(np.argmin(bics3))
            hh_conf3[gi, win3] += 1
            if gi < 2:
                win2 = int(np.argmin([fit["bic_linear"], fit["bic_halfwave"]]))
                hh_conf2[gi, win2] += 1
            hh_recs.append({
                "gen": gname,
                "true_log_tau": float(np.log(t_up)),
                "true_beta": float(b_y),
                "rec_lin_log_tau": float(np.log(fit["tau_linear"])),
                "rec_lin_beta": float(fit["beta_y_linear"]),
                "rec_hw_log_tau": float(np.log(fit["tau_halfwave"])),
                "rec_hw_beta": float(fit["beta_y_halfwave"]),
                "rec_fl_log_tau": float(np.log(fit["tau_upd_freeLeak"])),
                "rec_fl_beta": float(fit["beta_y_freeLeak"]),
                "win3": hh_gens[win3],
                "pin_hw": int(fit["tau_halfwave"] >= PIN_HI or fit["tau_halfwave"] <= PIN_LO),
                "pin_fl": int(fit["tau_leak_freeLeak"] >= PIN_HI),
            })

    hh_df_rec = pd.DataFrame(hh_recs)
    sub_hl = hh_df_rec[hh_df_rec["gen"] == "RC_linear"]
    sub_hhw = hh_df_rec[hh_df_rec["gen"] == "RC_halfwave"]
    sub_hfl = hh_df_rec[hh_df_rec["gen"] == "RC_linear_freeLeak"]

    hh_summary = {
        "n_per_gen": int(n_rep),
        "generators": hh_gens,
        "confusion_matrix_2x2_bic": hh_conf2.tolist(),
        "confusion_accuracy_2x2": float(np.trace(hh_conf2) / np.sum(hh_conf2)),
        "confusion_matrix_3x3_bic": hh_conf3.tolist(),
        "confusion_accuracy_3x3": float(np.trace(hh_conf3) / np.sum(hh_conf3)),
        "recovery": {
            "RC_linear_log_tau": _safe_corr(sub_hl["true_log_tau"], sub_hl["rec_lin_log_tau"]),
            "RC_linear_beta": _safe_corr(sub_hl["true_beta"], sub_hl["rec_lin_beta"]),
            "RC_halfwave_log_tau": _safe_corr(sub_hhw["true_log_tau"], sub_hhw["rec_hw_log_tau"]),
            "RC_halfwave_beta": _safe_corr(sub_hhw["true_beta"], sub_hhw["rec_hw_beta"]),
            "RC_linear_freeLeak_log_tau": _safe_corr(sub_hfl["true_log_tau"], sub_hfl["rec_fl_log_tau"]),
            "RC_linear_freeLeak_beta": _safe_corr(sub_hfl["true_beta"], sub_hfl["rec_fl_beta"]),
        },
        "pin_rates": {
            "RC_halfwave_pin_rate": float(sub_hhw["pin_hw"].mean()),
            "RC_linear_freeLeak_pin_rate": float(sub_hfl["pin_fl"].mean()),
        },
    }
    return tj_df_rec, hh_df_rec, {"tjuxc": tj_summary, "hanhou": hh_summary}


def _extract_reversal_aligned_probs(sess_ids, blk_ids, pos_in_blk, target_side, choice_arr, t_min=-5, t_max=25):
    """Compute subject-level probability of choosing the post-reversal high side over t in [t_min, t_max]."""
    n = len(choice_arr)
    t_vals = np.arange(t_min, t_max + 1, dtype=int)
    n_t = len(t_vals)
    sums = np.zeros(n_t, dtype=np.float64)
    cnts = np.zeros(n_t, dtype=np.int64)

    rev_indices = np.where((pos_in_blk == 0) & (np.arange(n) > 0))[0]
    for r_idx in rev_indices:
        if sess_ids[r_idx] != sess_ids[r_idx - 1]:
            continue
        new_blk = blk_ids[r_idx]
        old_blk = blk_ids[r_idx - 1]
        new_target = target_side[r_idx]
        if new_target == 0.0:
            continue
        for ti, t_off in enumerate(t_vals):
            idx = r_idx + t_off
            if idx < 0 or idx >= n:
                continue
            if sess_ids[idx] != sess_ids[r_idx]:
                continue
            if t_off < 0 and blk_ids[idx] != old_blk:
                continue
            if t_off >= 0 and blk_ids[idx] != new_blk:
                continue
            ch = choice_arr[idx]
            if ch != -1.0 and ch != 1.0:
                continue
            sums[ti] += 1.0 if (ch == new_target) else 0.0
            cnts[ti] += 1

    out = np.full(n_t, np.nan, dtype=float)
    ok = cnts > 0
    out[ok] = sums[ok] / cnts[ok]
    return out


def _ppc_metrics(emp_curve, mod_curve):
    mask = np.isfinite(emp_curve) & np.isfinite(mod_curve)
    e = emp_curve[mask]
    m = mod_curve[mask]
    ss_res = float(np.sum((e - m) ** 2))
    ss_tot = float(np.sum((e - np.mean(e)) ** 2))
    return {
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "rmse": float(np.sqrt(np.mean((e - m) ** 2))),
        "pearson_r": float(stats.pearsonr(e, m)[0]),
    }


@numba.njit
def _sim_unbaited_nb(p_left, p_right, sess_start, alpha, beta0, beta_y, u1, u2):
    n = len(p_left)
    c_sign = np.zeros(n, dtype=np.float64)
    ql = 0.0
    qr = 0.0
    for i in range(n):
        if sess_start[i] == 1:
            ql = 0.0
            qr = 0.0
        z = beta0 + beta_y * (qr - ql)
        if z > 20.0:
            z = 20.0
        elif z < -20.0:
            z = -20.0
        p_r = 1.0 / (1.0 + np.exp(-z))
        choose_r = u1[i] < p_r
        c = 1.0 if choose_r else -1.0
        c_sign[i] = c
        p_rew = p_right[i] if choose_r else p_left[i]
        r = 1.0 if u2[i] < p_rew else 0.0
        if choose_r:
            qr = qr + alpha * (r - qr)
            ql = ql * (1.0 - alpha)
        else:
            ql = ql + alpha * (r - ql)
            qr = qr * (1.0 - alpha)
    return c_sign


def _simulate_unbaited_dandi(p_left, p_right, sess_start, tau, beta0, beta_y, rng):
    n = len(p_left)
    return _sim_unbaited_nb(
        p_left, p_right, sess_start, 1.0 / float(tau), float(beta0), float(beta_y),
        rng.random(n), rng.random(n),
    )


def run_audit3(hh_fits_df, n_sim=50, seed=101):
    rng = np.random.default_rng(seed)
    t_grid = np.arange(-5, 26, dtype=int)
    curve_rows = []
    summary = {"n_sim": int(n_sim), "window": [-5, 25]}

    # 1. IBL (RC_fixed)
    ibl = pd.read_parquet(IBL_PATH).sort_values(["eid", "trial_idx"]).reset_index(drop=True)
    ibl["pl"] = np.round(ibl["probabilityLeft"], 1)
    ibl = ibl[ibl["pl"].isin([0.2, 0.8])].copy().reset_index(drop=True)
    ibl["stim_side"] = np.where(ibl["contrastLeft"].notna(), 1.0, -1.0)
    cl_val = ibl["contrastLeft"].fillna(0.0).to_numpy(dtype=float)
    cr_val = ibl["contrastRight"].fillna(0.0).to_numpy(dtype=float)
    ibl["signed_contrast"] = np.where(ibl["contrastLeft"].notna(), cl_val, -cr_val)
    ibl["blk_id"] = ibl.groupby("eid")["pl"].transform(lambda s: (s != s.shift(1)).cumsum())
    ibl["pos_in_blk"] = ibl.groupby(["eid", "blk_id"]).cumcount()

    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 32)
    ibl_emp_mat, ibl_mod_mat = [], []
    for _, sub in ibl.groupby("subject"):
        sub = sub.sort_values(["eid", "trial_idx"])
        u = np.ascontiguousarray(sub["stim_side"].to_numpy(dtype=np.float64))
        eids = sub["eid"].to_numpy()
        ss = np.ones(len(sub), dtype=np.int64)
        ss[1:] = (eids[1:] != eids[:-1]).astype(np.int64)
        ch = sub["choice"].to_numpy(dtype=np.float64)
        valid = np.isin(ch, [-1.0, 1.0])
        c_bin = (ch == 1.0).astype(np.float64)
        sc = sub["signed_contrast"].to_numpy(dtype=np.float64)
        X_base = np.column_stack(
            [np.ones(len(sub))] + [(np.abs(sc - c) < 1e-4).astype(np.float64) for c in CONTRAST_COLS]
        )
        if int(valid.sum()) < 100:
            continue
        _, _, _, p_fit = _fit_1d_grid(
            lambda t: _logistic_nll(np.column_stack([X_base, _rc_filter_fixed(u, ss, t)]), c_bin, valid),
            tau_grid,
        )
        p_all = np.full(len(sub), np.nan)
        p_all[valid] = p_fit
        target = np.where(sub["pl"] == 0.8, 1.0, -1.0)
        blks = sub["blk_id"].to_numpy()
        pos = sub["pos_in_blk"].to_numpy()
        ibl_emp_mat.append(_extract_reversal_aligned_probs(eids, blks, pos, target, ch))
        sim_curves = []
        for _ in range(n_sim):
            ch_sim = np.where(rng.random(len(sub)) < np.where(np.isfinite(p_all), p_all, 0.5), 1.0, -1.0)
            ch_sim[~valid] = np.nan
            sim_curves.append(_extract_reversal_aligned_probs(eids, blks, pos, target, ch_sim))
        ibl_mod_mat.append(np.nanmean(sim_curves, axis=0))

    ibl_emp_arr = np.asarray(ibl_emp_mat)
    ibl_mod_arr = np.asarray(ibl_mod_mat)
    summary["IBL_RC_fixed"] = {
        "n_mice": int(len(ibl_emp_arr)),
        "metrics": _ppc_metrics(np.nanmean(ibl_emp_arr, axis=0), np.nanmean(ibl_mod_arr, axis=0)),
    }

    # 2. DANDI 001767 (RC_fixed closed-loop)
    dn = pd.read_parquet(DANDI_PATH).sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    dn_fits = hh_fits_df[hh_fits_df["dataset"] == "DANDI_001767"].set_index("mouse_id")
    dn_emp_mat, dn_mod_mat = [], []
    for mid, sub in dn.groupby("mouse_id"):
        sub = sub.sort_values(["session_id", "trial_idx"])
        row = dn_fits.loc[str(mid)]
        pl = sub["p_left"].to_numpy(dtype=np.float64)
        pr = sub["p_right"].to_numpy(dtype=np.float64)
        sids = sub["session_id"].to_numpy()
        ss = np.ones(len(sub), dtype=np.int64)
        ss[1:] = (sids[1:] != sids[:-1]).astype(np.int64)
        ch = sub["choice"].to_numpy(dtype=np.float64)
        blks = sub["block_id"].to_numpy()
        pos = sub["pos_in_block"].to_numpy()
        target = np.where(pr > pl, 1.0, np.where(pl > pr, -1.0, 0.0))
        dn_emp_mat.append(_extract_reversal_aligned_probs(sids, blks, pos, target, ch))
        sim_curves = []
        for _ in range(n_sim):
            ch_sim = _simulate_unbaited_dandi(pl, pr, ss, float(row["tau_linear"]), float(row["beta0_linear"]), float(row["beta_y_linear"]), rng)
            sim_curves.append(_extract_reversal_aligned_probs(sids, blks, pos, target, ch_sim))
        dn_mod_mat.append(np.nanmean(sim_curves, axis=0))

    dn_emp_arr = np.asarray(dn_emp_mat)
    dn_mod_arr = np.asarray(dn_mod_mat)
    summary["DANDI_RC_fixed"] = {
        "n_mice": int(len(dn_emp_arr)),
        "metrics": _ppc_metrics(np.nanmean(dn_emp_arr, axis=0), np.nanmean(dn_mod_arr, axis=0)),
    }

    # 3. HanHou Janelia (RC_halfwave vs RC_linear closed-loop baited)
    hh = pd.read_parquet(HANHOU_PATH).sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    hh_fits = hh_fits_df[hh_fits_df["dataset"] == "HanHou_Janelia"].set_index("mouse_id")
    hh_emp_mat, hh_hw_mat, hh_lin_mat = [], [], []
    for mid, sub in hh.groupby("mouse_id"):
        sub = sub.sort_values(["session_id", "trial_idx"])
        row = hh_fits.loc[str(mid)]
        pl = sub["p_left"].to_numpy(dtype=np.float64)
        pr = sub["p_right"].to_numpy(dtype=np.float64)
        sids = sub["session_id"].to_numpy()
        ss = np.ones(len(sub), dtype=np.int64)
        ss[1:] = (sids[1:] != sids[:-1]).astype(np.int64)
        ch = sub["choice"].to_numpy(dtype=np.float64)
        blks = sub["block_id"].to_numpy()
        pos = sub["pos_in_block"].to_numpy()
        target = np.where(pr > pl, 1.0, np.where(pl > pr, -1.0, 0.0))
        pos_r = sub["reward"] > 0
        p_r2 = float((sub.loc[pos_r, "reward"] == 2.0).mean()) if pos_r.any() else 0.5
        hh_emp_mat.append(_extract_reversal_aligned_probs(sids, blks, pos, target, ch))
        hw_sims, lin_sims = [], []
        for _ in range(n_sim):
            ch_hw, _ = _simulate_baited_hanhou(
                pl, pr, ss, p_r2,
                float(row["tau_halfwave"]), np.inf, 0.5 / float(row["tau_halfwave"]),
                float(row["beta0_halfwave"]), float(row["beta_y_halfwave"]), rng,
            )
            hw_sims.append(_extract_reversal_aligned_probs(sids, blks, pos, target, ch_hw))
            ch_lin, _ = _simulate_baited_hanhou(
                pl, pr, ss, p_r2,
                float(row["tau_linear"]), float(row["tau_linear"]), 1.0 / float(row["tau_linear"]),
                float(row["beta0_linear"]), float(row["beta_y_linear"]), rng,
            )
            lin_sims.append(_extract_reversal_aligned_probs(sids, blks, pos, target, ch_lin))
        hh_hw_mat.append(np.nanmean(hw_sims, axis=0))
        hh_lin_mat.append(np.nanmean(lin_sims, axis=0))

    hh_emp_arr = np.asarray(hh_emp_mat)
    hh_hw_arr = np.asarray(hh_hw_mat)
    hh_lin_arr = np.asarray(hh_lin_mat)
    summary["HanHou_Janelia"] = {
        "n_mice": int(len(hh_emp_arr)),
        "RC_halfwave": _ppc_metrics(np.nanmean(hh_emp_arr, axis=0), np.nanmean(hh_hw_arr, axis=0)),
        "RC_linear": _ppc_metrics(np.nanmean(hh_emp_arr, axis=0), np.nanmean(hh_lin_arr, axis=0)),
    }

    # 4. Human osf.io/tjuxc (M_fixed_freeB vs M_vol_freeB)
    tj = pd.read_parquet(TJUXC_PATH).sort_values(["participant_id", "block_nr", "trial_nr"]).reset_index(drop=True)
    cond_map = {name: i for i, name in enumerate(COND_NAMES)}
    tj["cond_idx"] = tj["block_cond"].map(cond_map).astype(np.int64)
    tj["vol_idx"] = (tj["volatility_cond"] == "HV").astype(np.int64)
    tj_emp_all, tj_ff_all, tj_vol_all = [], [], []
    tj_emp_lv, tj_ff_lv, tj_vol_lv = [], [], []
    tj_emp_hv, tj_ff_hv, tj_vol_hv = [], [], []

    for _, sub in tj.groupby("participant_id"):
        sub = sub.sort_values(["block_nr", "trial_nr"])
        u = np.ascontiguousarray(sub["u_blue"].to_numpy(dtype=np.float64))
        blk = sub["block_nr"].to_numpy()
        ss = np.ones(len(sub), dtype=np.int64)
        ss[1:] = (blk[1:] != blk[:-1]).astype(np.int64)
        cb = sub["choice_blue"].to_numpy(dtype=np.float64)
        valid = np.isin(cb, [-1.0, 1.0])
        c_bin = (cb == 1.0).astype(np.float64)
        cond_arr = sub["cond_idx"].to_numpy(dtype=np.int64)
        vol_arr = sub["vol_idx"].to_numpy(dtype=np.int64)
        ones = np.ones((len(sub), 1), dtype=np.float64)
        cond_masks = [(cond_arr == c).astype(np.float64) for c in range(4)]
        vol_masks = [(vol_arr == v).astype(np.float64) for v in range(2)]

        _, _, _, p_ff = _fit_1d_grid(
            lambda t: _logistic_nll(np.column_stack([ones] + [_rc_filter_fixed(u, ss, t) * m for m in cond_masks]), c_bin, valid),
            tau_grid,
        )
        # Fit M_vol_freeB cleanly using shared helper
        fit_res = _fit_tjuxc_array(u, ss, cb, cond_arr, vol_arr)
        y_vol = _rc_filter_regime(u, ss, vol_arr, np.array([fit_res["tau_vol_lv"], fit_res["tau_vol_hv"]]))
        _, _, p_vol = _logistic_nll(np.column_stack([ones] + [y_vol * m for m in vol_masks]), c_bin, valid)

        mb_id = sub["block_nr"].to_numpy() * 100 + sub["miniblock_nr"].to_numpy()
        pos_mb = sub.groupby(["block_nr", "miniblock_nr"]).cumcount().to_numpy()
        target = sub["true_blue_state"].to_numpy(dtype=np.float64)

        tj_emp_all.append(_extract_reversal_aligned_probs(blk, mb_id, pos_mb, target, cb))
        lv_mask = vol_arr == 0
        hv_mask = vol_arr == 1
        tj_emp_lv.append(_extract_reversal_aligned_probs(blk[lv_mask], mb_id[lv_mask], pos_mb[lv_mask], target[lv_mask], cb[lv_mask]))
        tj_emp_hv.append(_extract_reversal_aligned_probs(blk[hv_mask], mb_id[hv_mask], pos_mb[hv_mask], target[hv_mask], cb[hv_mask]))

        ff_all_s, vol_all_s = [], []
        ff_lv_s, vol_lv_s = [], []
        ff_hv_s, vol_hv_s = [], []
        for _ in range(n_sim):
            c_ff = np.where(rng.random(len(sub)) < p_ff, 1.0, -1.0)
            c_vl = np.where(rng.random(len(sub)) < p_vol, 1.0, -1.0)
            ff_all_s.append(_extract_reversal_aligned_probs(blk, mb_id, pos_mb, target, c_ff))
            vol_all_s.append(_extract_reversal_aligned_probs(blk, mb_id, pos_mb, target, c_vl))
            ff_lv_s.append(_extract_reversal_aligned_probs(blk[lv_mask], mb_id[lv_mask], pos_mb[lv_mask], target[lv_mask], c_ff[lv_mask]))
            vol_lv_s.append(_extract_reversal_aligned_probs(blk[lv_mask], mb_id[lv_mask], pos_mb[lv_mask], target[lv_mask], c_vl[lv_mask]))
            ff_hv_s.append(_extract_reversal_aligned_probs(blk[hv_mask], mb_id[hv_mask], pos_mb[hv_mask], target[hv_mask], c_ff[hv_mask]))
            vol_hv_s.append(_extract_reversal_aligned_probs(blk[hv_mask], mb_id[hv_mask], pos_mb[hv_mask], target[hv_mask], c_vl[hv_mask]))
        for ti in range(len(t_grid)):
            if any(np.isfinite(s[ti]) for s in ff_hv_s):
                pass
        ff_hv_mat = np.asarray(ff_hv_s)
        vol_hv_mat = np.asarray(vol_hv_s)
        ok_hv = np.any(np.isfinite(ff_hv_mat), axis=0)
        ff_hv_mean = np.full(len(t_grid), np.nan)
        vol_hv_mean = np.full(len(t_grid), np.nan)
        if ok_hv.any():
            ff_hv_mean[ok_hv] = np.nanmean(ff_hv_mat[:, ok_hv], axis=0)
            vol_hv_mean[ok_hv] = np.nanmean(vol_hv_mat[:, ok_hv], axis=0)
        tj_ff_all.append(np.nanmean(ff_all_s, axis=0))
        tj_vol_all.append(np.nanmean(vol_all_s, axis=0))
        tj_ff_lv.append(np.nanmean(ff_lv_s, axis=0))
        tj_vol_lv.append(np.nanmean(vol_lv_s, axis=0))
        tj_ff_hv.append(ff_hv_mean)
        tj_vol_hv.append(vol_hv_mean)

    def _col_nanmean(arr):
        ok = np.any(np.isfinite(arr), axis=0)
        out = np.full(arr.shape[1], np.nan, dtype=float)
        if ok.any():
            out[ok] = np.nanmean(arr[:, ok], axis=0)
        return out

    tj_emp_arr = np.asarray(tj_emp_all)
    tj_ff_arr = np.asarray(tj_ff_all)
    tj_vol_arr = np.asarray(tj_vol_all)
    tj_emp_lv_arr = np.asarray(tj_emp_lv)
    tj_ff_lv_arr = np.asarray(tj_ff_lv)
    tj_vol_lv_arr = np.asarray(tj_vol_lv)
    tj_emp_hv_arr = np.asarray(tj_emp_hv)
    tj_ff_hv_arr = np.asarray(tj_ff_hv)
    tj_vol_hv_arr = np.asarray(tj_vol_hv)

    summary["OSF_tjuxc"] = {
        "n_subjects": int(len(tj_emp_arr)),
        "all_M_fixed_freeB": _ppc_metrics(_col_nanmean(tj_emp_arr), _col_nanmean(tj_ff_arr)),
        "all_M_vol_freeB": _ppc_metrics(_col_nanmean(tj_emp_arr), _col_nanmean(tj_vol_arr)),
        "LV_M_fixed_freeB": _ppc_metrics(_col_nanmean(tj_emp_lv_arr), _col_nanmean(tj_ff_lv_arr)),
        "LV_M_vol_freeB": _ppc_metrics(_col_nanmean(tj_emp_lv_arr), _col_nanmean(tj_vol_lv_arr)),
        "HV_M_fixed_freeB": _ppc_metrics(_col_nanmean(tj_emp_hv_arr), _col_nanmean(tj_ff_hv_arr)),
        "HV_M_vol_freeB": _ppc_metrics(_col_nanmean(tj_emp_hv_arr), _col_nanmean(tj_vol_hv_arr)),
    }

    def _add_rows(ds_label, model_label, emp_m, mod_m):
        for ti, t in enumerate(t_grid):
            ev = emp_m[:, ti]
            mv = mod_m[:, ti]
            ok_e = np.isfinite(ev)
            ok_m = np.isfinite(mv)
            if not ok_e.any():
                continue
            em_mean = float(np.mean(ev[ok_e]))
            em_ci = float(1.96 * np.std(ev[ok_e], ddof=1) / np.sqrt(np.sum(ok_e))) if np.sum(ok_e) > 1 else 0.0
            mm_mean = float(np.mean(mv[ok_m]))
            mm_ci = float(1.96 * np.std(mv[ok_m], ddof=1) / np.sqrt(np.sum(ok_m))) if np.sum(ok_m) > 1 else 0.0
            curve_rows.append({
                "dataset": ds_label,
                "model": model_label,
                "t_from_rev": int(t),
                "emp_mean": em_mean,
                "emp_ci95": em_ci,
                "mod_mean": mm_mean,
                "mod_ci95": mm_ci,
                "n_valid": int(np.sum(ok_e)),
            })

    _add_rows("IBL", "RC_fixed", ibl_emp_arr, ibl_mod_arr)
    _add_rows("DANDI_001767", "RC_fixed", dn_emp_arr, dn_mod_arr)
    _add_rows("HanHou_Janelia", "RC_halfwave", hh_emp_arr, hh_hw_arr)
    _add_rows("HanHou_Janelia", "RC_linear", hh_emp_arr, hh_lin_arr)
    _add_rows("OSF_tjuxc_ALL", "M_fixed_freeB", tj_emp_arr, tj_ff_arr)
    _add_rows("OSF_tjuxc_ALL", "M_vol_freeB", tj_emp_arr, tj_vol_arr)
    _add_rows("OSF_tjuxc_LV", "M_fixed_freeB", tj_emp_lv_arr, tj_ff_lv_arr)
    _add_rows("OSF_tjuxc_LV", "M_vol_freeB", tj_emp_lv_arr, tj_vol_lv_arr)
    _add_rows("OSF_tjuxc_HV", "M_fixed_freeB", tj_emp_hv_arr, tj_ff_hv_arr)
    _add_rows("OSF_tjuxc_HV", "M_vol_freeB", tj_emp_hv_arr, tj_vol_hv_arr)

    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(OUT_AUDIT3_CSV, index=False)
    return curves_df, summary


def _plot_confusion(ax, mat, labels, title):
    row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
    pct = 100.0 * mat / row_sums
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Recovered (BIC Winner)", fontsize=9)
    ax.set_ylabel("True Generator", fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            col = "white" if pct[r, c] > 55 else "black"
            ax.text(c, r, f"{mat[r, c]}\n({pct[r, c]:.0f}%)", ha="center", va="center", color=col, fontsize=8)
    return im


def _plot_recovery_scatter(ax, x, y, r_val, xlabel, ylabel, title):
    ax.scatter(x, y, s=18, alpha=0.65, color="#1f77b4", edgecolors="none")
    lo = min(float(np.min(x)), float(np.min(y)))
    hi = max(float(np.max(x)), float(np.max(y)))
    pad = 0.08 * max(hi - lo, 0.2)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k--", lw=1.0, alpha=0.7)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(lo - pad, hi + pad)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, fontweight="bold")
    r_str = f"{r_val:.3f}".replace("-0.", "-.").replace("0.", ".", 1) if abs(r_val) < 1 else f"{r_val:.3f}"
    ax.text(0.05, 0.90, rf"$r$ = {r_str}", transform=ax.transAxes, fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.9))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def make_recovery_figure(tj_rec, hh_rec, audit2_sum):
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.2), constrained_layout=True)

    tj_labels = ["Fixed\nShared-β", "Fixed\nFree-β", "Pooled Vol\nFree-β", "Tunable\nFree-β"]
    _plot_confusion(
        axes[0, 0],
        np.asarray(audit2_sum["tjuxc"]["confusion_matrix_bic"]),
        tj_labels,
        f"A. McCoy–Lawson 4×4 BIC Confusion (Acc={100*audit2_sum['tjuxc']['confusion_accuracy']:.2f}%)",
    )

    sub_vol = tj_rec[tj_rec["gen"] == "M_vol_freeB"]
    sub_ff = tj_rec[tj_rec["gen"] == "M_fixed_freeB"]
    _plot_recovery_scatter(
        axes[0, 1],
        sub_vol["true_dlog_tau"].to_numpy(),
        sub_vol["rec_vol_dlog_tau"].to_numpy(),
        audit2_sum["tjuxc"]["recovery"]["M_vol_freeB_dlog_tau"]["pearson_r"],
        r"True $\Delta\ln\tau_{\mathrm{LV}-\mathrm{HV}}$",
        r"Recovered $\Delta\ln\tau_{\mathrm{LV}-\mathrm{HV}}$",
        "B. Pooled Vol Free-β Cutoff Shift Recovery",
    )
    axes[0, 1].set_xlim(-0.35, 1.05)
    axes[0, 1].set_ylim(-1.10, 1.45)
    axes[0, 1].text(0.05, 0.05, "1/100 pinned at y=4.44 (incl. in r)", transform=axes[0, 1].transAxes, fontsize=7.8, color="#555555")

    ct = audit2_sum["tjuxc"]["crosstalk_check_M_fixed_freeB_fitted_with_M_vol_freeB"]
    axes[0, 2].axhline(0.0, color="k", ls="--", lw=1.0)
    axes[0, 2].axhline(0.382, color="#d62728", ls=":", lw=1.4, label="Empirical shift (+0.382)")
    bp = axes[0, 2].boxplot(
        [sub_ff["rec_vol_dlog_tau"].to_numpy(), sub_vol["rec_vol_dlog_tau"].to_numpy()],
        tick_labels=["Gen: Fixed Free-β\n(True=0)", "Gen: Pooled Vol Free-β\n(True IQR>0)"],
        patch_artist=True,
        widths=0.45,
    )
    bp["boxes"][0].set_facecolor("#a6cee3")
    bp["boxes"][1].set_facecolor("#b2df8a")
    axes[0, 2].set_ylim(-1.15, 1.95)
    axes[0, 2].set_ylabel(r"Recovered $\Delta\ln\tau_{\mathrm{LV}-\mathrm{HV}}$", fontsize=9)
    axes[0, 2].set_title("C. β-to-τ Cross-Talk Check", fontsize=10, fontweight="bold")
    p_str = f"{ct['wilcoxon_p']:.3f}".replace("0.", ".", 1) if ct["wilcoxon_p"] < 1 else f"{ct['wilcoxon_p']:.3f}"
    axes[0, 2].text(0.04, 0.89, rf"Null mean = {ct['mean']:.3f}, $p$ = {p_str}", transform=axes[0, 2].transAxes,
                    fontsize=8.3, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc"))
    axes[0, 2].legend(loc="lower right", fontsize=8, frameon=True)
    axes[0, 2].spines["top"].set_visible(False)
    axes[0, 2].spines["right"].set_visible(False)

    hh_labels = ["Linear RC", "Half-Wave RC", "Free-Leak RC"]
    _plot_confusion(
        axes[1, 0],
        np.asarray(audit2_sum["hanhou"]["confusion_matrix_3x3_bic"]),
        hh_labels,
        f"D. Janelia 3×3 BIC Confusion (Lin vs. HW: {100*audit2_sum['hanhou']['confusion_accuracy_2x2']:.1f}%)",
    )

    sub_hw = hh_rec[hh_rec["gen"] == "RC_halfwave"]
    _plot_recovery_scatter(
        axes[1, 1],
        sub_hw["true_log_tau"].to_numpy(),
        sub_hw["rec_hw_log_tau"].to_numpy(),
        audit2_sum["hanhou"]["recovery"]["RC_halfwave_log_tau"]["pearson_r"],
        r"True $\ln\tau_+$",
        r"Recovered $\ln\tau_+$",
        r"E. Janelia Half-Wave RC $\ln\tau_+$ Recovery",
    )

    _plot_recovery_scatter(
        axes[1, 2],
        sub_hw["true_beta"].to_numpy(),
        sub_hw["rec_hw_beta"].to_numpy(),
        audit2_sum["hanhou"]["recovery"]["RC_halfwave_beta"]["pearson_r"],
        r"True $\beta_y$",
        r"Recovered $\beta_y$",
        r"F. Janelia Half-Wave RC $\beta_y$ Recovery",
    )

    fig.savefig(OUT_FIG_REC, dpi=300)
    plt.close(fig)


def make_ppc_figure(curves_df, audit3_sum):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.6), constrained_layout=True)

    # Panel A: IBL
    ax = axes[0, 0]
    sub = curves_df[curves_df["dataset"] == "IBL"]
    t = sub["t_from_rev"].to_numpy()
    ax.axvline(0, color="#666666", ls="--", lw=1.0)
    ax.fill_between(t, sub["emp_mean"] - sub["emp_ci95"], sub["emp_mean"] + sub["emp_ci95"], color="#222222", alpha=0.18)
    ax.plot(t, sub["emp_mean"], color="#111111", lw=2.0, label="Empirical Mice (N=50)")
    ax.plot(t, sub["mod_mean"], color="#1f77b4", lw=2.0, ls="--", label="RC_fixed PPC")
    m = audit3_sum["IBL_RC_fixed"]["metrics"]
    ax.set_title(f"A. IBL Sensory Prior Reversal (R2={m['r2']:.3f}, RMSE={m['rmse']:.3f})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trials Relative to Reversal")
    ax.set_ylabel("P(Choose New High-Prob Side)")
    ax.set_ylim(0.15, 0.92)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel B: DANDI 001767
    ax = axes[0, 1]
    sub = curves_df[curves_df["dataset"] == "DANDI_001767"]
    t = sub["t_from_rev"].to_numpy()
    ax.axvline(0, color="#666666", ls="--", lw=1.0)
    ax.fill_between(t, sub["emp_mean"] - sub["emp_ci95"], sub["emp_mean"] + sub["emp_ci95"], color="#222222", alpha=0.18)
    ax.plot(t, sub["emp_mean"], color="#111111", lw=2.0, label="Empirical Mice (N=49)")
    ax.plot(t, sub["mod_mean"], color="#2ca02c", lw=2.0, ls="--", label="RC_fixed Closed-Loop PPC")
    m = audit3_sum["DANDI_RC_fixed"]["metrics"]
    ax.set_title(f"B. DANDI 001767 Foraging (R2={m['r2']:.3f}, RMSE={m['rmse']:.3f})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trials Relative to Reversal")
    ax.set_ylabel("P(Choose New High-Prob Side)")
    ax.set_ylim(-0.02, 0.94)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel C: HanHou Janelia
    ax = axes[1, 0]
    sub_hw = curves_df[(curves_df["dataset"] == "HanHou_Janelia") & (curves_df["model"] == "RC_halfwave")]
    sub_ln = curves_df[(curves_df["dataset"] == "HanHou_Janelia") & (curves_df["model"] == "RC_linear")]
    t = sub_hw["t_from_rev"].to_numpy()
    ax.axvline(0, color="#666666", ls="--", lw=1.0)
    ax.fill_between(t, sub_hw["emp_mean"] - sub_hw["emp_ci95"], sub_hw["emp_mean"] + sub_hw["emp_ci95"], color="#222222", alpha=0.18)
    ax.plot(t, sub_hw["emp_mean"], color="#111111", lw=2.0, label="Empirical Mice (N=15)")
    m_hw = audit3_sum["HanHou_Janelia"]["RC_halfwave"]
    m_ln = audit3_sum["HanHou_Janelia"]["RC_linear"]
    ax.plot(t, sub_hw["mod_mean"], color="#d62728", lw=2.0, label=f"RC_halfwave (RMSE={m_hw['rmse']:.3f})")
    ax.plot(t, sub_ln["mod_mean"], color="#ff7f0e", lw=1.8, ls=":", label=f"RC_linear (RMSE={m_ln['rmse']:.3f})")
    ax.set_title(f"C. HanHou Sparse-Reward Baited (R2_hw={m_hw['r2']:.3f})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trials Relative to Reversal")
    ax.set_ylabel("P(Choose New High-Prob Side)")
    ax.set_ylim(0.15, 0.85)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Human osf.io/tjuxc LV vs HV
    ax = axes[1, 1]
    sub_lv_m = curves_df[(curves_df["dataset"] == "OSF_tjuxc_LV") & (curves_df["model"] == "M_vol_freeB")]
    sub_hv_m = curves_df[(curves_df["dataset"] == "OSF_tjuxc_HV") & (curves_df["model"] == "M_vol_freeB")]
    ax.axvline(0, color="#666666", ls="--", lw=1.0)
    t_lv = sub_lv_m["t_from_rev"].to_numpy()
    t_hv = sub_hv_m["t_from_rev"].to_numpy()
    ax.fill_between(t_lv, sub_lv_m["emp_mean"] - sub_lv_m["emp_ci95"], sub_lv_m["emp_mean"] + sub_lv_m["emp_ci95"], color="#1f77b4", alpha=0.14)
    ax.plot(t_lv, sub_lv_m["emp_mean"], color="#1f77b4", lw=2.0, label="Emp LV (L=35)")
    ax.plot(t_lv, sub_lv_m["mod_mean"], color="#1f77b4", lw=1.8, ls="--", label="M_vol LV PPC")
    ax.fill_between(t_hv, sub_hv_m["emp_mean"] - sub_hv_m["emp_ci95"], sub_hv_m["emp_mean"] + sub_hv_m["emp_ci95"], color="#d62728", alpha=0.14)
    ax.plot(t_hv, sub_hv_m["emp_mean"], color="#d62728", lw=2.0, label="Emp HV (L=17)")
    ax.plot(t_hv, sub_hv_m["mod_mean"], color="#d62728", lw=1.8, ls="--", label="M_vol HV PPC")
    m_lv = audit3_sum["OSF_tjuxc"]["LV_M_vol_freeB"]
    m_hv = audit3_sum["OSF_tjuxc"]["HV_M_vol_freeB"]
    ax.set_title(f"D. Human osf.io/tjuxc LV/HV (R2={m_lv['r2']:.3f}/{m_hv['r2']:.3f})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Trials Relative to Reversal")
    ax.set_ylabel("P(Choose New True State)")
    ax.set_ylim(0.10, 0.95)
    ax.legend(loc="lower right", fontsize=8.0, ncol=2, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(OUT_FIG_PPC, dpi=300)
    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        out_dir = OUT_JSON.parent
        tj_csv = out_dir / "foraging_audit2_tjuxc_recovery.csv"
        hh_csv = out_dir / "foraging_audit2_hanhou_recovery.csv"
        full = json.loads(OUT_JSON.read_text())
        if tj_csv.exists() and hh_csv.exists():
            tj_rec = pd.read_csv(tj_csv)
            hh_rec = pd.read_csv(hh_csv)
            a2_sum = full["audit2_recovery"]
        else:
            hh_fits_df = pd.read_csv(OUT_AUDIT1_CSV)
            tj_rec, hh_rec, a2_sum = run_audit2(hh_fits_df, n_rep=100, seed=42)
            tj_rec.to_csv(tj_csv, index=False)
            hh_rec.to_csv(hh_csv, index=False)
        make_recovery_figure(tj_rec, hh_rec, a2_sum)
        print("Plot-only regenerated fig_foraging_audit_recovery.png")
        return

    hh_fits_df, a1_sum = run_audit1()
    tj_rec, hh_rec, a2_sum = run_audit2(hh_fits_df, n_rep=100, seed=42)
    curves_df, a3_sum = run_audit3(hh_fits_df, n_sim=50, seed=101)

    make_recovery_figure(tj_rec, hh_rec, a2_sum)
    make_ppc_figure(curves_df, a3_sum)

    # Evaluate overall pass/fail verdicts per audit
    a2_tj_pass = (
        a2_sum["tjuxc"]["recovery"]["M_vol_freeB_dlog_tau"]["pearson_r"] >= 0.70
        and abs(a2_sum["tjuxc"]["crosstalk_check_M_fixed_freeB_fitted_with_M_vol_freeB"]["mean"]) < 0.15
    )
    a2_hh_pass = (
        a2_sum["hanhou"]["confusion_accuracy_2x2"] >= 0.90
        and a2_sum["hanhou"]["recovery"]["RC_halfwave_log_tau"]["pearson_r"] >= 0.80
    )
    a3_pass = (
        a3_sum["IBL_RC_fixed"]["metrics"]["r2"] >= 0.90
        and a3_sum["DANDI_RC_fixed"]["metrics"]["r2"] >= 0.90
        and a3_sum["HanHou_Janelia"]["RC_halfwave"]["r2"] >= 0.85
        and a3_sum["OSF_tjuxc"]["all_M_vol_freeB"]["r2"] >= 0.90
    )

    full_summary = {
        "audit1_halfwave": a1_sum,
        "audit2_recovery": {
            "verdict_tjuxc": "PASS" if a2_tj_pass else "FAIL",
            "verdict_hanhou": "PASS" if a2_hh_pass else "FAIL",
            **a2_sum,
        },
        "audit3_ppc": {
            "verdict": "PASS" if a3_pass else "FAIL",
            **a3_sum,
        },
    }
    OUT_JSON.write_text(json.dumps(full_summary, indent=2))
    print(
        f"Audits complete | A1={a1_sum['verdict']} | "
        f"A2_tj={full_summary['audit2_recovery']['verdict_tjuxc']} "
        f"A2_hh={full_summary['audit2_recovery']['verdict_hanhou']} | "
        f"A3={full_summary['audit3_ppc']['verdict']}"
    )


if __name__ == "__main__":
    main()
