import json
from pathlib import Path

import numba
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

IBL_PATH = Path("data/ibl_trials.parquet")
TJUXC_PATH = Path("data/v4_datasets/tjuxc_reversal.parquet")
EXP1_TRIALS = Path("data/bode_paper/gagne_exp1_trials.parquet")
EXP1_SUBJS = Path("data/bode_paper/gagne_exp1_subjects.parquet")
EXP2_TRIALS = Path("data/bode_paper/gagne_exp2_trials.parquet")
EXP2_SUBJS = Path("data/bode_paper/gagne_exp2_subjects.parquet")

ACT4_EXP1 = Path("outputs/act4_exp1_fits.csv")
ACT4_EXP2 = Path("outputs/act4_exp2_fits.csv")

OUT_A1_E1 = Path("outputs/audit1_benchmarks_exp1.csv")
OUT_A1_E2 = Path("outputs/audit1_benchmarks_exp2.csv")
OUT_A2_REC = Path("outputs/audit2_recovery.csv")
OUT_A2_XTALK = Path("outputs/audit2_crosstalk.csv")
OUT_SUMMARY = Path("outputs/audits_summary.json")

TAU_MIN = 1.0
TAU_MAX = 100.0


@numba.njit
def _rc_prob_fixed(u, tau):
    n = len(u)
    p = np.empty(n, dtype=np.float64)
    alpha = 1.0 / tau
    curr = 0.5
    for i in range(n):
        p[i] = curr
        curr = curr + alpha * (u[i] - curr)
    return p


@numba.njit
def _rc_prob_regime(u, regime, tau_arr):
    n = len(u)
    p = np.empty(n, dtype=np.float64)
    curr = 0.5
    for i in range(n):
        p[i] = curr
        curr = curr + (1.0 / tau_arr[regime[i]]) * (u[i] - curr)
    return p


@numba.njit
def _rc_filter_fixed_1d(u, sess_start, tau):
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
def _rc_filter_regime_1d(u, sess_start, regime, tau_arr):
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
def _hgf3_binary(u, omega2, kappa, omega3=-6.0):
    n = len(u)
    p_hat = np.empty(n, dtype=np.float64)
    sa2_trace = np.empty(n, dtype=np.float64)
    mu2 = 0.0
    sa2 = 0.5
    mu3 = 1.0
    sa3 = 1.0
    theta = np.exp(omega3)
    for i in range(n):
        m1_hat = 1.0 / (1.0 + np.exp(-mu2))
        if m1_hat < 1e-4:
            m1_hat = 1e-4
        elif m1_hat > 1.0 - 1e-4:
            m1_hat = 1.0 - 1e-4
        p_hat[i] = m1_hat
        sa2_trace[i] = sa2

        vol_step = np.exp(min(max(kappa * mu3 + omega2, -12.0), 4.0))
        sa2_hat = sa2 + vol_step
        pi2_hat = 1.0 / max(sa2_hat, 1e-5)
        pi1_hat = 1.0 / (m1_hat * (1.0 - m1_hat))
        pi2 = pi2_hat + 1.0 / pi1_hat
        sa2_new = 1.0 / max(pi2, 1e-5)
        da1 = u[i] - m1_hat
        mu2_new = mu2 + sa2_new * da1
        if mu2_new > 8.0:
            mu2_new = 8.0
        elif mu2_new < -8.0:
            mu2_new = -8.0

        w2 = vol_step / max(sa2_hat, 1e-5)
        r2 = 2.0 * w2 - 1.0
        da2 = (sa2_new + (mu2_new - mu2) ** 2) / max(sa2_hat, 1e-5) - 1.0
        pi3_hat = 1.0 / max(sa3 + theta, 1e-5)
        pi3 = pi3_hat + 0.5 * (kappa * kappa) * w2 * (w2 + r2 * da2)
        if pi3 < 1e-3:
            pi3 = 1e-3
        sa3_new = 1.0 / pi3
        if sa3_new > 25.0:
            sa3_new = 25.0
        mu3_new = mu3 + sa3_new * 0.5 * kappa * w2 * da2
        if mu3_new > 6.0:
            mu3_new = 6.0
        elif mu3_new < -6.0:
            mu3_new = -6.0

        mu2 = mu2_new
        sa2 = sa2_new
        mu3 = mu3_new
        sa3 = sa3_new
    return p_hat, sa2_trace


@numba.njit
def _mos_action_tracker(choice_raw, alpha_act):
    n = len(choice_raw)
    q1 = np.empty(n, dtype=np.float64)
    curr = 0.5
    for i in range(n):
        q1[i] = curr
        c = choice_raw[i]
        if c >= 0.0:
            curr = curr + alpha_act * (c - curr)
    return q1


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


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def _mos_nll_from_p(p_g, c_raw, c_bin, valid, mg, mb, alpha_act, beta, l_mo, l_ha):
    q_ha = _mos_action_tracker(c_raw, alpha_act)
    eu_diff = p_g * mg - (1.0 - p_g) * mb
    pi_eu = _sigmoid(beta * eu_diff)
    pi_mo = _sigmoid(beta * (mg - mb))
    logits_w = np.array([0.0, l_mo, l_ha], dtype=np.float64)
    logits_w -= np.max(logits_w)
    w = np.exp(logits_w)
    w /= np.sum(w)
    pi = w[0] * pi_eu + w[1] * pi_mo + w[2] * q_ha
    pv = np.clip(pi[valid], 1e-12, 1.0 - 1e-12)
    yv = c_bin[valid]
    nll = float(-np.sum(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))
    return nll, w


def _fit_5_models_gagne(sub):
    u = sub["green_outcome"].to_numpy(dtype=np.float64)
    c_raw_orig = sub["choice"].to_numpy(dtype=np.float64)
    valid = np.isfinite(c_raw_orig)
    c_bin = np.where(valid, c_raw_orig, 0.0)
    c_for_act = np.where(valid, c_raw_orig, -1.0)
    mg = sub["green_mag"].to_numpy(dtype=np.float64)
    mb = sub["blue_mag"].to_numpy(dtype=np.float64)
    dm = mg - mb
    s_val = 1.0 if sub["valence"].iloc[0] == "gain" else -1.0
    vol_arr = (sub["block"].to_numpy() == "volatile").astype(np.int64)
    ones = np.ones(len(u), dtype=np.float64)
    n_obs = int(valid.sum())

    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 28)

    def eval_fixed(t):
        p_g = _rc_prob_fixed(u, float(t))
        X = np.column_stack([ones, s_val * (2.0 * p_g - 1.0), dm])
        return _logistic_nll(X, c_bin, valid)

    bi = int(np.argmin([eval_fixed(t)[0] for t in tau_grid]))
    opt_f = optimize.minimize_scalar(
        lambda lt: eval_fixed(np.exp(lt))[0],
        bounds=(np.log(tau_grid[max(0, bi - 1)]), np.log(tau_grid[min(len(tau_grid) - 1, bi + 1)])),
        method="bounded",
    )
    tau_f = float(np.exp(opt_f.x))
    nll_f, beta_f, _ = eval_fixed(tau_f)

    def eval_tun(lt_pair):
        t_arr = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
        p_g = _rc_prob_regime(u, vol_arr, t_arr)
        X = np.column_stack([ones, s_val * (2.0 * p_g - 1.0), dm])
        return _logistic_nll(X, c_bin, valid)

    best_t = None
    for init_t in ([np.log(tau_f), np.log(tau_f)], [np.log(min(tau_f * 1.4, 60.0)), np.log(max(tau_f * 0.65, 1.3))]):
        res = optimize.minimize(lambda x: eval_tun(x)[0], init_t, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-2, "fatol": 1e-3})
        if best_t is None or res.fun < best_t[0]:
            best_t = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_t, (tau_s, tau_v) = best_t

    def eval_hgf(params):
        om2 = float(np.clip(params[0], -8.0, 0.0))
        kap = float(np.clip(params[1], 0.05, 2.5))
        p_g, _ = _hgf3_binary(u, om2, kap)
        X = np.column_stack([ones, s_val * (2.0 * p_g - 1.0), dm])
        return _logistic_nll(X, c_bin, valid)[0]

    best_h = None
    for om_g in (-6.0, -4.0, -2.0, -0.8):
        for kap_g in (0.3, 1.0):
            val = eval_hgf((om_g, kap_g))
            if best_h is None or val < best_h[0]:
                best_h = (val, np.array([om_g, kap_g]))
    res_h = optimize.minimize(
        eval_hgf,
        best_h[1],
        method="Powell",
        bounds=[(-8.0, 0.0), (0.05, 2.5)],
        options={"maxiter": 180, "ftol": 1e-3},
    )
    nll_h = float(res_h.fun)
    om2_h, kap_h = float(np.clip(res_h.x[0], -8.0, 0.0)), float(np.clip(res_h.x[1], 0.05, 2.5))

    def eval_mos(params):
        lt, la, lb, lmo, lha = params
        tau_m = float(np.exp(np.clip(lt, np.log(TAU_MIN), np.log(TAU_MAX))))
        a_act = float(_sigmoid(la))
        beta_m = float(np.exp(np.clip(lb, -2.0, 3.5)))
        lmo_c = float(np.clip(lmo, -6.0, 6.0))
        lha_c = float(np.clip(lha, -6.0, 6.0))
        p_g = _rc_prob_fixed(u, tau_m)
        return _mos_nll_from_p(p_g, c_for_act, c_bin, valid, mg, mb, a_act, beta_m, lmo_c, lha_c)[0]

    best_m = None
    for init_m in (
        [np.log(tau_f), 0.0, 1.2, 0.0, -1.0],
        [np.log(4.0), -1.0, 0.5, 1.5, -0.5],
        [np.log(12.0), 0.5, 2.0, -1.0, 0.5],
    ):
        res_m = optimize.minimize(
            eval_mos,
            init_m,
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX)), (-5.0, 5.0), (-2.0, 3.5), (-6.0, 6.0), (-6.0, 6.0)],
            options={"maxiter": 260, "ftol": 1e-3},
        )
        if best_m is None or res_m.fun < best_m[0]:
            best_m = (float(res_m.fun), res_m.x)
    nll_m, xm = best_m
    tau_m = float(np.exp(np.clip(xm[0], np.log(TAU_MIN), np.log(TAU_MAX))))
    a_act_m = float(_sigmoid(xm[1]))
    beta_mos = float(np.exp(np.clip(xm[2], -2.0, 3.5)))
    _, w_mos = _mos_nll_from_p(_rc_prob_fixed(u, tau_m), c_for_act, c_bin, valid, mg, mb, a_act_m, beta_mos, float(np.clip(xm[3], -6, 6)), float(np.clip(xm[4], -6, 6)))

    def eval_mos_tun(params):
        lts, ltv, la, lb, lmo, lha = params
        t_arr = np.exp(np.clip([lts, ltv], np.log(TAU_MIN), np.log(TAU_MAX)))
        a_act = float(_sigmoid(la))
        beta_mt = float(np.exp(np.clip(lb, -2.0, 3.5)))
        p_g = _rc_prob_regime(u, vol_arr, t_arr)
        return _mos_nll_from_p(p_g, c_for_act, c_bin, valid, mg, mb, a_act, beta_mt, float(np.clip(lmo, -6, 6)), float(np.clip(lha, -6, 6)))[0]

    init_mt = np.array([np.log(tau_s), np.log(tau_v), xm[1], xm[2], xm[3], xm[4]])
    init_mt2 = np.array([np.log(tau_m), np.log(tau_m), xm[1], xm[2], xm[3], xm[4]])
    best_mt = None
    for im in (init_mt, init_mt2):
        res_mt = optimize.minimize(
            eval_mos_tun,
            im,
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX))] * 2 + [(-5.0, 5.0), (-2.0, 3.5), (-6.0, 6.0), (-6.0, 6.0)],
            options={"maxiter": 280, "ftol": 1e-3},
        )
        if best_mt is None or res_mt.fun < best_mt[0]:
            best_mt = (float(res_mt.fun), res_mt.x)
    nll_mt, xmt = best_mt
    tau_mt_s, tau_mt_v = np.exp(np.clip(xmt[:2], np.log(TAU_MIN), np.log(TAU_MAX)))

    log_n = np.log(n_obs)
    return {
        "MID": str(sub["MID"].iloc[0]),
        "valence": str(sub["valence"].iloc[0]),
        "n_trials": n_obs,
        "tau_fixed": tau_f,
        "tau_stable": float(tau_s),
        "tau_volatile": float(tau_v),
        "delta_log_tau": float(np.log(tau_s) - np.log(tau_v)),
        "beta_p": float(beta_f[1]),
        "nll_fixed": nll_f,
        "aic_fixed": 2.0 * nll_f + 8.0,
        "bic_fixed": 2.0 * nll_f + 4.0 * log_n,
        "nll_tunable": nll_t,
        "aic_tunable": 2.0 * nll_t + 10.0,
        "bic_tunable": 2.0 * nll_t + 5.0 * log_n,
        "hgf_omega2": om2_h,
        "hgf_kappa": kap_h,
        "nll_hgf": nll_h,
        "aic_hgf": 2.0 * nll_h + 10.0,
        "bic_hgf": 2.0 * nll_h + 5.0 * log_n,
        "mos_tau": tau_m,
        "mos_alpha_act": a_act_m,
        "mos_beta": beta_mos,
        "w_eu": float(w_mos[0]),
        "w_mo": float(w_mos[1]),
        "w_ha": float(w_mos[2]),
        "nll_mos": nll_m,
        "aic_mos": 2.0 * nll_m + 10.0,
        "bic_mos": 2.0 * nll_m + 5.0 * log_n,
        "mos_tun_tau_sta": float(tau_mt_s),
        "mos_tun_tau_vol": float(tau_mt_v),
        "mos_tun_delta_log_tau": float(np.log(tau_mt_s) - np.log(tau_mt_v)),
        "nll_mos_tun": nll_mt,
        "aic_mos_tun": 2.0 * nll_mt + 12.0,
        "bic_mos_tun": 2.0 * nll_mt + 6.0 * log_n,
    }


def _vb_pxp(log_evid_matrix, n_mc=50000, seed=7):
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

    g_nk_null = np.full((n_subj, k_mod), 1.0 / k_mod)
    f_h1 = float(
        np.sum(g_nk * (L + (special.digamma(alpha) - special.digamma(np.sum(alpha)))[None, :] - np.log(np.maximum(g_nk, 1e-16))))
        + special.gammaln(np.sum(alpha0))
        - np.sum(special.gammaln(alpha0))
        - special.gammaln(np.sum(alpha))
        + np.sum(special.gammaln(alpha))
    )
    f_h0 = float(np.sum(g_nk_null * (L - np.log(1.0 / k_mod))))
    bor = float(1.0 / (1.0 + np.exp(np.clip(f_h1 - f_h0, -50.0, 50.0))))
    pxp = (1.0 - bor) * xp + bor * (1.0 / k_mod)
    return {"alpha": alpha.tolist(), "xp": xp.tolist(), "pxp": pxp.tolist(), "bor": bor}


def run_audit1_benchmarks():
    t1 = pd.read_parquet(EXP1_TRIALS).sort_values(["MID", "valence", "trial_idx"])
    s1 = pd.read_parquet(EXP1_SUBJS)
    t2 = pd.read_parquet(EXP2_TRIALS).sort_values(["MID", "valence", "trial_idx"])
    s2 = pd.read_parquet(EXP2_SUBJS)

    rng_test = np.random.default_rng(1)
    u_syn = (rng_test.random(180) < np.where(np.arange(180) < 90, 0.75, np.where((np.arange(180) // 20) % 2 == 0, 0.2, 0.8))).astype(float)
    p_hgf, sa2_hgf = _hgf3_binary(u_syn, -3.0, 1.0)
    assert np.all(np.isfinite(p_hgf)) and np.all(np.isfinite(sa2_hgf))
    assert float(np.mean(sa2_hgf[100:])) > float(np.mean(sa2_hgf[30:85])), "HGF step size failed to increase under volatility"

    res_out = {}
    for name, tdf, sdf, out_csv in [
        ("exp1", t1, s1, OUT_A1_E1),
        ("exp2", t2, s2, OUT_A1_E2),
    ]:
        rows = []
        for (_, _), sub in tdf.groupby(["MID", "valence"]):
            rows.append(_fit_5_models_gagne(sub))
        bdf = pd.DataFrame(rows)
        mcols = [c for c in ["MID", "group_bin", "group", "g"] if c in sdf.columns]
        bdf = bdf.merge(sdf[mcols].drop_duplicates("MID"), on="MID", how="left")
        bdf.to_csv(out_csv, index=False)

        models = ["fixed", "tunable", "hgf", "mos", "mos_tun"]
        bic_mat = np.column_stack([-0.5 * bdf[f"bic_{m}"].to_numpy() for m in models])
        bms = _vb_pxp(bic_mat)
        win_idx = np.argmin(np.column_stack([bdf[f"bic_{m}"].to_numpy() for m in models]), axis=1)
        win_counts = {models[i]: int(np.sum(win_idx == i)) for i in range(len(models))}
        mean_bics = {m: float(bdf[f"bic_{m}"].mean()) for m in models}
        mean_aics = {m: float(bdf[f"aic_{m}"].mean()) for m in models}

        subj = (
            bdf.groupby("MID")
            .agg(
                delta_log_tau=("delta_log_tau", "mean"),
                mos_tun_delta_log_tau=("mos_tun_delta_log_tau", "mean"),
                w_eu=("w_eu", "mean"),
                w_mo=("w_mo", "mean"),
                w_ha=("w_ha", "mean"),
                beta_p=("beta_p", "mean"),
                g=("g", "first"),
                **({"group_bin": ("group_bin", "first")} if "group_bin" in bdf.columns else {}),
            )
            .reset_index()
        )

        entry = {
            "n_fits": int(len(bdf)),
            "models": models,
            "mean_bic": mean_bics,
            "mean_aic": mean_aics,
            "bic_win_counts": win_counts,
            "bms_pxp": dict(zip(models, bms["pxp"])),
            "bms_bor": bms["bor"],
        }

        if name == "exp1":
            sub_hc_pt = subj[subj["group_bin"].isin(["HC", "MDD_GAD"])].copy()
            hc = sub_hc_pt[sub_hc_pt["group_bin"] == "HC"]
            pt = sub_hc_pt[sub_hc_pt["group_bin"] == "MDD_GAD"]
            entry["mos_weights_hc_vs_patient"] = {
                wcol: {
                    "hc_mean": float(hc[wcol].mean()),
                    "pt_mean": float(pt[wcol].mean()),
                    "welch_p": float(stats.ttest_ind(hc[wcol], pt[wcol], equal_var=False).pvalue),
                    "mwu_p": float(stats.mannwhitneyu(hc[wcol], pt[wcol]).pvalue),
                }
                for wcol in ("w_eu", "w_mo", "w_ha")
            }
            entry["mos_tun_dlt_hc_vs_pt"] = {
                "hc_mean": float(hc["mos_tun_delta_log_tau"].mean()),
                "pt_mean": float(pt["mos_tun_delta_log_tau"].mean()),
                "welch_p": float(stats.ttest_ind(hc["mos_tun_delta_log_tau"], pt["mos_tun_delta_log_tau"], equal_var=False).pvalue),
                "mwu_p": float(stats.mannwhitneyu(hc["mos_tun_delta_log_tau"], pt["mos_tun_delta_log_tau"]).pvalue),
            }
            is_pt = (sub_hc_pt["group_bin"] == "MDD_GAD").astype(float).to_numpy()
            X_anc = np.column_stack([np.ones(len(sub_hc_pt)), is_pt, sub_hc_pt["w_eu"], sub_hc_pt["w_mo"], sub_hc_pt["beta_p"]])
            y_anc = sub_hc_pt["delta_log_tau"].to_numpy()
            b_anc = np.linalg.lstsq(X_anc, y_anc, rcond=None)[0]
            s2 = np.sum((y_anc - X_anc @ b_anc) ** 2) / (len(y_anc) - X_anc.shape[1])
            se = np.sqrt(np.diag(s2 * np.linalg.inv(X_anc.T @ X_anc)))
            t_pt = float(b_anc[1] / se[1])
            entry["ancova_group_controlling_mos_beta"] = {
                "b_patient": float(b_anc[1]),
                "se": float(se[1]),
                "t": t_pt,
                "p": float(2.0 * stats.t.sf(abs(t_pt), df=len(y_anc) - X_anc.shape[1])),
            }
        else:
            entry["g_vs_mos_weights"] = {
                wcol: {
                    "pearson_r": float(stats.pearsonr(subj["g"], subj[wcol])[0]),
                    "pearson_p": float(stats.pearsonr(subj["g"], subj[wcol])[1]),
                    "spearman_rho": float(stats.spearmanr(subj["g"], subj[wcol])[0]),
                }
                for wcol in ("w_eu", "w_mo", "w_ha")
            }
            entry["g_vs_mos_tun_dlt"] = {
                "pearson_r": float(stats.pearsonr(subj["g"], subj["mos_tun_delta_log_tau"])[0]),
                "pearson_p": float(stats.pearsonr(subj["g"], subj["mos_tun_delta_log_tau"])[1]),
            }
            X_reg = np.column_stack([np.ones(len(subj)), subj["g"], subj["w_eu"], subj["w_mo"], subj["beta_p"]])
            y_reg = subj["delta_log_tau"].to_numpy()
            b_reg = np.linalg.lstsq(X_reg, y_reg, rcond=None)[0]
            s2 = np.sum((y_reg - X_reg @ b_reg) ** 2) / (len(y_reg) - X_reg.shape[1])
            se = np.sqrt(np.diag(s2 * np.linalg.inv(X_reg.T @ X_reg)))
            tg = float(b_reg[1] / se[1])
            entry["ols_g_controlling_mos_beta"] = {
                "b_g": float(b_reg[1]),
                "se": float(se[1]),
                "t": tg,
                "p": float(2.0 * stats.t.sf(abs(tg), df=len(y_reg) - X_reg.shape[1])),
            }

        res_out[name] = entry
    return res_out


def _fit_1d_rec_models(u, sess_start, vol_arr, c_bin, valid, has_mag=False, mg=None, mb=None, s_val=1.0, prev_c=None):
    ones = np.ones(len(u), dtype=np.float64)
    n_obs = int(valid.sum())
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 24)

    def design(p_or_y):
        if has_mag:
            return np.column_stack([ones, s_val * (2.0 * p_or_y - 1.0), mg - mb])
        return np.column_stack([ones, p_or_y])

    def eval_f(t):
        state = _rc_prob_fixed(u, float(t)) if has_mag else _rc_filter_fixed_1d(u, sess_start, float(t))
        return _logistic_nll(design(state), c_bin, valid)

    bi = int(np.argmin([eval_f(t)[0] for t in tau_grid]))
    opt_f = optimize.minimize_scalar(
        lambda lt: eval_f(np.exp(lt))[0],
        bounds=(np.log(tau_grid[max(0, bi - 1)]), np.log(tau_grid[min(len(tau_grid) - 1, bi + 1)])),
        method="bounded",
    )
    tau_f = float(np.exp(opt_f.x))
    nll_f, beta_f, _ = eval_f(tau_f)
    k_f = 4 if has_mag else 3

    def eval_tun(lt_pair, free_b=False):
        t_arr = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
        state = _rc_prob_regime(u, vol_arr, t_arr) if has_mag else _rc_filter_regime_1d(u, sess_start, vol_arr, t_arr)
        if not free_b:
            return _logistic_nll(design(state), c_bin, valid)
        v0 = (vol_arr == 0).astype(float)
        v1 = (vol_arr == 1).astype(float)
        if has_mag:
            dp = s_val * (2.0 * state - 1.0)
            dm = mg - mb
            X = np.column_stack([ones, dp * v0, dp * v1, dm * v0, dm * v1])
        else:
            X = np.column_stack([ones, state * v0, state * v1])
        return _logistic_nll(X, c_bin, valid)

    best_t = None
    for init_t in ([np.log(tau_f), np.log(tau_f)], [np.log(min(tau_f * 1.4, 60.0)), np.log(max(tau_f * 0.65, 1.3))]):
        res = optimize.minimize(lambda x: eval_tun(x, False)[0], init_t, method="Nelder-Mead", options={"maxiter": 140, "xatol": 1e-2, "fatol": 1e-3})
        if best_t is None or res.fun < best_t[0]:
            best_t = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_t, (tau_s, tau_v) = best_t
    k_t = k_f + 1

    res_fb = optimize.minimize(lambda x: eval_tun(x, True)[0], np.log([tau_s, tau_v]), method="Nelder-Mead", options={"maxiter": 140, "xatol": 1e-2, "fatol": 1e-3})
    tau_s_fb, tau_v_fb = np.exp(np.clip(res_fb.x, np.log(TAU_MIN), np.log(TAU_MAX)))

    if has_mag:
        c_act = np.where(valid, c_bin, -1.0)

        def eval_mos(params):
            tau_m = float(np.exp(np.clip(params[0], np.log(TAU_MIN), np.log(TAU_MAX))))
            a_act = float(_sigmoid(params[1]))
            beta_m = float(np.exp(np.clip(params[2], -2.0, 3.5)))
            p_g = _rc_prob_fixed(u, tau_m)
            return _mos_nll_from_p(p_g, c_act, c_bin, valid, mg, mb, a_act, beta_m, float(np.clip(params[3], -6, 6)), float(np.clip(params[4], -6, 6)))[0]

        res_m = optimize.minimize(
            eval_mos,
            [np.log(tau_f), 0.0, 1.0, 0.0, -0.5],
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX)), (-5.0, 5.0), (-2.0, 3.5), (-6.0, 6.0), (-6.0, 6.0)],
            options={"maxiter": 200, "ftol": 1e-3},
        )
        nll_m = float(res_m.fun)
        k_m = 5
    else:
        def eval_mos_1d(params):
            tau_m = float(np.exp(np.clip(params[0], np.log(TAU_MIN), np.log(TAU_MAX))))
            a_act = float(_sigmoid(params[1]))
            beta_m = float(np.exp(np.clip(params[2], -2.0, 3.5)))
            l_ha = float(np.clip(params[3], -6.0, 6.0))
            l_ws = float(np.clip(params[4], -6.0, 6.0))
            y = _rc_filter_fixed_1d(u, sess_start, tau_m)
            q_ha = _mos_action_tracker(np.where(valid, c_bin, -1.0), a_act)
            pi_rc = _sigmoid(beta_m * y)
            prev_u = np.zeros(len(u))
            prev_u[1:] = np.where(sess_start[1:] == 1, 0.0, 0.5 * (u[:-1] + 1.0))
            lw = np.array([0.0, l_ha, l_ws])
            lw -= np.max(lw)
            w = np.exp(lw)
            w /= np.sum(w)
            pi = w[0] * pi_rc + w[1] * q_ha + w[2] * prev_u
            pv = np.clip(pi[valid], 1e-12, 1.0 - 1e-12)
            yv = c_bin[valid]
            return float(-np.sum(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))

        res_m = optimize.minimize(
            eval_mos_1d,
            [np.log(tau_f), 0.0, 0.8, -0.5, -1.5],
            method="Powell",
            bounds=[(np.log(TAU_MIN), np.log(TAU_MAX)), (-5.0, 5.0), (-2.0, 3.5), (-6.0, 6.0), (-6.0, 6.0)],
            options={"maxiter": 200, "ftol": 1e-3},
        )
        nll_m = float(res_m.fun)
        k_m = 6

    log_n = np.log(n_obs)
    return {
        "tau_fixed": tau_f,
        "beta_fixed": float(beta_f[1]),
        "tau_stable": float(tau_s),
        "tau_volatile": float(tau_v),
        "dlt": float(np.log(tau_s) - np.log(tau_v)),
        "dlt_freeb": float(np.log(tau_s_fb) - np.log(tau_v_fb)),
        "bic_fixed": 2.0 * nll_f + k_f * log_n,
        "bic_tunable": 2.0 * nll_t + k_t * log_n,
        "bic_mos": 2.0 * nll_m + k_m * log_n,
        "aic_fixed": 2.0 * nll_f + 2.0 * k_f,
        "aic_tunable": 2.0 * nll_t + 2.0 * k_t,
        "aic_mos": 2.0 * nll_m + 2.0 * k_m,
    }


def _simulate_schedule_agents(rng, sched_type, gen_model, n_agents=100, template_df=None):
    rows = []
    if sched_type == "8mzuj":
        t_sample = template_df[template_df["valence"] == "gain"].copy()
        mids = sorted(t_sample["MID"].unique())
        has_mag = True
    elif sched_type == "tjuxc":
        mids = sorted(template_df["participant_id"].unique())
        has_mag = False
    else:
        mids = sorted(template_df["subject"].unique())
        has_mag = False

    for i in range(n_agents):
        mid = mids[i % len(mids)]
        if sched_type == "8mzuj":
            sub = t_sample[t_sample["MID"] == mid].sort_values("trial_idx")
            u = sub["green_outcome"].to_numpy(dtype=np.float64)
            mg = sub["green_mag"].to_numpy(dtype=np.float64)
            mb = sub["blue_mag"].to_numpy(dtype=np.float64)
            vol_arr = (sub["block"].to_numpy() == "volatile").astype(np.int64)
            sess_start = np.zeros(len(u), dtype=np.int64)
            sess_start[0] = 1
        elif sched_type == "tjuxc":
            sub = template_df[template_df["participant_id"] == mid].sort_values(["block_nr", "trial_nr"])
            u = sub["u_blue"].to_numpy(dtype=np.float64)
            blk = sub["block_nr"].to_numpy()
            sess_start = np.ones(len(u), dtype=np.int64)
            sess_start[1:] = (blk[1:] != blk[:-1]).astype(np.int64)
            vol_arr = (sub["volatility_cond"].to_numpy() == "HV").astype(np.int64)
            mg = mb = None
        else:
            sub = template_df[template_df["subject"] == mid].sort_values(["eid", "trial_idx"]).iloc[:1200]
            u = sub["stim_side"].to_numpy(dtype=np.float64)
            eids = sub["eid"].to_numpy()
            sess_start = np.ones(len(u), dtype=np.int64)
            sess_start[1:] = (eids[1:] != eids[:-1]).astype(np.int64)
            vol_arr = (sub["L_block"].to_numpy() <= 44).astype(np.int64)
            mg = mb = None

        tau_true = float(np.exp(rng.uniform(np.log(2.0), np.log(15.0))))
        if gen_model == "fixed":
            tau_s = tau_v = tau_true
        elif gen_model == "tunable":
            dlt_true = float(rng.uniform(0.35, 1.1))
            tau_s = float(np.clip(tau_true * np.exp(0.5 * dlt_true), 1.2, 80.0))
            tau_v = float(np.clip(tau_true * np.exp(-0.5 * dlt_true), 1.2, 80.0))
        else:
            tau_s = tau_v = tau_true

        beta_true = float(rng.uniform(1.5, 4.5))
        if has_mag:
            bm_true = float(rng.uniform(1.0, 3.0))
            if gen_model == "mos":
                p_g = _rc_prob_fixed(u, tau_true)
                c_sim = np.zeros(len(u), dtype=np.float64)
                q_curr = 0.5
                a_act = float(rng.uniform(0.15, 0.5))
                w_raw = rng.dirichlet([2.0, 1.5, 1.0])
                for t in range(len(u)):
                    pi_eu = _sigmoid(beta_true * (p_g[t] * mg[t] - (1.0 - p_g[t]) * mb[t]))
                    pi_mo = _sigmoid(beta_true * (mg[t] - mb[t]))
                    prob = w_raw[0] * pi_eu + w_raw[1] * pi_mo + w_raw[2] * q_curr
                    ch = 1.0 if rng.random() < prob else 0.0
                    c_sim[t] = ch
                    q_curr = q_curr + a_act * (ch - q_curr)
            else:
                p_g = _rc_prob_fixed(u, tau_true) if gen_model == "fixed" else _rc_prob_regime(u, vol_arr, np.array([tau_s, tau_v]))
                prob = _sigmoid(beta_true * (2.0 * p_g - 1.0) + bm_true * (mg - mb))
                c_sim = (rng.random(len(u)) < prob).astype(np.float64)
        else:
            if gen_model == "mos":
                y = _rc_filter_fixed_1d(u, sess_start, tau_true)
                c_sim = np.zeros(len(u), dtype=np.float64)
                q_curr = 0.5
                a_act = float(rng.uniform(0.15, 0.5))
                w_raw = rng.dirichlet([2.0, 1.2, 0.8])
                for t in range(len(u)):
                    if sess_start[t] == 1:
                        q_curr = 0.5
                    u_prev = 0.5 * (u[t - 1] + 1.0) if (t > 0 and sess_start[t] == 0) else 0.5
                    prob = w_raw[0] * _sigmoid(beta_true * y[t]) + w_raw[1] * q_curr + w_raw[2] * u_prev
                    ch = 1.0 if rng.random() < prob else 0.0
                    c_sim[t] = ch
                    q_curr = q_curr + a_act * (ch - q_curr)
            else:
                y = _rc_filter_fixed_1d(u, sess_start, tau_true) if gen_model == "fixed" else _rc_filter_regime_1d(u, sess_start, vol_arr, np.array([tau_s, tau_v]))
                prob = _sigmoid(beta_true * y)
                c_sim = (rng.random(len(u)) < prob).astype(np.float64)

        valid = np.ones(len(u), dtype=bool)
        fit = _fit_1d_rec_models(u, sess_start, vol_arr, c_sim, valid, has_mag=has_mag, mg=mg, mb=mb, s_val=1.0)
        bics = [fit["bic_fixed"], fit["bic_tunable"], fit["bic_mos"]]
        aics = [fit["aic_fixed"], fit["aic_tunable"], fit["aic_mos"]]
        names = ["fixed", "tunable", "mos"]
        rows.append(
            {
                "schedule": sched_type,
                "generator": gen_model,
                "agent_idx": i,
                "tau_true": tau_true,
                "dlt_true": float(np.log(tau_s) - np.log(tau_v)),
                "beta_true": beta_true,
                "tau_rec": fit["tau_fixed"],
                "dlt_rec": fit["dlt"],
                "beta_rec": fit["beta_fixed"],
                "bic_winner": names[int(np.argmin(bics))],
                "aic_winner": names[int(np.argmin(aics))],
            }
        )
    return pd.DataFrame(rows)


def run_audit2_recovery():
    rng = np.random.default_rng(42)
    t1 = pd.read_parquet(EXP1_TRIALS)
    tj = pd.read_parquet(TJUXC_PATH)
    ibl = pd.read_parquet(IBL_PATH).sort_values(["eid", "trial_idx"]).reset_index(drop=True)
    ibl["pl"] = np.round(ibl["probabilityLeft"], 1)
    ibl_b = ibl[ibl["pl"].isin([0.2, 0.8])].copy()
    ibl_b["stim_side"] = np.where(ibl_b["contrastLeft"].notna(), 1.0, -1.0)
    ibl_b["blk"] = ibl_b.groupby("eid")["pl"].transform(lambda s: (s != s.shift(1)).cumsum())
    blen = ibl_b.groupby(["eid", "blk"]).size().rename("L_block")
    ibl_b = ibl_b.join(blen, on=["eid", "blk"])

    all_rec = []
    for sched, tdf in [("8mzuj", t1), ("tjuxc", tj), ("ibl", ibl_b)]:
        for gen in ("fixed", "tunable", "mos"):
            all_rec.append(_simulate_schedule_agents(rng, sched, gen, n_agents=100, template_df=tdf))
    rec_df = pd.concat(all_rec, ignore_index=True)
    rec_df.to_csv(OUT_A2_REC, index=False)

    xt_rows = []
    for sched, tdf, has_mag in [("8mzuj", t1[t1["valence"] == "gain"], True), ("tjuxc", tj, False)]:
        mids = sorted(tdf["MID"].unique() if has_mag else tdf["participant_id"].unique())
        for ratio_lbl, mult in [("vol_0.5x_beta", 0.5), ("vol_1.0x_null", 1.0), ("vol_2.0x_beta", 2.0)]:
            for i in range(100):
                mid = mids[i % len(mids)]
                if has_mag:
                    sub = tdf[tdf["MID"] == mid].sort_values("trial_idx")
                    u = sub["green_outcome"].to_numpy(dtype=np.float64)
                    mg = sub["green_mag"].to_numpy(dtype=np.float64)
                    mb = sub["blue_mag"].to_numpy(dtype=np.float64)
                    vol_arr = (sub["block"].to_numpy() == "volatile").astype(np.int64)
                    sess_start = np.zeros(len(u), dtype=np.int64)
                    sess_start[0] = 1
                else:
                    sub = tdf[tdf["participant_id"] == mid].sort_values(["block_nr", "trial_nr"])
                    u = sub["u_blue"].to_numpy(dtype=np.float64)
                    blk = sub["block_nr"].to_numpy()
                    sess_start = np.ones(len(u), dtype=np.int64)
                    sess_start[1:] = (blk[1:] != blk[:-1]).astype(np.int64)
                    vol_arr = (sub["volatility_cond"].to_numpy() == "HV").astype(np.int64)
                    mg = mb = None
                tau_true = float(np.exp(rng.uniform(np.log(2.0), np.log(12.0))))
                b_base = float(rng.uniform(1.8, 4.0))
                b_t = np.where(vol_arr == 1, b_base * mult, b_base)
                if has_mag:
                    p_g = _rc_prob_fixed(u, tau_true)
                    prob = _sigmoid(b_t * (2.0 * p_g - 1.0) + 1.8 * (mg - mb))
                else:
                    y = _rc_filter_fixed_1d(u, sess_start, tau_true)
                    prob = _sigmoid(b_t * y)
                c_sim = (rng.random(len(u)) < prob).astype(np.float64)
                fit = _fit_1d_rec_models(u, sess_start, vol_arr, c_sim, np.ones(len(u), dtype=bool), has_mag=has_mag, mg=mg, mb=mb)
                xt_rows.append(
                    {
                        "schedule": sched,
                        "condition": ratio_lbl,
                        "mult": mult,
                        "tau_true": tau_true,
                        "dlt_shared_beta": fit["dlt"],
                        "dlt_free_beta": fit["dlt_freeb"],
                    }
                )
    xt_df = pd.DataFrame(xt_rows)
    xt_df.to_csv(OUT_A2_XTALK, index=False)

    rec_sum = {}
    for sched, s_sub in rec_df.groupby("schedule"):
        fix_s = s_sub[s_sub["generator"] == "fixed"]
        tun_s = s_sub[s_sub["generator"] == "tunable"]
        r_tau, p_tau = stats.pearsonr(np.log(fix_s["tau_true"]), np.log(fix_s["tau_rec"]))
        rho_tau, _ = stats.spearmanr(fix_s["tau_true"], fix_s["tau_rec"])
        r_beta, _ = stats.pearsonr(fix_s["beta_true"], fix_s["beta_rec"])
        r_dlt, p_dlt = stats.pearsonr(tun_s["dlt_true"], tun_s["dlt_rec"])
        rho_dlt, _ = stats.spearmanr(tun_s["dlt_true"], tun_s["dlt_rec"])
        cm_bic = pd.crosstab(s_sub["generator"], s_sub["bic_winner"], normalize="index").round(3).to_dict()
        cm_aic = pd.crosstab(s_sub["generator"], s_sub["aic_winner"], normalize="index").round(3).to_dict()
        rec_sum[sched] = {
            "log_tau_r": float(r_tau),
            "log_tau_p": float(p_tau),
            "tau_spearman": float(rho_tau),
            "log_tau_rmse": float(np.sqrt(np.mean((np.log(fix_s["tau_true"]) - np.log(fix_s["tau_rec"])) ** 2))),
            "beta_r": float(r_beta),
            "dlt_r": float(r_dlt),
            "dlt_p": float(p_dlt),
            "dlt_spearman": float(rho_dlt),
            "dlt_rmse": float(np.sqrt(np.mean((tun_s["dlt_true"] - tun_s["dlt_rec"]) ** 2))),
            "confusion_bic": cm_bic,
            "confusion_aic": cm_aic,
        }

    xt_sum = {}
    for (sched, cond), g in xt_df.groupby(["schedule", "condition"]):
        xt_sum[f"{sched}_{cond}"] = {
            "shared_beta_dlt_mean": float(g["dlt_shared_beta"].mean()),
            "shared_beta_dlt_sd": float(g["dlt_shared_beta"].std(ddof=1)),
            "shared_beta_p_vs_0": float(stats.ttest_1samp(g["dlt_shared_beta"], 0.0).pvalue),
            "free_beta_dlt_mean": float(g["dlt_free_beta"].mean()),
            "free_beta_dlt_sd": float(g["dlt_free_beta"].std(ddof=1)),
            "free_beta_p_vs_0": float(stats.ttest_1samp(g["dlt_free_beta"], 0.0).pvalue),
        }
    return {"recovery": rec_sum, "crosstalk": xt_sum}


def main():
    OUT_A1_E1.parent.mkdir(parents=True, exist_ok=True)
    a1 = run_audit1_benchmarks()
    a2 = run_audit2_recovery()
    out = {"audit1_benchmarks": a1, "audit2_recovery_crosstalk": a2}
    OUT_SUMMARY.write_text(json.dumps(out, indent=2))

    for nm in ("exp1", "exp2"):
        e = a1[nm]
        print(f"Audit1 {nm}: mean BIC={e['mean_bic']} | wins={e['bic_win_counts']} | pxp={ {k: round(v, 3) for k, v in e['bms_pxp'].items()} }")
    for sched, r in a2["recovery"].items():
        print(f"Audit2 {sched}: log_tau r={r['log_tau_r']:.3f}, dlt r={r['dlt_r']:.3f}, beta r={r['beta_r']:.3f}")


if __name__ == "__main__":
    main()
