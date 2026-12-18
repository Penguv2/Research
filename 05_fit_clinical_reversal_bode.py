import argparse
import io
import json
import zipfile
from pathlib import Path

import numba
import numpy as np
import pandas as pd
import requests
from scipy import optimize, stats

RAW_DIR = Path("data/bode_paper/gagne_raw")
EXP1_TRIALS = Path("data/bode_paper/gagne_exp1_trials.parquet")
EXP1_SUBJS = Path("data/bode_paper/gagne_exp1_subjects.parquet")
EXP2_TRIALS = Path("data/bode_paper/gagne_exp2_trials.parquet")
EXP2_SUBJS = Path("data/bode_paper/gagne_exp2_subjects.parquet")

OUT_EXP1 = Path("outputs/act4_exp1_fits.csv")
OUT_EXP2 = Path("outputs/act4_exp2_fits.csv")
OUT_BODE = Path("outputs/act4_bode_curves.csv")
OUT_SUMMARY = Path("outputs/act4_gagne_summary.json")
OUT_FETCH_LOG = Path("outputs/act4_fetch_log.json")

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
        tau = tau_arr[regime[i]]
        curr = curr + (1.0 / tau) * (u[i] - curr)
    return p


@numba.njit
def _rc_prob_asym_good_bad(u, choice_g, is_gain, tau_good, tau_bad):
    n = len(u)
    p = np.empty(n, dtype=np.float64)
    a_good = 1.0 / tau_good
    a_bad = 1.0 / tau_bad
    curr = 0.5
    for i in range(n):
        p[i] = curr
        ch = choice_g[i]
        out_g = u[i]
        if ch >= 0.0:
            chosen_hit = (ch > 0.5 and out_g > 0.5) or (ch < 0.5 and out_g < 0.5)
            good = chosen_hit if is_gain else (not chosen_hit)
        else:
            good = (out_g > 0.5) if is_gain else (out_g < 0.5)
        alpha = a_good if good else a_bad
        curr = curr + alpha * (out_g - curr)
    return p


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


def _group_stats(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    t_stat, p_t = stats.ttest_ind(x, y, equal_var=False)
    u_stat, p_u = stats.mannwhitneyu(x, y, alternative="two-sided")
    nx, ny = len(x), len(y)
    s_pool = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / (nx + ny - 2))
    d = float((np.mean(x) - np.mean(y)) / s_pool) if s_pool > 0 else np.nan
    se_diff = float(np.sqrt(np.var(x, ddof=1) / nx + np.var(y, ddof=1) / ny))
    diff = float(np.mean(x) - np.mean(y))
    return {
        "n_a": int(nx),
        "n_b": int(ny),
        "mean_a": float(np.mean(x)),
        "sd_a": float(np.std(x, ddof=1)),
        "median_a": float(np.median(x)),
        "mean_b": float(np.mean(y)),
        "sd_b": float(np.std(y, ddof=1)),
        "median_b": float(np.median(y)),
        "diff_a_minus_b": diff,
        "ci95": [diff - 1.96 * se_diff, diff + 1.96 * se_diff],
        "cohens_d": d,
        "welch_t": float(t_stat),
        "p_t": float(p_t),
        "mwu_u": float(u_stat),
        "p_u": float(p_u),
    }


def _paired_stats(diff_arr):
    arr = np.asarray(diff_arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    t_stat, p_t = stats.ttest_1samp(arr, 0.0)
    _, p_w = stats.wilcoxon(arr)
    n_pos = int(np.sum(arr > 0))
    n_nz = int(np.sum(arr != 0))
    p_sign = float(stats.binomtest(n_pos, n_nz, 0.5).pvalue) if n_nz > 0 else np.nan
    return {
        "n": int(n),
        "mean": mean,
        "median": float(np.median(arr)),
        "sd": sd,
        "dz": float(mean / sd) if sd > 0 else np.nan,
        "t": float(t_stat),
        "p_t": float(p_t),
        "wilcoxon_p": float(p_w),
        "n_pos": n_pos,
        "sign_p": p_sign,
    }


def _reconstruct_true_schedule(df_sub):
    psi_key = np.array(
        [
            [0.2, 0.8, 0.2, 0.8, 0.2],
            [0.8, 0.2, 0.8, 0.2, 0.8],
            [0.25, 0.25, 0.25, 0.25, 0.25],
            [0.75, 0.75, 0.75, 0.75, 0.75],
        ]
    )
    psi_tracks = [
        [0.2] * 20 + [0.8] * 20 + [0.2] * 20 + [0.8] * 20 + [0.2] * 10,
        [0.8] * 20 + [0.2] * 20 + [0.8] * 20 + [0.2] * 20 + [0.8] * 10,
        [0.25] * 90,
        [0.75] * 90,
    ]
    seg_slices = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 90)]
    g_out = df_sub["green_outcome"].to_numpy(dtype=float)
    psi_true = []
    for start in (0, 90):
        seg = g_out[start : start + 90]
        means = np.array([np.mean(seg[a:b]) for a, b in seg_slices])
        idx = int(np.argmin(np.sum(np.abs(means - psi_key), axis=1)))
        psi_true.extend(psi_tracks[idx][: len(seg)])
    return np.asarray(psi_true[: len(df_sub)], dtype=float)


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


def fetch_gagne_datasets():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not (RAW_DIR / "participant_table_exp1.csv").exists():
        r = requests.get("https://github.com/fangzefunny/policy-analysis/archive/refs/heads/main.zip", timeout=60)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            for m in zf.namelist():
                if "/data/" in m and not m.endswith("/"):
                    rel = m.split("/data/", 1)[1]
                    out = RAW_DIR / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(zf.read(m))

    exp2_osf_bifactor = None
    try:
        ro = requests.get("https://api.osf.io/v2/nodes/8mzuj/files/github/", timeout=15)
        if ro.ok:
            for x in ro.json().get("data", []):
                if x["attributes"]["name"] == "fitting_bifactor_model":
                    sub = requests.get(x["relationships"]["files"]["links"]["related"]["href"], timeout=15).json()
                    for y in sub.get("data", []):
                        if y["attributes"]["name"] == "bifactor_exp1_poly_scores_exp2.csv":
                            txt = requests.get(y["links"]["download"], timeout=20).text
                            exp2_osf_bifactor = pd.read_csv(io.StringIO(txt))
    except Exception:
        exp2_osf_bifactor = None

    p1 = pd.read_csv(RAW_DIR / "participant_table_exp1.csv")
    p2 = pd.read_csv(RAW_DIR / "participant_table_exp2.csv")
    bf1 = pd.read_csv(RAW_DIR / "bifactor.csv").rename(columns={"Unnamed: 0": "MID", "F1.": "F1_anx", "F2.": "F2_dep"})

    s1 = p1.drop_duplicates("MID").copy()
    s1["group_bin"] = np.where(s1["group_p_c"] == "patient", "MDD_GAD", "HC")
    s1 = s1.merge(bf1, on="MID", how="left")

    shared_scales = ["BDI", "MASQ.AA", "MASQ.AD", "MASQ.AS", "MASQ.DS", "MASQ.MS", "STAI_Trait_anx", "STAI_Trait_dep"]
    s1_c = s1.dropna(subset=shared_scales + ["g"]).copy()
    X1 = s1_c[shared_scales].to_numpy(dtype=float)
    mu_1, sd_1 = X1.mean(axis=0), X1.std(axis=0)
    u1, sv1, vt1 = np.linalg.svd((X1 - mu_1) / sd_1, full_matrices=False)
    w_pc1 = vt1[0]
    pc1_1 = ((X1 - mu_1) / sd_1) @ w_pc1
    if np.corrcoef(pc1_1, s1_c["g"])[0, 1] < 0:
        w_pc1 = -w_pc1
        pc1_1 = -pc1_1
    r_pc1_bf = float(np.corrcoef(pc1_1, s1_c["g"])[0, 1])

    s2 = p2.drop_duplicates("MID").copy()
    X2 = s2[shared_scales].to_numpy(dtype=float)
    X2_z = (X2 - X2.mean(axis=0)) / X2.std(axis=0)
    u2, sv2, vt2 = np.linalg.svd(X2_z, full_matrices=False)
    pc1_2 = u2[:, 0] * sv2[0]
    if np.corrcoef(pc1_2, s2["BDI"])[0, 1] < 0:
        pc1_2 = -pc1_2
    s2["g_pc1"] = (pc1_2 - pc1_2.mean()) / pc1_2.std()
    s2["g_exp1_proj"] = (((X2 - mu_1) / sd_1) @ w_pc1)
    s2["g_exp1_proj"] = (s2["g_exp1_proj"] - s2["g_exp1_proj"].mean()) / s2["g_exp1_proj"].std()
    s2["anx_z"] = 0.5 * ((s2["STAI_Trait_anx"] - s2["STAI_Trait_anx"].mean()) / s2["STAI_Trait_anx"].std() + (s2["MASQ.AA"] - s2["MASQ.AA"].mean()) / s2["MASQ.AA"].std())
    s2["dep_z"] = 0.5 * ((s2["BDI"] - s2["BDI"].mean()) / s2["BDI"].std() + (s2["MASQ.AD"] - s2["MASQ.AD"].mean()) / s2["MASQ.AD"].std())
    s2["g"] = s2["g_pc1"]
    g_source = "PC1_8shared_scales"
    if exp2_osf_bifactor is not None and "MID" in exp2_osf_bifactor.columns:
        g_source = "OSF_bifactor_exp2"

    sign_checks = {}
    for exp, sub_df, out_t, out_s in [
        ("exp1", s1, EXP1_TRIALS, EXP1_SUBJS),
        ("exp2", s2, EXP2_TRIALS, EXP2_SUBJS),
    ]:
        files = sorted((RAW_DIR / f"data_raw_{exp}").glob("*.csv"))
        rows = []
        for f in files:
            d = pd.read_csv(f)
            parts = f.name.split("_")
            if exp == "exp1":
                mid, val = parts[3], "gain" if parts[4] == "rew" else "loss"
            else:
                val, mid = parts[3], parts[4]
            d = d.rename(columns={"Unnamed: 0": "trial_idx"})
            d["trial_idx"] = np.arange(len(d), dtype=int)
            d["MID"] = mid
            d["valence"] = val
            d["psi_true"] = _reconstruct_true_schedule(d)
            rows.append(d)
        tdf = pd.concat(rows, ignore_index=True)
        tdf = tdf.sort_values(["MID", "valence", "trial_idx"]).reset_index(drop=True)
        for v in ("gain", "loss"):
            sub = tdf[(tdf["valence"] == v) & tdf["choice"].notna()].copy()
            sub["prev_g_out"] = sub.groupby(["MID", "valence"])["green_outcome"].shift(1)
            p_hi = float(sub[sub["green_mag"] > sub["blue_mag"]]["choice"].mean())
            p_lo = float(sub[sub["green_mag"] < sub["blue_mag"]]["choice"].mean())
            p_o1 = float(sub[sub["prev_g_out"] == 1]["choice"].mean())
            p_o0 = float(sub[sub["prev_g_out"] == 0]["choice"].mean())
            assert p_hi > p_lo, f"{exp} {v} magnitude sign violation"
            if v == "gain":
                assert p_o1 > p_o0, f"{exp} gain outcome sign violation"
            else:
                assert p_o1 < p_o0, f"{exp} loss outcome sign violation"
            sign_checks[f"{exp}_{v}"] = {
                "p_green_hi_mag": p_hi,
                "p_green_lo_mag": p_lo,
                "p_green_prev_out1": p_o1,
                "p_green_prev_out0": p_o0,
            }
        tdf.to_parquet(out_t, index=False)
        sub_df.to_parquet(out_s, index=False)

    log = {
        "exp1_n_subjects_table": int(len(s1)),
        "exp1_n_subjects_trials": int(pd.read_parquet(EXP1_TRIALS)["MID"].nunique()),
        "exp2_n_subjects_table": int(len(s2)),
        "exp2_n_subjects_trials": int(pd.read_parquet(EXP2_TRIALS)["MID"].nunique()),
        "exp1_pc1_vs_bifactor_g_r": r_pc1_bf,
        "exp2_g_source": g_source,
        "empirical_sign_checks": sign_checks,
    }
    OUT_FETCH_LOG.parent.mkdir(parents=True, exist_ok=True)
    OUT_FETCH_LOG.write_text(json.dumps(log, indent=2))
    print(f"Fetched Gagne Exp1 (N={log['exp1_n_subjects_trials']}) & Exp2 (N={log['exp2_n_subjects_trials']}); PC1-g r={r_pc1_bf:.4f}; signs verified")


def _build_design(p_green, dm, m_green, m_blue, s_val, link="add", vol_arr=None, free_beta=False):
    dp = s_val * (2.0 * p_green - 1.0)
    eu = p_green * m_green - (1.0 - p_green) * m_blue
    ones = np.ones(len(p_green), dtype=np.float64)
    if link == "add":
        if not free_beta:
            return np.column_stack([ones, dp, dm])
        v0 = (vol_arr == 0).astype(np.float64)
        v1 = (vol_arr == 1).astype(np.float64)
        return np.column_stack([ones, dp * v0, dp * v1, dm * v0, dm * v1])
    else:
        if not free_beta:
            return np.column_stack([ones, eu])
        v0 = (vol_arr == 0).astype(np.float64)
        v1 = (vol_arr == 1).astype(np.float64)
        return np.column_stack([ones, eu * v0, eu * v1])


def _fit_subject_valence(sub, link="add"):
    u = sub["green_outcome"].to_numpy(dtype=np.float64)
    c_raw = sub["choice"].to_numpy(dtype=np.float64)
    valid = np.isfinite(c_raw)
    c_bin = np.where(valid, c_raw, 0.0)
    c_for_rc = np.where(valid, c_raw, -1.0)
    mg = sub["green_mag"].to_numpy(dtype=np.float64)
    mb = sub["blue_mag"].to_numpy(dtype=np.float64)
    dm = mg - mb
    is_gain = sub["valence"].iloc[0] == "gain"
    s_val = 1.0 if is_gain else -1.0
    vol_arr = (sub["block"].to_numpy() == "volatile").astype(np.int64)
    n_obs = int(valid.sum())

    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 32)

    def eval_fixed(tau_val):
        p_g = _rc_prob_fixed(u, float(tau_val))
        X = _build_design(p_g, dm, mg, mb, s_val, link=link)
        return _logistic_nll(X, c_bin, valid)

    nlls = [eval_fixed(t)[0] for t in tau_grid]
    bi = int(np.argmin(nlls))
    lo = tau_grid[max(0, bi - 1)]
    hi = tau_grid[min(len(tau_grid) - 1, bi + 1)]
    opt_f = optimize.minimize_scalar(lambda lt: eval_fixed(np.exp(lt))[0], bounds=(np.log(lo), np.log(hi)), method="bounded")
    tau_fixed = float(np.exp(opt_f.x))
    nll_f, beta_f, p_pred_f = eval_fixed(tau_fixed)
    k_f = (4 if link == "add" else 3)

    def eval_tun(lt_pair, free_b=False):
        t_arr = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
        p_g = _rc_prob_regime(u, vol_arr, t_arr)
        X = _build_design(p_g, dm, mg, mb, s_val, link=link, vol_arr=vol_arr, free_beta=free_b)
        return _logistic_nll(X, c_bin, valid)

    best_t = None
    for init_t in ([np.log(tau_fixed), np.log(tau_fixed)], [np.log(min(tau_fixed * 1.5, 65.0)), np.log(max(tau_fixed * 0.6, 1.3))]):
        res = optimize.minimize(lambda x: eval_tun(x, False)[0], init_t, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-2, "fatol": 1e-3})
        if best_t is None or res.fun < best_t[0]:
            best_t = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_t, (tau_sta, tau_vol) = best_t
    _, beta_t, p_pred_t = eval_tun(np.log([tau_sta, tau_vol]), False)
    k_t = k_f + 1

    best_fb = None
    for init_fb in ([np.log(tau_sta), np.log(tau_vol)], [np.log(tau_fixed), np.log(tau_fixed)]):
        res = optimize.minimize(lambda x: eval_tun(x, True)[0], init_fb, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-2, "fatol": 1e-3})
        if best_fb is None or res.fun < best_fb[0]:
            best_fb = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_fb, (tau_sta_fb, tau_vol_fb) = best_fb
    _, beta_fb, _ = eval_tun(np.log([tau_sta_fb, tau_vol_fb]), True)
    k_fb = (7 if link == "add" else 5)

    def eval_asym(lt_pair):
        tg, tb = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
        p_g = _rc_prob_asym_good_bad(u, c_for_rc, is_gain, tg, tb)
        X = _build_design(p_g, dm, mg, mb, s_val, link=link)
        return _logistic_nll(X, c_bin, valid)

    best_a = None
    for init_a in ([np.log(tau_fixed), np.log(tau_fixed)], [np.log(max(tau_fixed * 0.7, 1.3)), np.log(min(tau_fixed * 1.4, 65.0))]):
        res = optimize.minimize(lambda x: eval_asym(x)[0], init_a, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-2, "fatol": 1e-3})
        if best_a is None or res.fun < best_a[0]:
            best_a = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
    nll_a, (tau_good, tau_bad) = best_a
    k_a = k_f + 1

    X_mag = np.column_stack([np.ones(len(u)), dm])
    _, _, p_mag = _logistic_nll(X_mag, c_bin, valid)
    p_mag_all = 1.0 / (1.0 + np.exp(-np.clip(X_mag @ _logistic_nll(X_mag, c_bin, valid)[1], -20.0, 20.0)))

    pred_f_all = np.full(len(u), np.nan)
    pred_t_all = np.full(len(u), np.nan)
    pred_f_all[valid] = p_pred_f
    pred_t_all[valid] = p_pred_t

    row = {
        "MID": str(sub["MID"].iloc[0]),
        "valence": "gain" if is_gain else "loss",
        "link": link,
        "n_trials": n_obs,
        "tau_fixed": tau_fixed,
        "nll_fixed": nll_f,
        "aic_fixed": 2.0 * nll_f + 2.0 * k_f,
        "bic_fixed": 2.0 * nll_f + k_f * np.log(n_obs),
        "tau_stable": float(tau_sta),
        "tau_volatile": float(tau_vol),
        "delta_log_tau": float(np.log(tau_sta) - np.log(tau_vol)),
        "nll_tunable": nll_t,
        "aic_tunable": 2.0 * nll_t + 2.0 * k_t,
        "bic_tunable": 2.0 * nll_t + k_t * np.log(n_obs),
        "tau_stable_freeb": float(tau_sta_fb),
        "tau_volatile_freeb": float(tau_vol_fb),
        "delta_log_tau_freeb": float(np.log(tau_sta_fb) - np.log(tau_vol_fb)),
        "nll_tunable_freeb": nll_fb,
        "aic_tunable_freeb": 2.0 * nll_fb + 2.0 * k_fb,
        "bic_tunable_freeb": 2.0 * nll_fb + k_fb * np.log(n_obs),
        "tau_good": float(tau_good),
        "tau_bad": float(tau_bad),
        "delta_log_tau_asym": float(np.log(tau_bad) - np.log(tau_good)),
        "nll_asym": nll_a,
        "aic_asym": 2.0 * nll_a + 2.0 * k_a,
        "bic_asym": 2.0 * nll_a + k_a * np.log(n_obs),
        "beta_p": float(beta_t[1]),
        "beta_m": float(beta_t[2]) if link == "add" else float(beta_t[1]),
        "beta_p_sta": float(beta_fb[1]),
        "beta_p_vol": float(beta_fb[2]) if link == "add" else float(beta_fb[2]),
    }
    return row, pred_f_all, pred_t_all, p_mag_all


def _run_cohort(tdf, sdf, exp_name, link="add"):
    tdf = tdf.sort_values(["MID", "valence", "trial_idx"]).reset_index(drop=True)
    tdf["p_rc_fixed"] = np.nan
    tdf["p_rc_tunable"] = np.nan
    tdf["p_mag_only"] = np.nan

    rows = []
    for (mid, val), sub in tdf.groupby(["MID", "valence"]):
        idx = sub.index.to_numpy()
        row, pf, pt, pm = _fit_subject_valence(sub, link=link)
        tdf.loc[idx, "p_rc_fixed"] = pf
        tdf.loc[idx, "p_rc_tunable"] = pt
        tdf.loc[idx, "p_mag_only"] = pm
        rows.append(row)

    fdf = pd.DataFrame(rows)
    merge_cols = [c for c in ["MID", "group", "group_bin", "group_p_c", "g", "F1_anx", "F2_dep", "anx_z", "dep_z", "BDI", "STAI_Trait"] if c in sdf.columns]
    fdf = fdf.merge(sdf[merge_cols].drop_duplicates("MID"), on="MID", how="left")
    return fdf, tdf


def _mixed_anova_2way(df_long, subj_col, between_col, within_col, dv_col):
    g_levels = sorted(df_long[between_col].unique())
    w_levels = sorted(df_long[within_col].unique())
    piv = df_long.pivot(index=subj_col, columns=within_col, values=dv_col).dropna()
    grp = df_long.drop_duplicates(subj_col).set_index(subj_col).loc[piv.index, between_col]
    n_tot = len(piv)
    n0 = int((grp == g_levels[0]).sum())
    n1 = int((grp == g_levels[1]).sum())
    diff_w = (piv[w_levels[0]] - piv[w_levels[1]]).to_numpy()
    mean_w = (0.5 * (piv[w_levels[0]] + piv[w_levels[1]])).to_numpy()
    t_g, p_g = stats.ttest_ind(mean_w[grp == g_levels[0]], mean_w[grp == g_levels[1]], equal_var=False)
    t_w, p_w = stats.ttest_1samp(diff_w, 0.0)
    t_int, p_int = stats.ttest_ind(diff_w[grp == g_levels[0]], diff_w[grp == g_levels[1]], equal_var=False)
    return {
        "n_total": int(n_tot),
        "n_g0": n0,
        "n_g1": n1,
        "main_between_F": float(t_g ** 2),
        "main_between_p": float(p_g),
        "main_within_F": float(t_w ** 2),
        "main_within_p": float(p_w),
        "interaction_F": float(t_int ** 2),
        "interaction_p": float(p_int),
    }


def _three_way_valence_interaction(fdf, group_col="group_bin"):
    piv_g = fdf[fdf["valence"] == "gain"].set_index("MID")["delta_log_tau"]
    piv_l = fdf[fdf["valence"] == "loss"].set_index("MID")["delta_log_tau"]
    common = piv_g.index.intersection(piv_l.index)
    grp = fdf.drop_duplicates("MID").set_index("MID").loc[common, group_col]
    diff_val = (piv_g.loc[common] - piv_l.loc[common]).to_numpy()
    g_levels = sorted(grp.unique())
    t_3w, p_3w = stats.ttest_ind(diff_val[grp == g_levels[0]], diff_val[grp == g_levels[1]], equal_var=False)
    t_val, p_val = stats.ttest_1samp(diff_val, 0.0)
    return {
        "n_both_valences": int(len(common)),
        "valence_on_tuning_mean_gain_minus_loss": float(np.mean(diff_val)),
        "valence_on_tuning_t": float(t_val),
        "valence_on_tuning_p": float(p_val),
        "group_x_vol_x_valence_t": float(t_3w),
        "group_x_vol_x_valence_F": float(t_3w ** 2),
        "group_x_vol_x_valence_p": float(p_3w),
    }


def _compute_gagne_bode(tdf, grp_map, grp_col_name, exp_name):
    df = tdf[tdf["choice"].notna()].copy()
    is_gain = df["valence"] == "gain"
    df["fav_sign"] = np.where(is_gain, np.where(df["psi_true"] > 0.5, 1.0, -1.0), np.where(df["psi_true"] < 0.5, 1.0, -1.0))
    df["track_emp"] = df["fav_sign"] * (df["choice"] - df["p_mag_only"])
    df["track_fix"] = df["fav_sign"] * (df["p_rc_fixed"] - df["p_mag_only"])
    df["track_tun"] = df["fav_sign"] * (df["p_rc_tunable"] - df["p_mag_only"])
    df["grp"] = df["MID"].map(grp_map)
    df = df[df["grp"].notna()].copy()
    df["pos_in_blk"] = df["trial_idx"] % 90

    rows = []
    for grp_val, gsub in df.groupby("grp"):
        vol_sub = gsub[(gsub["block"] == "volatile") & (gsub["pos_in_blk"] >= 20) & (gsub["pos_in_blk"] < 80)].copy()
        vol_sub["pos_20"] = vol_sub["pos_in_blk"] % 20
        sta_sub = gsub[gsub["block"] == "stable"].copy()
        for regime_lbl, rsub, pos_col, L in [
            ("stable_90", sta_sub, "pos_in_blk", 90),
            ("volatile_20", vol_sub, "pos_20", 20),
        ]:
            tr_emp = rsub.groupby(["MID", pos_col])["track_emp"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
            tr_fix = rsub.groupby(["MID", pos_col])["track_fix"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
            tr_tun = rsub.groupby(["MID", pos_col])["track_tun"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
            m_emp = _bode_metrics_from_halfcycle(tr_emp)
            m_fix = _bode_metrics_from_halfcycle(tr_fix)
            m_tun = _bode_metrics_from_halfcycle(tr_tun)
            rows.append(
                {
                    "dataset": exp_name,
                    "group_col": grp_col_name,
                    "group_val": str(grp_val),
                    "regime": regime_lbl,
                    "L": int(L),
                    "omega": m_emp["omega"],
                    "emp_amp_h1": m_emp["amp_h1"],
                    "fix_amp_h1": m_fix["amp_h1"],
                    "tun_amp_h1": m_tun["amp_h1"],
                    "emp_phase_rad": m_emp["phase_rad_h1"],
                    "fix_phase_rad": m_fix["phase_rad_h1"],
                    "tun_phase_rad": m_tun["phase_rad_h1"],
                    "emp_lag_trials": m_emp["lag_trials_h1"],
                    "fix_lag_trials": m_fix["lag_trials_h1"],
                    "tun_lag_trials": m_tun["lag_trials_h1"],
                }
            )
    bdf = pd.DataFrame(rows)
    for grp_val, gsub in bdf.groupby("group_val"):
        ref_row = gsub[gsub["regime"] == "stable_90"].iloc[0]
        scale = max(float(ref_row["tun_amp_h1"]), 1e-6)
        idx = bdf["group_val"] == grp_val
        bdf.loc[idx, "emp_gain_norm"] = bdf.loc[idx, "emp_amp_h1"] / scale
        bdf.loc[idx, "fix_gain_norm"] = bdf.loc[idx, "fix_amp_h1"] / scale
        bdf.loc[idx, "tun_gain_norm"] = bdf.loc[idx, "tun_amp_h1"] / scale
    return bdf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()

    if args.fetch_only:
        fetch_gagne_datasets()
        return

    OUT_EXP1.parent.mkdir(parents=True, exist_ok=True)
    t1 = pd.read_parquet(EXP1_TRIALS)
    s1 = pd.read_parquet(EXP1_SUBJS)
    t2 = pd.read_parquet(EXP2_TRIALS)
    s2 = pd.read_parquet(EXP2_SUBJS)

    f1_add, t1_add = _run_cohort(t1, s1, "Exp1", link="add")
    f1_eu, t1_eu = _run_cohort(t1, s1, "Exp1", link="eu")
    bic_add = float(f1_add["bic_tunable"].sum())
    bic_eu = float(f1_eu["bic_tunable"].sum())
    primary_link = "add" if bic_add <= bic_eu else "eu"
    f1_pri, t1_pri = (f1_add, t1_add) if primary_link == "add" else (f1_eu, t1_eu)
    f1_alt = f1_eu if primary_link == "add" else f1_add

    f2_pri, t2_pri = _run_cohort(t2, s2, "Exp2", link=primary_link)
    f2_alt, _ = _run_cohort(t2, s2, "Exp2", link=("eu" if primary_link == "add" else "add"))

    f1_pri.to_csv(OUT_EXP1, index=False)
    f2_pri.to_csv(OUT_EXP2, index=False)

    exp1_subj = (
        f1_pri.groupby("MID")
        .agg(
            delta_log_tau=("delta_log_tau", "mean"),
            delta_log_tau_freeb=("delta_log_tau_freeb", "mean"),
            tau_stable=("tau_stable", "median"),
            tau_volatile=("tau_volatile", "median"),
            tau_fixed=("tau_fixed", "median"),
            beta_p=("beta_p", "mean"),
            group_bin=("group_bin", "first"),
            group=("group", "first"),
            g=("g", "first"),
        )
        .reset_index()
    )
    exp1_subj = exp1_subj[exp1_subj["group_bin"].isin(["HC", "MDD_GAD"])].copy()
    hc_vals = exp1_subj[exp1_subj["group_bin"] == "HC"]["delta_log_tau"].to_numpy()
    pt_vals = exp1_subj[exp1_subj["group_bin"] == "MDD_GAD"]["delta_log_tau"].to_numpy()

    exp1_long_vol = pd.concat(
        [
            exp1_subj[["MID", "group_bin", "tau_stable"]].rename(columns={"tau_stable": "tau"}).assign(vol="0_stable"),
            exp1_subj[["MID", "group_bin", "tau_volatile"]].rename(columns={"tau_volatile": "tau"}).assign(vol="1_volatile"),
        ],
        ignore_index=True,
    )
    exp1_long_vol["log_tau"] = np.log(exp1_long_vol["tau"])

    f1_clean = f1_pri[(f1_pri["beta_p"] > 0.05) & (f1_pri["tau_stable"] > 1.05) & (f1_pri["tau_stable"] < 98.0) & (f1_pri["tau_volatile"] > 1.05) & (f1_pri["tau_volatile"] < 98.0)]
    exp1_clean_subj = f1_clean.groupby("MID").agg(delta_log_tau=("delta_log_tau", "mean"), group_bin=("group_bin", "first")).dropna()

    exp2_subj = (
        f2_pri.groupby("MID")
        .agg(
            delta_log_tau=("delta_log_tau", "mean"),
            delta_log_tau_freeb=("delta_log_tau_freeb", "mean"),
            delta_log_tau_asym=("delta_log_tau_asym", "mean"),
            tau_stable=("tau_stable", "median"),
            tau_volatile=("tau_volatile", "median"),
            tau_fixed=("tau_fixed", "median"),
            beta_p=("beta_p", "mean"),
            g=("g", "first"),
            anx_z=("anx_z", "first"),
            dep_z=("dep_z", "first"),
        )
        .reset_index()
    )

    def _corr_pair(df_c, x_col, y_col):
        sub_c = df_c[[x_col, y_col]].dropna()
        r_p, p_p = stats.pearsonr(sub_c[x_col], sub_c[y_col])
        r_s, p_s = stats.spearmanr(sub_c[x_col], sub_c[y_col])
        return {"n": int(len(sub_c)), "pearson_r": float(r_p), "pearson_p": float(p_p), "spearman_rho": float(r_s), "spearman_p": float(p_s)}

    X_ols = np.column_stack([np.ones(len(exp2_subj)), exp2_subj["g"].to_numpy(), exp2_subj["beta_p"].to_numpy()])
    y_ols = exp2_subj["delta_log_tau"].to_numpy()
    b_ols, _, _, _ = np.linalg.lstsq(X_ols, y_ols, rcond=None)
    resid_ols = y_ols - X_ols @ b_ols
    s2_ols = np.sum(resid_ols ** 2) / (len(y_ols) - 3)
    cov_ols = s2_ols * np.linalg.inv(X_ols.T @ X_ols)
    se_ols = np.sqrt(np.diag(cov_ols))
    t_g_ols = float(b_ols[1] / se_ols[1])
    p_g_ols = float(2.0 * stats.t.sf(abs(t_g_ols), df=len(y_ols) - 3))

    grp_map_e1 = s1.set_index("MID")["group_bin"].to_dict()
    bode_e1 = _compute_gagne_bode(t1_pri, grp_map_e1, "group_bin", "Exp1")

    q25, q75 = exp2_subj["g"].quantile(0.25), exp2_subj["g"].quantile(0.75)
    grp_map_e2 = {}
    for _, r in exp2_subj.iterrows():
        if r["g"] <= q25:
            grp_map_e2[r["MID"]] = "Low_g_Q1"
        elif r["g"] >= q75:
            grp_map_e2[r["MID"]] = "High_g_Q4"
    bode_e2 = _compute_gagne_bode(t2_pri, grp_map_e2, "g_quartile", "Exp2")
    pd.concat([bode_e1, bode_e2], ignore_index=True).to_csv(OUT_BODE, index=False)

    summary = {
        "link_selection_exp1": {"add_bic_sum": bic_add, "eu_bic_sum": bic_eu, "primary_link": primary_link},
        "exp1": {
            "n_fits_total": int(len(f1_pri)),
            "n_subjects": int(len(exp1_subj)),
            "overall_tuning_delta_log_tau": _paired_stats(exp1_subj["delta_log_tau"]),
            "bic_fixed_minus_tunable": _paired_stats(f1_pri["bic_fixed"] - f1_pri["bic_tunable"]),
            "aic_fixed_minus_tunable": _paired_stats(f1_pri["aic_fixed"] - f1_pri["aic_tunable"]),
            "hc_vs_patient_pooled": _group_stats(hc_vals, pt_vals),
            "hc_vs_patient_gain": _group_stats(
                f1_pri[(f1_pri["group_bin"] == "HC") & (f1_pri["valence"] == "gain")]["delta_log_tau"],
                f1_pri[(f1_pri["group_bin"] == "MDD_GAD") & (f1_pri["valence"] == "gain")]["delta_log_tau"],
            ),
            "hc_vs_patient_loss": _group_stats(
                f1_pri[(f1_pri["group_bin"] == "HC") & (f1_pri["valence"] == "loss")]["delta_log_tau"],
                f1_pri[(f1_pri["group_bin"] == "MDD_GAD") & (f1_pri["valence"] == "loss")]["delta_log_tau"],
            ),
            "hc_vs_patient_free_beta": _group_stats(
                exp1_subj[exp1_subj["group_bin"] == "HC"]["delta_log_tau_freeb"],
                exp1_subj[exp1_subj["group_bin"] == "MDD_GAD"]["delta_log_tau_freeb"],
            ),
            "hc_vs_patient_alt_link": _group_stats(
                f1_alt[f1_alt["group_bin"] == "HC"].groupby("MID")["delta_log_tau"].mean(),
                f1_alt[f1_alt["group_bin"] == "MDD_GAD"].groupby("MID")["delta_log_tau"].mean(),
            ),
            "hc_vs_patient_nonboundary_sensitivity": _group_stats(
                exp1_clean_subj[exp1_clean_subj["group_bin"] == "HC"]["delta_log_tau"],
                exp1_clean_subj[exp1_clean_subj["group_bin"] == "MDD_GAD"]["delta_log_tau"],
            ),
            "group_x_vol_anova": _mixed_anova_2way(exp1_long_vol, "MID", "group_bin", "vol", "log_tau"),
            "group_x_vol_x_valence": _three_way_valence_interaction(f1_pri[f1_pri["group_bin"].isin(["HC", "MDD_GAD"])]),
            "exp1_g_corr_delta_log_tau": _corr_pair(exp1_subj, "g", "delta_log_tau"),
            "asym_rc_delta_log_tau": _paired_stats(f1_pri["delta_log_tau_asym"]),
            "asym_hc_vs_patient": _group_stats(
                f1_pri[f1_pri["group_bin"] == "HC"].groupby("MID")["delta_log_tau_asym"].mean(),
                f1_pri[f1_pri["group_bin"] == "MDD_GAD"].groupby("MID")["delta_log_tau_asym"].mean(),
            ),
        },
        "exp2": {
            "n_fits_total": int(len(f2_pri)),
            "n_subjects": int(len(exp2_subj)),
            "overall_tuning_delta_log_tau": _paired_stats(exp2_subj["delta_log_tau"]),
            "bic_fixed_minus_tunable": _paired_stats(f2_pri["bic_fixed"] - f2_pri["bic_tunable"]),
            "aic_fixed_minus_tunable": _paired_stats(f2_pri["aic_fixed"] - f2_pri["aic_tunable"]),
            "g_vs_delta_log_tau_pooled": _corr_pair(exp2_subj, "g", "delta_log_tau"),
            "g_vs_delta_log_tau_gain": _corr_pair(f2_pri[f2_pri["valence"] == "gain"], "g", "delta_log_tau"),
            "g_vs_delta_log_tau_loss": _corr_pair(f2_pri[f2_pri["valence"] == "loss"], "g", "delta_log_tau"),
            "anx_vs_delta_log_tau": _corr_pair(exp2_subj, "anx_z", "delta_log_tau"),
            "dep_vs_delta_log_tau": _corr_pair(exp2_subj, "dep_z", "delta_log_tau"),
            "g_vs_delta_log_tau_free_beta": _corr_pair(exp2_subj, "g", "delta_log_tau_freeb"),
            "g_vs_delta_log_tau_alt_link": _corr_pair(f2_alt.groupby("MID").agg(delta_log_tau=("delta_log_tau", "mean"), g=("g", "first")), "g", "delta_log_tau"),
            "ols_delta_log_tau_on_g_and_beta": {"b_g": float(b_ols[1]), "se_g": float(se_ols[1]), "t_g": t_g_ols, "p_g": p_g_ols, "b_beta": float(b_ols[2])},
            "valence_on_tuning_gain_vs_loss": _paired_stats(
                f2_pri[f2_pri["valence"] == "gain"].set_index("MID")["delta_log_tau"] - f2_pri[f2_pri["valence"] == "loss"].set_index("MID")["delta_log_tau"]
            ),
            "asym_rc_gain_vs_loss": _paired_stats(
                f2_pri[f2_pri["valence"] == "gain"].set_index("MID")["delta_log_tau_asym"] - f2_pri[f2_pri["valence"] == "loss"].set_index("MID")["delta_log_tau_asym"]
            ),
            "g_vs_asym_rc": _corr_pair(exp2_subj, "g", "delta_log_tau_asym"),
        },
        "bode_curves": pd.concat([bode_e1, bode_e2], ignore_index=True).to_dict(orient="records"),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))

    e1_hc = summary["exp1"]["hc_vs_patient_pooled"]
    e2_g = summary["exp2"]["g_vs_delta_log_tau_pooled"]
    print(
        f"Link={primary_link} (add BIC={bic_add:.1f}, eu BIC={bic_eu:.1f}) | "
        f"Exp1 HC (n={e1_hc['n_a']}, m={e1_hc['mean_a']:.3f}) vs MDD/GAD (n={e1_hc['n_b']}, m={e1_hc['mean_b']:.3f}): "
        f"d={e1_hc['cohens_d']:.3f}, p_t={e1_hc['p_t']:.4g}, p_u={e1_hc['p_u']:.4g}"
    )
    print(
        f"Exp2 (N={e2_g['n']}): g vs d_log_tau r={e2_g['pearson_r']:.3f} (p={e2_g['pearson_p']:.4g}), "
        f"rho={e2_g['spearman_rho']:.3f} (p={e2_g['spearman_p']:.4g}); "
        f"gain r={summary['exp2']['g_vs_delta_log_tau_gain']['pearson_r']:.3f} (p={summary['exp2']['g_vs_delta_log_tau_gain']['pearson_p']:.4g}), "
        f"loss r={summary['exp2']['g_vs_delta_log_tau_loss']['pearson_r']:.3f} (p={summary['exp2']['g_vs_delta_log_tau_loss']['pearson_p']:.4g})"
    )


if __name__ == "__main__":
    main()
