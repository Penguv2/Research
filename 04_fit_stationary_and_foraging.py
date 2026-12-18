import argparse
import collections
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numba
import numpy as np
import pandas as pd
import requests
from scipy import optimize, stats

TJUXC_PATH = Path("data/v4_datasets/tjuxc_reversal.parquet")
DANDI_PARQUET = Path("data/bode_paper/mouse_foraging_trials.parquet")
HANHOU_PARQUET = Path("data/bode_paper/mouse_hanhou_foraging.parquet")

OUT_HUMAN = Path("outputs/act3_human_stationary_fits.csv")
OUT_MOUSE = Path("outputs/act3_mouse_fits.csv")
OUT_BODE = Path("outputs/act3_mouse_bode_curves.csv")
OUT_SUMMARY = Path("outputs/act3_summary.json")

TAU_MIN = 1.0
TAU_MAX = 100.0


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
            tau = tau_arr[regime[i]]
            curr = curr + (1.0 / tau) * (u[i - 1] - curr)
        y[i] = curr
    return y


@numba.njit
def _rc_filter_causal_vol_1d(u, sess_start, tau0, eta):
    n = len(u)
    y = np.zeros(n, dtype=np.float64)
    curr = 0.0
    v_err = 1.0
    alpha_v = 0.05
    for i in range(n):
        if sess_start[i] == 1:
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


@numba.njit
def _foraging_2port_fixed(choice_sign, reward, sess_start, tau, forget=0.0):
    n = len(choice_sign)
    y = np.zeros(n, dtype=np.float64)
    alpha = 1.0 / tau
    ql = 0.0
    qr = 0.0
    for i in range(n):
        if sess_start[i] == 1:
            ql = 0.0
            qr = 0.0
        y[i] = qr - ql
        c = choice_sign[i]
        r = reward[i]
        leak = forget if forget > 0.0 else alpha
        if c > 0.0:
            qr = qr + alpha * (r - qr)
            ql = ql * (1.0 - leak)
        elif c < 0.0:
            ql = ql + alpha * (r - ql)
            qr = qr * (1.0 - leak)
    return y


@numba.njit
def _foraging_2port_regime(choice_sign, reward, sess_start, regime, tau_arr):
    n = len(choice_sign)
    y = np.zeros(n, dtype=np.float64)
    ql = 0.0
    qr = 0.0
    for i in range(n):
        if sess_start[i] == 1:
            ql = 0.0
            qr = 0.0
        y[i] = qr - ql
        alpha = 1.0 / tau_arr[regime[i]]
        c = choice_sign[i]
        r = reward[i]
        if c > 0.0:
            qr = qr + alpha * (r - qr)
            ql = ql * (1.0 - alpha)
        elif c < 0.0:
            ql = ql + alpha * (r - ql)
            qr = qr * (1.0 - alpha)
    return y


@numba.njit
def _foraging_2port_causal_vol(choice_sign, reward, sess_start, tau0, eta):
    n = len(choice_sign)
    y = np.zeros(n, dtype=np.float64)
    ql = 0.0
    qr = 0.0
    v_err = 0.25
    alpha_v = 0.05
    for i in range(n):
        if sess_start[i] == 1:
            ql = 0.0
            qr = 0.0
            v_err = 0.25
        y[i] = qr - ql
        tau_t = tau0 * np.exp(eta * (v_err - 0.25) * 4.0)
        if tau_t < TAU_MIN:
            tau_t = TAU_MIN
        elif tau_t > TAU_MAX:
            tau_t = TAU_MAX
        alpha = 1.0 / tau_t
        c = choice_sign[i]
        r = reward[i]
        if c > 0.0:
            err = r - qr
            qr = qr + alpha * err
            ql = ql * (1.0 - alpha)
            v_err = (1.0 - alpha_v) * v_err + alpha_v * (err * err)
        elif c < 0.0:
            err = r - ql
            ql = ql + alpha * err
            qr = qr * (1.0 - alpha)
            v_err = (1.0 - alpha_v) * v_err + alpha_v * (err * err)
    return y


@numba.njit
def _foraging_2port_asym(choice_sign, reward, sess_start, tau_pos, tau_neg):
    n = len(choice_sign)
    y = np.zeros(n, dtype=np.float64)
    a_pos = 1.0 / tau_pos
    a_neg = 1.0 / tau_neg
    a_leak = 0.5 * (a_pos + a_neg)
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


def _logistic_nll(X, choice_bin, valid_mask, l2=1e-4):
    Xv = X[valid_mask]
    yv = choice_bin[valid_mask]
    p_dim = Xv.shape[1]
    beta = np.zeros(p_dim, dtype=np.float64)
    for _ in range(15):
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
    }


def _annotate_blocks(df, sess_col="session_id", pl_col="p_left", pr_col="p_right"):
    df = df.sort_values(["mouse_id", sess_col, "trial_idx"]).reset_index(drop=True)
    new_blk = (
        (df["mouse_id"] != df["mouse_id"].shift(1))
        | (df[sess_col] != df[sess_col].shift(1))
        | (np.abs(df[pl_col] - df[pl_col].shift(1).fillna(df[pl_col])) > 1e-6)
        | (np.abs(df[pr_col] - df[pr_col].shift(1).fillna(df[pr_col])) > 1e-6)
    )
    df["block_id"] = new_blk.cumsum()
    blk_len = df.groupby("block_id").size().rename("L_block")
    df = df.join(blk_len, on="block_id")
    df["pos_in_block"] = df.groupby("block_id").cumcount()
    first_blk = df.groupby(["mouse_id", sess_col])["block_id"].transform("min")
    df["first_blk_in_session"] = df["block_id"] == first_blk
    return df


def fetch_mouse_datasets():
    DANDI_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    screening_log = [
        {
            "candidate": "Grossman_Bari_Cohen_2022_Dryad",
            "source": "doi:10.5061/dryad.cz8w9gj4s",
            "status": "blocked_auth_or_cloudflare",
            "note": "Dryad API /download returned 401 and file_stream returned 403 Cloudflare block.",
        },
        {
            "candidate": "Hattori_2023_Zenodo_8378063",
            "source": "zenodo.org/records/8378063",
            "status": "deferred_size",
            "note": "Single monolithic 6.51 GB archive bundling 2p imaging arrays.",
        },
        {
            "candidate": "Akam_2021_OSF_8jwhm",
            "source": "osf.io/8jwhm",
            "status": "rejected_design",
            "note": "Reversal triggered by mouse choice accuracy threshold (0.75), confounding block length with learning.",
        },
    ]

    rf = requests.get("https://api.github.com/repos/hanhou/Dynamic-Foraging/contents/export", timeout=20).json()
    hh_rows = []
    for item in rf:
        mouse_id = item["name"].replace(".npz", "")
        raw = requests.get(item["download_url"], timeout=30).content
        npz = np.load(io.BytesIO(raw), allow_pickle=True)
        choice_raw = np.asarray(npz["choice"], dtype=int)
        reward = np.asarray(npz["reward"], dtype=float)
        p1 = np.asarray(npz["p1"], dtype=float)
        p2 = np.asarray(npz["p2"], dtype=float)
        sess = np.asarray(npz["session"], dtype=int)
        valid = np.isin(choice_raw, [1, 2])
        c_sign = np.where(choice_raw[valid] == 2, 1.0, -1.0)
        sub = pd.DataFrame(
            {
                "mouse_id": mouse_id,
                "session_id": [f"{mouse_id}_s{int(s):03d}" for s in sess[valid]],
                "trial_idx": np.arange(int(valid.sum()), dtype=int),
                "choice": c_sign,
                "reward": reward[valid].astype(float),
                "p_left": p1[valid],
                "p_right": p2[valid],
            }
        )
        hh_rows.append(sub)

    hh_df = _annotate_blocks(pd.concat(hh_rows, ignore_index=True))
    m_med_l = hh_df.groupby("mouse_id")["L_block"].median()
    hh_df["cohort_regime"] = hh_df["mouse_id"].map(lambda m: "volatile" if m_med_l[m] < 55.0 else "stable")
    sess_med = hh_df.groupby(["mouse_id", "session_id"])["L_block"].median().rename("sess_med_L")
    hh_df = hh_df.join(sess_med, on=["mouse_id", "session_id"])
    m_sess_split = hh_df.groupby("mouse_id")["sess_med_L"].median()
    hh_df["vol_regime"] = np.where(
        hh_df["sess_med_L"] <= hh_df["mouse_id"].map(m_sess_split),
        "volatile",
        "stable",
    )
    hh_df.to_parquet(HANHOU_PARQUET, index=False)
    screening_log.append(
        {
            "candidate": "HanHou_Janelia_DynamicForaging",
            "source": "github.com/hanhou/Dynamic-Foraging/export",
            "status": "PASSED_sustained_cohort",
            "n_mice": int(hh_df["mouse_id"].nunique()),
            "n_trials": int(len(hh_df)),
            "note": "15 mice across sustained L~40 (FOR07-10,HC16) vs L~80 (FOR01-06,11-14) schedules plus within-mouse session variation.",
        }
    )

    assets = []
    url = "https://api.dandiarchive.org/api/dandisets/001767/versions/draft/assets/?page_size=200"
    while url:
        r = requests.get(url, timeout=20).json()
        assets.extend(r.get("results", []))
        url = r.get("next")

    by_sub = collections.defaultdict(list)
    for a in assets:
        if a["path"].endswith(".nwb"):
            by_sub[a["path"].split("/")[0]].append(a)
    cand_assets = [a for k, v in sorted(by_sub.items()) if len(v) >= 4 for a in v]

    def parse_nwb(a):
        sub_id = a["path"].split("/")[0]
        ses_id = Path(a["path"]).stem.replace("_behavior", "")
        b = None
        for _ in range(2):
            try:
                r_dl = requests.get(f"https://api.dandiarchive.org/api/assets/{a['asset_id']}/download/", timeout=(10, 20))
                if r_dl.ok:
                    b = r_dl.content
                    break
            except Exception:
                continue
        if b is None:
            return None
        try:
            with h5py.File(io.BytesIO(b), "r") as f:
                t = f["intervals/trials"]
                pl = np.asarray(t["left_reward_prob"], dtype=float)
                pr = np.asarray(t["right_reward_prob"], dtype=float)
                cl = np.asarray(t["chose_left"], dtype=bool)
                cr = np.asarray(t["chose_right"], dtype=bool)
                rew = np.asarray(t["was_rewarded"], dtype=float)
                c_las = np.asarray(t["center_laser"], dtype=bool) if "center_laser" in t else np.zeros(len(pl), dtype=bool)
                s_las = np.asarray(t["side_laser"], dtype=bool) if "side_laser" in t else np.zeros(len(pl), dtype=bool)
        except Exception:
            return None
        if np.any(c_las | s_las):
            return None
        valid = (cl ^ cr) & np.isfinite(pl) & np.isfinite(pr) & np.isfinite(rew)
        if int(valid.sum()) < 100:
            return None
        c_sign = np.where(cr[valid], 1.0, -1.0)
        return pd.DataFrame(
            {
                "mouse_id": sub_id,
                "session_id": ses_id,
                "trial_idx": np.arange(int(valid.sum()), dtype=int),
                "choice": c_sign,
                "reward": rew[valid],
                "p_left": pl[valid],
                "p_right": pr[valid],
            }
        )

    parsed = []
    with ThreadPoolExecutor(12) as ex:
        for idx_a, df_s in enumerate(ex.map(parse_nwb, cand_assets), 1):
            if df_s is not None:
                parsed.append(df_s)
            if idx_a % 50 == 0:
                print(f"DANDI 001767 progress: {idx_a}/{len(cand_assets)} ({len(parsed)} clean)", flush=True)

    dandi_df = _annotate_blocks(pd.concat(parsed, ignore_index=True))
    sess_counts = dandi_df.groupby("mouse_id")["session_id"].nunique()
    keep_mice = sess_counts[sess_counts >= 3].index
    dandi_df = dandi_df[dandi_df["mouse_id"].isin(keep_mice)].copy().reset_index(drop=True)
    sess_med_d = dandi_df.groupby(["mouse_id", "session_id"])["L_block"].median().rename("sess_med_L")
    dandi_df = dandi_df.join(sess_med_d, on=["mouse_id", "session_id"])
    m_split_d = dandi_df.groupby("mouse_id")["sess_med_L"].median()
    dandi_df["vol_regime"] = np.where(
        dandi_df["sess_med_L"] <= dandi_df["mouse_id"].map(m_split_d),
        "volatile",
        "stable",
    )
    dandi_df.to_parquet(DANDI_PARQUET, index=False)
    screening_log.append(
        {
            "candidate": "DANDI_001767_Chantranupong_Sabatini_2023",
            "source": "dandiarchive.org/dandiset/001767",
            "status": "PASSED_primary_N49",
            "n_mice": int(dandi_df["mouse_id"].nunique()),
            "n_sessions": int(dandi_df["session_id"].nunique()),
            "n_trials": int(len(dandi_df)),
            "note": "Zero-laser sessions across 49 multi-session mice with variable block lengths.",
        }
    )

    OUT_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    fetch_log = Path("outputs/act3_fetch_log.json")
    fetch_log.write_text(json.dumps(screening_log, indent=2))
    print(f"Fetched HanHou: N={hh_df['mouse_id'].nunique()} mice, {len(hh_df)} trials; DANDI 001767: N={dandi_df['mouse_id'].nunique()} mice, {len(dandi_df)} trials")


def _fit_1d_fixed(u, sess_start, c_bin, valid):
    X_one = np.ones((len(u), 1), dtype=np.float64)
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 30)

    def eval_f(tau_val):
        y = _rc_filter_fixed_1d(u, sess_start, float(tau_val))
        X = np.column_stack([X_one, y])
        return _logistic_nll(X, c_bin, valid)

    nlls = [eval_f(t)[0] for t in tau_grid]
    bi = int(np.argmin(nlls))
    lo = tau_grid[max(0, bi - 1)]
    hi = tau_grid[min(len(tau_grid) - 1, bi + 1)]
    opt = optimize.minimize_scalar(lambda lt: eval_f(np.exp(lt))[0], bounds=(np.log(lo), np.log(hi)), method="bounded")
    tau_fixed = float(np.exp(opt.x))
    nll, beta, _ = eval_f(tau_fixed)
    return tau_fixed, float(nll), float(beta[1])


def run_human_stationary_control():
    df = pd.read_parquet(TJUXC_PATH)
    df = df.sort_values(["participant_id", "block_nr", "trial_nr"]).reset_index(drop=True)
    mb_len = df.groupby(["participant_id", "block_nr", "miniblock_nr"]).size().rename("L_block")
    df = df.join(mb_len, on=["participant_id", "block_nr", "miniblock_nr"])

    regimes = [
        ("LV_stationary", df["volatility_cond"] == "LV", lambda sub: (sub["L_block"].to_numpy() <= 30).astype(np.int64)),
        ("HV_stationary", df["volatility_cond"] == "HV", lambda sub: (sub["L_block"].to_numpy() <= 16).astype(np.int64)),
        ("LVLN_single", df["block_cond"] == "lowvol_lownoise", None),
        ("LVHN_single", df["block_cond"] == "lowvol_highnoise", None),
        ("HVLN_single", df["block_cond"] == "highvol_lownoise", None),
        ("HVHN_single", df["block_cond"] == "highvol_highnoise", None),
    ]

    rows = []
    summary = {}
    for rname, rmask, split_fn in regimes:
        sub_reg = df[rmask].copy()
        reg_rows = []
        for pid, sub in sub_reg.groupby("participant_id"):
            sub = sub.sort_values(["block_nr", "trial_nr"])
            u = sub["u_blue"].to_numpy(dtype=np.float64)
            blk = sub["block_nr"].to_numpy()
            sess_start = np.ones(len(sub), dtype=np.int64)
            sess_start[1:] = (blk[1:] != blk[:-1]).astype(np.int64)
            cb = sub["choice_blue"].to_numpy(dtype=np.float64)
            valid = np.isin(cb, [-1.0, 1.0])
            c_bin = (cb == 1.0).astype(np.float64)
            n_obs = int(valid.sum())
            X_one = np.ones((len(sub), 1), dtype=np.float64)

            tau_f, nll_f, beta_f = _fit_1d_fixed(u, sess_start, c_bin, valid)
            aic_f = 2.0 * nll_f + 2.0 * 3
            bic_f = 2.0 * nll_f + 3.0 * np.log(n_obs)

            def eval_c(params):
                t0 = float(np.exp(np.clip(params[0], np.log(TAU_MIN), np.log(TAU_MAX))))
                eta = float(np.clip(params[1], -4.0, 4.0))
                y = _rc_filter_causal_vol_1d(u, sess_start, t0, eta)
                return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)[0]

            best_c = None
            for init_c in ([np.log(tau_f), 0.0], [np.log(tau_f), -0.6], [np.log(tau_f), 0.6]):
                res = optimize.minimize(eval_c, init_c, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-2, "fatol": 1e-3})
                if best_c is None or res.fun < best_c[0]:
                    best_c = (float(res.fun), res.x)
            nll_c, (lt0_c, eta_raw) = best_c
            tau0_c = float(np.exp(np.clip(lt0_c, np.log(TAU_MIN), np.log(TAU_MAX))))
            eta_c = float(np.clip(eta_raw, -4.0, 4.0))
            aic_c = 2.0 * nll_c + 2.0 * 4
            bic_c = 2.0 * nll_c + 4.0 * np.log(n_obs)

            row = {
                "regime": rname,
                "participant_id": str(pid),
                "n_trials": n_obs,
                "tau_fixed": tau_f,
                "beta_y": beta_f,
                "nll_fixed": nll_f,
                "aic_fixed": aic_f,
                "bic_fixed": bic_f,
                "tau0_causal": tau0_c,
                "eta_causal": eta_c,
                "nll_causal": nll_c,
                "aic_causal": aic_c,
                "bic_causal": bic_c,
            }

            if split_fn is not None:
                s_arr = split_fn(sub)

                def eval_s(lt_pair):
                    t_arr = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
                    y = _rc_filter_regime_1d(u, sess_start, s_arr, t_arr)
                    return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)[0]

                best_s = None
                for init_s in ([np.log(tau_f), np.log(tau_f)], [np.log(max(tau_f * 0.7, 1.2)), np.log(min(tau_f * 1.4, 80.0))]):
                    res = optimize.minimize(eval_s, init_s, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-2, "fatol": 1e-3})
                    if best_s is None or res.fun < best_s[0]:
                        best_s = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
                nll_s, (tau_long, tau_short) = best_s
                row.update(
                    {
                        "tau_long_mb": float(tau_long),
                        "tau_short_mb": float(tau_short),
                        "nll_split": nll_s,
                        "aic_split": 2.0 * nll_s + 2.0 * 4,
                        "bic_split": 2.0 * nll_s + 4.0 * np.log(n_obs),
                    }
                )
            reg_rows.append(row)

        rdf = pd.DataFrame(reg_rows)
        rows.extend(reg_rows)
        s_dict = {
            "n_subjects": int(len(rdf)),
            "tau_fixed_median": float(rdf["tau_fixed"].median()),
            "delta_bic_fixed_minus_causal": _paired_stats(rdf["bic_fixed"] - rdf["bic_causal"]),
            "delta_aic_fixed_minus_causal": _paired_stats(rdf["aic_fixed"] - rdf["aic_causal"]),
            "eta_causal": _paired_stats(rdf["eta_causal"]),
        }
        if split_fn is not None:
            s_dict["delta_bic_fixed_minus_split"] = _paired_stats(rdf["bic_fixed"] - rdf["bic_split"])
            s_dict["delta_aic_fixed_minus_split"] = _paired_stats(rdf["aic_fixed"] - rdf["aic_split"])
            s_dict["log_tau_long_minus_short"] = _paired_stats(np.log(rdf["tau_long_mb"]) - np.log(rdf["tau_short_mb"]))
        summary[rname] = s_dict

    return pd.DataFrame(rows), summary


def _fit_mouse_cohort(df, dataset_name, bins):
    df = df.sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    fit_rows = []
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 32)
    df["p_rc_fixed"] = np.nan
    df["p_rc_tunable"] = np.nan

    for mid, sub in df.groupby("mouse_id"):
        sub = sub.sort_values(["session_id", "trial_idx"])
        idx_g = sub.index.to_numpy()
        c_sign = sub["choice"].to_numpy(dtype=np.float64)
        rew = sub["reward"].to_numpy(dtype=np.float64)
        sids = sub["session_id"].to_numpy()
        sess_start = np.ones(len(sub), dtype=np.int64)
        sess_start[1:] = (sids[1:] != sids[:-1]).astype(np.int64)
        prev_c = np.zeros(len(sub), dtype=np.float64)
        prev_c[1:] = np.where(sess_start[1:] == 1, 0.0, c_sign[:-1])
        valid = np.isin(c_sign, [-1.0, 1.0])
        c_bin = (c_sign == 1.0).astype(np.float64)
        n_obs = int(valid.sum())
        X_one = np.ones((len(sub), 1), dtype=np.float64)

        def eval_fixed(tau_val, add_rep=False, forget=0.0):
            y = _foraging_2port_fixed(c_sign, rew, sess_start, float(tau_val), forget=forget)
            X = np.column_stack([X_one, y, prev_c]) if add_rep else np.column_stack([X_one, y])
            return _logistic_nll(X, c_bin, valid)

        grid_nlls = [eval_fixed(t)[0] for t in tau_grid]
        bi = int(np.argmin(grid_nlls))
        lo = tau_grid[max(0, bi - 1)]
        hi = tau_grid[min(len(tau_grid) - 1, bi + 1)]
        opt_f = optimize.minimize_scalar(lambda lt: eval_fixed(np.exp(lt))[0], bounds=(np.log(lo), np.log(hi)), method="bounded")
        tau_fixed = float(np.exp(opt_f.x))
        nll_fixed, beta_fixed, p_fixed = eval_fixed(tau_fixed)
        df.loc[idx_g[valid], "p_rc_fixed"] = p_fixed

        opt_fr = optimize.minimize_scalar(lambda lt: eval_fixed(np.exp(lt), add_rep=True)[0], bounds=(np.log(TAU_MIN), np.log(TAU_MAX)), method="bounded")
        tau_fixed_rep = float(np.exp(opt_fr.x))
        nll_fixed_rep = float(opt_fr.fun)

        reg = (sub["vol_regime"].to_numpy() == "volatile").astype(np.int64)

        def eval_tun(lt_pair, add_rep=False):
            t_arr = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
            y = _foraging_2port_regime(c_sign, rew, sess_start, reg, t_arr)
            X = np.column_stack([X_one, y, prev_c]) if add_rep else np.column_stack([X_one, y])
            return _logistic_nll(X, c_bin, valid)

        best_t = None
        for init_t in ([np.log(tau_fixed), np.log(tau_fixed)], [np.log(min(tau_fixed * 1.4, 70.0)), np.log(max(tau_fixed * 0.65, 1.3))]):
            res = optimize.minimize(lambda x: eval_tun(x)[0], init_t, method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-2, "fatol": 1e-3})
            if best_t is None or res.fun < best_t[0]:
                best_t = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
        nll_tun, (tau_stable, tau_volatile) = best_t
        _, beta_tun, p_tun = eval_tun(np.log([tau_stable, tau_volatile]))
        df.loc[idx_g[valid], "p_rc_tunable"] = p_tun

        res_tr = optimize.minimize(lambda x: eval_tun(x, add_rep=True)[0], np.log([tau_stable, tau_volatile]), method="Nelder-Mead", options={"maxiter": 180, "xatol": 1e-2, "fatol": 1e-3})
        nll_tun_rep = float(res_tr.fun)
        tau_s_rep, tau_v_rep = np.exp(np.clip(res_tr.x, np.log(TAU_MIN), np.log(TAU_MAX)))

        def eval_causal(params):
            t0 = float(np.exp(np.clip(params[0], np.log(TAU_MIN), np.log(TAU_MAX))))
            eta = float(np.clip(params[1], -4.0, 4.0))
            y = _foraging_2port_causal_vol(c_sign, rew, sess_start, t0, eta)
            return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)[0]

        best_c = None
        for init_c in ([np.log(tau_fixed), 0.0], [np.log(tau_fixed), -0.6], [np.log(tau_fixed), 0.6]):
            res = optimize.minimize(eval_causal, init_c, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-2, "fatol": 1e-3})
            if best_c is None or res.fun < best_c[0]:
                best_c = (float(res.fun), res.x)
        nll_c, (lt0_c, eta_raw) = best_c

        def eval_asym(lt_pair):
            tp, tn = np.exp(np.clip(lt_pair, np.log(TAU_MIN), np.log(TAU_MAX)))
            y = _foraging_2port_asym(c_sign, rew, sess_start, tp, tn)
            return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)[0]

        best_a = None
        for init_a in ([np.log(tau_fixed), np.log(tau_fixed)], [np.log(max(tau_fixed * 0.7, 1.3)), np.log(min(tau_fixed * 1.4, 70.0))]):
            res = optimize.minimize(eval_asym, init_a, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-2, "fatol": 1e-3})
            if best_a is None or res.fun < best_a[0]:
                best_a = (float(res.fun), np.exp(np.clip(res.x, np.log(TAU_MIN), np.log(TAU_MAX))))
        nll_a, (tau_pos, tau_neg) = best_a

        fit_rows.append(
            {
                "dataset": dataset_name,
                "mouse_id": str(mid),
                "n_trials": n_obs,
                "n_sessions": int(sub["session_id"].nunique()),
                "med_L_block": float(sub["L_block"].median()),
                "cohort_regime": str(sub["cohort_regime"].iloc[0]) if "cohort_regime" in sub.columns else "mixed",
                "tau_fixed": tau_fixed,
                "beta_y": float(beta_fixed[1]),
                "nll_fixed": nll_fixed,
                "aic_fixed": 2.0 * nll_fixed + 6.0,
                "bic_fixed": 2.0 * nll_fixed + 3.0 * np.log(n_obs),
                "tau_stable": float(tau_stable),
                "tau_volatile": float(tau_volatile),
                "nll_tunable": nll_tun,
                "aic_tunable": 2.0 * nll_tun + 8.0,
                "bic_tunable": 2.0 * nll_tun + 4.0 * np.log(n_obs),
                "tau_fixed_rep": tau_fixed_rep,
                "bic_fixed_rep": 2.0 * nll_fixed_rep + 4.0 * np.log(n_obs),
                "tau_stable_rep": float(tau_s_rep),
                "tau_volatile_rep": float(tau_v_rep),
                "bic_tunable_rep": 2.0 * nll_tun_rep + 5.0 * np.log(n_obs),
                "tau0_causal": float(np.exp(np.clip(lt0_c, np.log(TAU_MIN), np.log(TAU_MAX)))),
                "eta_causal": float(np.clip(eta_raw, -4.0, 4.0)),
                "aic_causal": 2.0 * nll_c + 8.0,
                "bic_causal": 2.0 * nll_c + 4.0 * np.log(n_obs),
                "tau_pos": float(tau_pos),
                "tau_neg": float(tau_neg),
                "aic_asym": 2.0 * nll_a + 8.0,
                "bic_asym": 2.0 * nll_a + 4.0 * np.log(n_obs),
            }
        )

    fit_df = pd.DataFrame(fit_rows)

    valid_b = df[(~df["first_blk_in_session"]) & (np.abs(df["p_right"] - df["p_left"]) > 0.05) & df["p_rc_fixed"].notna()].copy()
    valid_b["fav_sign"] = np.where(valid_b["p_right"] > valid_b["p_left"], 1.0, -1.0)
    valid_b["bias_emp"] = valid_b["fav_sign"] * valid_b["choice"]
    valid_b["bias_sim_fixed"] = valid_b["fav_sign"] * (2.0 * valid_b["p_rc_fixed"] - 1.0)
    valid_b["bias_sim_tun"] = valid_b["fav_sign"] * (2.0 * valid_b["p_rc_tunable"] - 1.0)

    dc_tau = float(fit_df["tau_fixed"].median())
    curve_rows = []
    for lo_l, hi_l, lbl, l_eval in bins:
        sub_b = valid_b[(valid_b["L_block"] >= lo_l) & (valid_b["L_block"] <= hi_l)]
        if sub_b.empty:
            continue
        sub_d = sub_b[sub_b["pos_in_block"] < l_eval]
        n_blks = int(sub_b["block_id"].nunique())
        mean_l = float(sub_b.groupby("block_id")["L_block"].first().mean())
        tr_emp = sub_d.groupby(["mouse_id", "pos_in_block"])["bias_emp"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        tr_fix = sub_d.groupby(["mouse_id", "pos_in_block"])["bias_sim_fixed"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        tr_tun = sub_d.groupby(["mouse_id", "pos_in_block"])["bias_sim_tun"].mean().unstack().mean(axis=0).to_numpy(dtype=float)
        m_emp = _bode_metrics_from_halfcycle(tr_emp)
        m_fix = _bode_metrics_from_halfcycle(tr_fix)
        m_tun = _bode_metrics_from_halfcycle(tr_tun)
        omega_eff = float(np.pi / mean_l)
        gain_an = float(1.0 / np.sqrt(1.0 + (omega_eff * dc_tau) ** 2))
        phase_an = float(np.arctan(omega_eff * dc_tau))
        curve_rows.append(
            {
                "dataset": dataset_name,
                "bin_label": lbl,
                "n_blocks": n_blks,
                "L_eval": int(l_eval),
                "L_mean": mean_l,
                "omega": omega_eff,
                "emp_amp_h1": m_emp["amp_h1"],
                "sim_amp_h1": m_fix["amp_h1"],
                "tun_amp_h1": m_tun["amp_h1"],
                "emp_phase_rad": m_emp["phase_rad_h1"],
                "sim_phase_rad": m_fix["phase_rad_h1"],
                "tun_phase_rad": m_tun["phase_rad_h1"],
                "rc_phase_analytic": phase_an,
                "emp_lag_trials_h1": m_emp["lag_trials_h1"],
                "sim_lag_trials_h1": m_fix["lag_trials_h1"],
                "rc_lag_trials_analytic": float(phase_an / omega_eff),
                "gain_rc_analytic": gain_an,
            }
        )

    cdf = pd.DataFrame(curve_rows).sort_values("omega").reset_index(drop=True)
    dc_est = float((cdf["sim_amp_h1"] / cdf["gain_rc_analytic"]).mean())
    cdf["emp_gain_norm"] = cdf["emp_amp_h1"] / dc_est
    cdf["sim_gain_norm"] = cdf["sim_amp_h1"] / dc_est
    cdf["tun_gain_norm"] = cdf["tun_amp_h1"] / dc_est

    r2_gain_fix = float(1.0 - np.sum((cdf["emp_gain_norm"] - cdf["sim_gain_norm"]) ** 2) / np.sum((cdf["emp_gain_norm"] - cdf["emp_gain_norm"].mean()) ** 2))
    r2_gain_tun = float(1.0 - np.sum((cdf["emp_gain_norm"] - cdf["tun_gain_norm"]) ** 2) / np.sum((cdf["emp_gain_norm"] - cdf["emp_gain_norm"].mean()) ** 2))
    rmse_gain_fix = float(np.sqrt(np.mean((cdf["emp_gain_norm"] - cdf["sim_gain_norm"]) ** 2)))
    rmse_phase_fix = float(np.sqrt(np.mean((cdf["emp_phase_rad"] - cdf["sim_phase_rad"]) ** 2)))
    rmse_lag_fix = float(np.sqrt(np.mean((cdf["emp_lag_trials_h1"] - cdf["sim_lag_trials_h1"]) ** 2)))

    summary = {
        "n_mice": int(len(fit_df)),
        "n_trials_total": int(fit_df["n_trials"].sum()),
        "tau_fixed_median": float(fit_df["tau_fixed"].median()),
        "tau_fixed_iqr": float(fit_df["tau_fixed"].quantile(0.75) - fit_df["tau_fixed"].quantile(0.25)),
        "tau_stable_median": float(fit_df["tau_stable"].median()),
        "tau_volatile_median": float(fit_df["tau_volatile"].median()),
        "log_tau_stable_minus_volatile": _paired_stats(np.log(fit_df["tau_stable"]) - np.log(fit_df["tau_volatile"])),
        "delta_bic_fixed_minus_tunable": _paired_stats(fit_df["bic_fixed"] - fit_df["bic_tunable"]),
        "delta_aic_fixed_minus_tunable": _paired_stats(fit_df["aic_fixed"] - fit_df["aic_tunable"]),
        "delta_bic_fixed_minus_tunable_rep": _paired_stats(fit_df["bic_fixed_rep"] - fit_df["bic_tunable_rep"]),
        "log_tau_stable_minus_volatile_rep": _paired_stats(np.log(fit_df["tau_stable_rep"]) - np.log(fit_df["tau_volatile_rep"])),
        "delta_bic_fixed_minus_causal": _paired_stats(fit_df["bic_fixed"] - fit_df["bic_causal"]),
        "delta_aic_fixed_minus_causal": _paired_stats(fit_df["aic_fixed"] - fit_df["aic_causal"]),
        "tau_pos_median": float(fit_df["tau_pos"].median()),
        "tau_neg_median": float(fit_df["tau_neg"].median()),
        "log_tau_neg_minus_pos": _paired_stats(np.log(fit_df["tau_neg"]) - np.log(fit_df["tau_pos"])),
        "delta_bic_fixed_minus_asym": _paired_stats(fit_df["bic_fixed"] - fit_df["bic_asym"]),
        "delta_aic_fixed_minus_asym": _paired_stats(fit_df["aic_fixed"] - fit_df["aic_asym"]),
        "bode_fit_metrics": {
            "dc_scale_est": dc_est,
            "r2_gain_fixed": r2_gain_fix,
            "r2_gain_tunable": r2_gain_tun,
            "rmse_gain_fixed": rmse_gain_fix,
            "rmse_phase_rad_fixed": rmse_phase_fix,
            "rmse_lag_trials_fixed": rmse_lag_fix,
            "emp_gain_slope": float(np.polyfit(cdf["omega"], cdf["emp_gain_norm"], 1)[0]),
            "sim_gain_slope": float(np.polyfit(cdf["omega"], cdf["sim_gain_norm"], 1)[0]),
        },
        "bode_bins": cdf.to_dict(orient="records"),
    }

    if "cohort_regime" in fit_df.columns and fit_df["cohort_regime"].nunique() == 2:
        g_sta = fit_df[fit_df["cohort_regime"] == "stable"]["tau_fixed"].to_numpy()
        g_vol = fit_df[fit_df["cohort_regime"] == "volatile"]["tau_fixed"].to_numpy()
        t_bw, p_bw = stats.ttest_ind(np.log(g_sta), np.log(g_vol), equal_var=False)
        u_bw, pu_bw = stats.mannwhitneyu(g_sta, g_vol, alternative="two-sided")
        summary["between_mouse_sustained_regime"] = {
            "n_stable_mice": int(len(g_sta)),
            "n_volatile_mice": int(len(g_vol)),
            "tau_stable_cohort_med": float(np.median(g_sta)),
            "tau_volatile_cohort_med": float(np.median(g_vol)),
            "log_tau_t": float(t_bw),
            "log_tau_p_t": float(p_bw),
            "mannwhitney_p": float(pu_bw),
        }

    return fit_df, cdf, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()

    if args.fetch_only:
        fetch_mouse_datasets()
        return

    OUT_HUMAN.parent.mkdir(parents=True, exist_ok=True)
    human_df, human_sum = run_human_stationary_control()
    human_df.to_csv(OUT_HUMAN, index=False)

    dandi_df = pd.read_parquet(DANDI_PARQUET)
    dandi_bins = [(15, 29, "15-29", 20), (30, 39, "30-39", 30), (40, 52, "40-52", 40), (53, 95, "53-95", 53)]
    fit_dandi, bode_dandi, sum_dandi = _fit_mouse_cohort(dandi_df, "DANDI_001767", dandi_bins)

    hh_df = pd.read_parquet(HANHOU_PARQUET)
    hh_bins = [(20, 42, "20-42", 25), (43, 65, "43-65", 43), (66, 90, "66-90", 66), (91, 160, "91-160", 90)]
    fit_hh, bode_hh, sum_hh = _fit_mouse_cohort(hh_df, "HanHou_Janelia", hh_bins)

    pd.concat([fit_dandi, fit_hh], ignore_index=True).to_csv(OUT_MOUSE, index=False)
    pd.concat([bode_dandi, bode_hh], ignore_index=True).to_csv(OUT_BODE, index=False)

    fetch_log_path = Path("outputs/act3_fetch_log.json")
    screening = json.loads(fetch_log_path.read_text()) if fetch_log_path.exists() else []
    summary = {
        "screening_log": screening,
        "human_stationary_tjuxc": human_sum,
        "DANDI_001767": sum_dandi,
        "HanHou_Janelia": sum_hh,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2))

    lv = human_sum["LV_stationary"]
    hv = human_sum["HV_stationary"]
    print(
        f"Human Stationary LV: Fixed vs Causal dBIC={lv['delta_bic_fixed_minus_causal']['mean']:.2f} "
        f"(Fixed wins {lv['delta_bic_fixed_minus_causal']['n_neg']}/{lv['n_subjects']}, p={lv['delta_bic_fixed_minus_causal']['p_t']:.3g}), "
        f"HV Fixed vs Causal dBIC={hv['delta_bic_fixed_minus_causal']['mean']:.2f} "
        f"(Fixed wins {hv['delta_bic_fixed_minus_causal']['n_neg']}/{hv['n_subjects']}, p={hv['delta_bic_fixed_minus_causal']['p_t']:.3g})"
    )
    print(
        f"DANDI 001767 (N={sum_dandi['n_mice']}): tau_fixed={sum_dandi['tau_fixed_median']:.2f}, "
        f"tau_sta={sum_dandi['tau_stable_median']:.2f}, tau_vol={sum_dandi['tau_volatile_median']:.2f} "
        f"(p_w={sum_dandi['log_tau_stable_minus_volatile']['wilcoxon_p']:.3g}), "
        f"Fixed wins BIC {sum_dandi['delta_bic_fixed_minus_tunable']['n_neg']}/{sum_dandi['n_mice']}, "
        f"Bode R2_gain={sum_dandi['bode_fit_metrics']['r2_gain_fixed']:.3f}, RMSE_phase={sum_dandi['bode_fit_metrics']['rmse_phase_rad_fixed']:.3f}"
    )
    print(
        f"HanHou Janelia (N={sum_hh['n_mice']}): tau_fixed={sum_hh['tau_fixed_median']:.2f}, "
        f"tau_sta={sum_hh['tau_stable_median']:.2f}, tau_vol={sum_hh['tau_volatile_median']:.2f} "
        f"(p_w={sum_hh['log_tau_stable_minus_volatile']['wilcoxon_p']:.3g}), "
        f"Between-cohort tau_sta={sum_hh['between_mouse_sustained_regime']['tau_stable_cohort_med']:.2f} vs "
        f"tau_vol={sum_hh['between_mouse_sustained_regime']['tau_volatile_cohort_med']:.2f} "
        f"(MW p={sum_hh['between_mouse_sustained_regime']['mannwhitney_p']:.3g}), "
        f"Bode R2_gain={sum_hh['bode_fit_metrics']['r2_gain_fixed']:.3f}, RMSE_phase={sum_hh['bode_fit_metrics']['rmse_phase_rad_fixed']:.3f}"
    )


if __name__ == "__main__":
    main()
