from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import re

import numba
import numpy as np
import pandas as pd
import requests

import importlib.util as _imp_util
_s09 = _imp_util.spec_from_file_location('_foraging_audit_mod', str(Path(__file__).with_name('09_run_halfwave_recovery_and_ppcs.py')))
_m09 = _imp_util.module_from_spec(_s09)
_s09.loader.exec_module(_m09)
DANDI_PATH = _m09.DANDI_PATH
HANHOU_PATH = _m09.HANHOU_PATH
TAU_MAX = _m09.TAU_MAX
TAU_MIN = _m09.TAU_MIN
_fit_1d_grid = _m09._fit_1d_grid
_fit_mouse_foraging_models = _m09._fit_mouse_foraging_models
_logistic_nll = _m09._logistic_nll
_paired_stats = _m09._paired_stats
_summarize_mouse_cohort = _m09._summarize_mouse_cohort

SESSIONS_URL = "https://aind-behavior-data.s3.us-west-2.amazonaws.com/foraging_nwb_bonsai_processed/df_sessions.pkl"
BASE_S3_URL = "https://aind-behavior-data.s3.us-west-2.amazonaws.com/foraging_nwb_bonsai_processed"

CACHE_PARQUET = Path("data/bode_paper/aind_baiting_sparsity_trials.parquet")
OUT_FITS_CSV = Path("outputs/baiting_vs_sparsity_fits.csv")
OUT_SUMMARY_JSON = Path("outputs/baiting_vs_sparsity_summary.json")


@numba.njit
def _foraging_2port_noleak(choice_sign, reward, sess_start, tau, q_init):
    n = len(choice_sign)
    y = np.zeros(n, dtype=np.float64)
    alpha = 1.0 / tau
    ql = q_init
    qr = q_init
    for i in range(n):
        if sess_start[i] == 1:
            ql = q_init
            qr = q_init
        y[i] = qr - ql
        c = choice_sign[i]
        r = reward[i]
        if c > 0.0:
            qr = qr + alpha * (r - qr)
        elif c < 0.0:
            ql = ql + alpha * (r - ql)
    return y


def _fit_noleak_baselines(c_sign, rew, sess_start):
    valid = np.isin(c_sign, [-1.0, 1.0])
    c_bin = (c_sign == 1.0).astype(np.float64)
    n_obs = int(valid.sum())
    log_n = float(np.log(n_obs))
    X_one = np.ones((len(c_sign), 1), dtype=np.float64)
    tau_grid = np.geomspace(TAU_MIN, TAU_MAX, 36)

    def _fit_qi(q_init):
        def eval_nl(t):
            y = _foraging_2port_noleak(c_sign, rew, sess_start, float(t), float(q_init))
            return _logistic_nll(np.column_stack([X_one, y]), c_bin, valid)

        tau_nl, nll_nl, beta_nl, _ = _fit_1d_grid(eval_nl, tau_grid)
        return {
            "tau": float(tau_nl),
            "beta0": float(beta_nl[0]),
            "beta_y": float(beta_nl[1]),
            "nll": float(nll_nl),
            "bic": float(2.0 * nll_nl + 3.0 * log_n),
        }

    q05 = _fit_qi(0.5)
    q00 = _fit_qi(0.0)
    return {
        "tau_noleak_q05": q05["tau"],
        "beta_y_noleak_q05": q05["beta_y"],
        "nll_noleak_q05": q05["nll"],
        "bic_noleak_q05": q05["bic"],
        "tau_noleak_q00": q00["tau"],
        "beta_y_noleak_q00": q00["beta_y"],
        "nll_noleak_q00": q00["nll"],
        "bic_noleak_q00": q00["bic"],
    }


def _select_cohort_sessions(meta, mask, max_mice, max_sess_per_mouse=6, min_sess=3):
    sub = meta[mask].copy()
    counts = sub.groupby("subject_id").size().sort_values(ascending=False)
    eligible = counts[counts >= min_sess].head(max_mice).index.tolist()
    sub = sub[sub["subject_id"].isin(eligible)].sort_values(["subject_id", "session_date", "nwb_suffix"])
    return sub.groupby("subject_id", sort=False).head(max_sess_per_mouse).reset_index(drop=True)


def _fetch_one_session(row):
    sid = row["subject_id"]
    sdate = row["session_date"]
    nsuf = row["nwb_suffix"]
    cohort = row["cohort"]

    cands = [f"{sid}_{sdate}"] if nsuf == "0" else [f"{sid}_{sdate}_{nsuf}", f"{sid}_{sdate}_{nsuf.zfill(6)}"]
    dft = None
    used_key = None
    for key in cands:
        url = f"{BASE_S3_URL}/{key}/{key}_df_trial.pkl"
        try:
            resp = requests.get(url, timeout=20)
            if resp.status_code == 200:
                dft = pd.read_pickle(io.BytesIO(resp.content))
                used_key = key
                break
        except Exception:
            continue

    if dft is None or len(dft) == 0:
        return None

    ar = pd.to_numeric(dft["animal_response"], errors="coerce")
    valid = ar.isin([0, 1])
    if "auto_waterL" in dft.columns:
        valid &= ~dft["auto_waterL"].fillna(False).astype(bool)
    if "auto_waterR" in dft.columns:
        valid &= ~dft["auto_waterR"].fillna(False).astype(bool)
    if "laser_on_trial" in dft.columns:
        valid &= ~dft["laser_on_trial"].fillna(False).astype(bool)

    dft = dft.loc[valid].copy()
    if len(dft) < 150:
        return None

    choice = np.where(dft["animal_response"].to_numpy(dtype=int) == 1, 1.0, -1.0)
    rew_l = dft["rewarded_historyL"].fillna(False).to_numpy(dtype=bool)
    rew_r = dft["rewarded_historyR"].fillna(False).to_numpy(dtype=bool)
    reward = np.where(choice > 0.0, rew_r.astype(np.float64), rew_l.astype(np.float64))

    pl = pd.to_numeric(dft["reward_probabilityL"], errors="coerce").to_numpy(dtype=np.float64)
    pr = pd.to_numeric(dft["reward_probabilityR"], errors="coerce").to_numpy(dtype=np.float64)
    ok_prob = np.isfinite(pl) & np.isfinite(pr)
    if ok_prob.sum() < 150:
        return None

    return pd.DataFrame({
        "cohort": cohort,
        "mouse_id": sid,
        "session_id": used_key,
        "trial_idx": np.arange(int(ok_prob.sum()), dtype=np.int64),
        "choice": choice[ok_prob],
        "reward": reward[ok_prob],
        "p_left": pl[ok_prob],
        "p_right": pr[ok_prob],
    })


def load_or_fetch_aind_cohorts():
    if CACHE_PARQUET.exists() and CACHE_PARQUET.stat().st_size > 0:
        return pd.read_parquet(CACHE_PARQUET)

    CACHE_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    raw = requests.get(SESSIONS_URL, timeout=45).content
    df = pd.read_pickle(io.BytesIO(raw)).reset_index()

    meta = pd.DataFrame({
        "subject_id": df["subject_id"].astype(str),
        "session_date": df["session_date"].astype(str).str[:10],
        "nwb_suffix": df["nwb_suffix"].astype(str),
        "task": df[("metadata", "task")].astype(str),
        "psum": pd.to_numeric(df[("metadata", "p_reward_sum_median")], errors="coerce").round(2),
        "blk_med": pd.to_numeric(df[("metadata", "effective_block_length_median")], errors="coerce"),
        "tot": pd.to_numeric(df[("session_stats", "total_trials")], errors="coerce"),
        "tot_aw": pd.to_numeric(df[("session_stats", "total_trials_with_autowater")], errors="coerce"),
        "fin": pd.to_numeric(df[("session_stats", "finished_trials")], errors="coerce"),
        "eff": pd.to_numeric(df[("session_stats", "foraging_eff")], errors="coerce"),
        "l1": df[("metadata", "laser_1_calibration_power")],
        "l2": df[("metadata", "laser_2_calibration_power")],
    })
    meta["n_aw"] = meta["tot_aw"] - meta["tot"]

    real_id = meta["subject_id"].str.match(r"^[678]\d{5}$")
    base = (
        real_id
        & (meta["fin"] >= 300)
        & (meta["eff"] >= 0.60)
        & (meta["n_aw"] == 0)
        & meta["l1"].isna()
        & meta["l2"].isna()
        & (meta["blk_med"] >= 15)
    )

    dense_baited = _select_cohort_sessions(
        meta,
        base & (meta["task"] == "Uncoupled Baiting") & (meta["psum"] >= 0.75) & (meta["psum"] <= 0.85),
        max_mice=25,
        max_sess_per_mouse=6,
        min_sess=3,
    )
    dense_baited["cohort"] = "AIND_Dense_Baited"

    dense_unbaited = _select_cohort_sessions(
        meta,
        base & (meta["task"] == "Uncoupled Without Baiting") & (meta["psum"] >= 0.75) & (meta["psum"] <= 1.05),
        max_mice=25,
        max_sess_per_mouse=6,
        min_sess=3,
    )
    dense_unbaited["cohort"] = "AIND_Dense_Unbaited"

    sparse_baited = _select_cohort_sessions(
        meta,
        base & (meta["task"] == "Coupled Baiting") & (meta["psum"] >= 0.40) & (meta["psum"] <= 0.50),
        max_mice=15,
        max_sess_per_mouse=6,
        min_sess=3,
    )
    sparse_baited["cohort"] = "AIND_Sparse_Baited"

    manifest = pd.concat([dense_baited, dense_unbaited, sparse_baited], ignore_index=True)
    rows = manifest.to_dict("records")

    dfs = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_fetch_one_session, rows):
            if res is not None:
                dfs.append(res)

    combined = pd.concat(dfs, ignore_index=True)
    combined = combined.sort_values(["cohort", "mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    combined.to_parquet(CACHE_PARQUET, index=False)
    return combined


def _check_cohort_dynamics(df):
    df = df.sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    gaps = np.zeros(len(df), dtype=int)
    last_sess = None
    last_pos = {-1.0: -1, 1.0: -1}
    for i, (sid, ch) in enumerate(zip(df["session_id"], df["choice"])):
        if sid != last_sess:
            last_sess = sid
            last_pos = {-1.0: i - 1, 1.0: i - 1}
        gaps[i] = i - last_pos[ch]
        last_pos[ch] = i
    df["gap"] = np.clip(gaps, 1, 4)
    df["p_chosen"] = np.where(df["choice"] < 0.0, df["p_left"], df["p_right"])
    df["rew_bin"] = (df["reward"] > 0.0).astype(float)

    sub = df[(df["p_chosen"] > 0.15) & (df["p_chosen"] < 0.45)]
    gap_tbl = sub.groupby("gap").agg(
        count=("rew_bin", "size"),
        mean_rew=("rew_bin", "mean"),
        mean_p_chosen=("p_chosen", "mean"),
    )
    p_sum = df["p_left"] + df["p_right"]
    return {
        "n_mice": int(df["mouse_id"].nunique()),
        "n_sessions": int(df["session_id"].nunique()),
        "n_trials": int(len(df)),
        "p_sum_mean": float(p_sum.mean()),
        "p_sum_median": float(p_sum.median()),
        "empirical_reward_rate": float(df["rew_bin"].mean()),
        "baiting_gap_check_0p15_to_0p45": {
            str(int(k)): {
                "count": int(r["count"]),
                "mean_rew": float(r["mean_rew"]),
                "mean_p_chosen": float(r["mean_p_chosen"]),
            }
            for k, r in gap_tbl.iterrows()
        },
    }


def _fit_cohort_all(df, cohort_name):
    rows = []
    df = df.sort_values(["mouse_id", "session_id", "trial_idx"]).reset_index(drop=True)
    for mid, sub in df.groupby("mouse_id"):
        sub = sub.sort_values(["session_id", "trial_idx"])
        c_sign = np.ascontiguousarray(sub["choice"].to_numpy(dtype=np.float64))
        rew = np.ascontiguousarray(sub["reward"].to_numpy(dtype=np.float64))
        sids = sub["session_id"].to_numpy()
        sess_start = np.ones(len(sub), dtype=np.int64)
        sess_start[1:] = (sids[1:] != sids[:-1]).astype(np.int64)

        res = _fit_mouse_foraging_models(c_sign, rew, sess_start)
        assert res["nll_freeLeak"] <= res["nll_linear"] + 1e-3, f"Nesting fail on {cohort_name} {mid}"
        nl = _fit_noleak_baselines(c_sign, rew, sess_start)
        res.update(nl)
        res["delta_nll_leak_vs_q05"] = float(nl["nll_noleak_q05"] - res["nll_linear"])
        res["delta_nll_leak_vs_q00"] = float(nl["nll_noleak_q00"] - res["nll_linear"])
        res["dataset"] = cohort_name
        res["mouse_id"] = str(mid)
        rows.append(res)
    return pd.DataFrame(rows)


def _summarize_with_leak(df_fits, dyn_info=None):
    out = _summarize_mouse_cohort(df_fits)
    out["passive_leak_rescue"] = {
        "n_slope_inv_q05": int((df_fits["beta_y_noleak_q05"] < 0).sum()),
        "n_slope_inv_q00": int((df_fits["beta_y_noleak_q00"] < 0).sum()),
        "n_slope_inv_linear_leak": int((df_fits["beta_y_linear"] < 0).sum()),
        "delta_nll_leak_vs_q05": _paired_stats(df_fits["delta_nll_leak_vs_q05"]),
        "delta_nll_leak_vs_q00": _paired_stats(df_fits["delta_nll_leak_vs_q00"]),
        "delta_nll_range_q05": [float(df_fits["delta_nll_leak_vs_q05"].min()), float(df_fits["delta_nll_leak_vs_q05"].max())],
        "delta_nll_range_q00": [float(df_fits["delta_nll_leak_vs_q00"].min()), float(df_fits["delta_nll_leak_vs_q00"].max())],
    }
    if dyn_info is not None:
        out["data_checks"] = dyn_info
    return out


def _determine_verdict(aind_summaries):
    db = aind_summaries["AIND_Dense_Baited"]
    du = aind_summaries["AIND_Dense_Unbaited"]
    sb = aind_summaries["AIND_Sparse_Baited"]

    db_diff = db["delta_bic_linear_minus_halfwave"]
    du_diff = du["delta_bic_linear_minus_halfwave"]
    sb_diff = sb["delta_bic_linear_minus_halfwave"]

    db_favors_lin = db_diff["mean"] < 0 and db["bic_win_counts_3m"]["linear"] > db["bic_win_counts_3m"]["halfwave"]
    db_favors_hw = db_diff["mean"] > 0 and db["bic_win_counts_3m"]["halfwave"] > db["bic_win_counts_3m"]["linear"]
    sb_favors_hw = sb_diff["mean"] > 0 and sb["bic_win_counts_3m"]["halfwave"] >= sb["bic_win_counts_3m"]["linear"]

    if db_favors_lin and sb_favors_hw:
        code = "SPARSITY_DRIVES_RECTIFICATION"
        interpretation = (
            "Same-rig Dense+Baited mice (Uncoupled Baiting, p1+p2=0.80) favor linear/symmetric RC over half-wave "
            "rectification, whereas Sparse+Baited mice (Coupled Baiting, p1+p2=0.45) favor RC_halfwave, showing "
            "reward sparsity (not baiting alone) triggers half-wave rectification."
        )
    elif db_favors_hw and du_diff["mean"] < 0:
        code = "BAITING_DRIVES_RECTIFICATION"
        interpretation = (
            "Same-rig Dense+Baited mice favor RC_halfwave while Dense+Unbaited mice favor RC_linear, showing baiting "
            "mechanics drive half-wave rectification even at p1+p2=0.80."
        )
    else:
        code = "MIXED_OR_INTERMEDIATE"
        interpretation = (
            "Dense+Baited mice exhibit mixed or intermediate asymmetry relative to Dense+Unbaited and Sparse+Baited "
            "controls; scope the rectification claim to sparse baited foraging."
        )
    return {"code": code, "interpretation": interpretation}


def main():
    aind_df = load_or_fetch_aind_cohorts()
    all_fit_dfs = []
    aind_summaries = {}

    for cohort_name in ["AIND_Dense_Baited", "AIND_Dense_Unbaited", "AIND_Sparse_Baited"]:
        sub = aind_df[aind_df["cohort"] == cohort_name]
        assert sub["mouse_id"].nunique() >= 10, f"Too few mice in {cohort_name}"
        dyn = _check_cohort_dynamics(sub)
        fdf = _fit_cohort_all(sub, cohort_name)
        all_fit_dfs.append(fdf)
        aind_summaries[cohort_name] = _summarize_with_leak(fdf, dyn)

    existing_summaries = {}
    for ds_name, path in [("HanHou_Janelia", HANHOU_PATH), ("DANDI_001767", DANDI_PATH)]:
        df_ex = pd.read_parquet(path)
        dyn = _check_cohort_dynamics(df_ex)
        fdf = _fit_cohort_all(df_ex, ds_name)
        all_fit_dfs.append(fdf)
        existing_summaries[ds_name] = _summarize_with_leak(fdf, dyn)

    combined_fits = pd.concat(all_fit_dfs, ignore_index=True)
    assert combined_fits.isna().sum().sum() == 0, "NaNs detected in baiting_vs_sparsity_fits"
    combined_fits.to_csv(OUT_FITS_CSV, index=False)

    verdict = _determine_verdict(aind_summaries)
    summary = {
        "verdict": verdict,
        "aind_cohorts": aind_summaries,
        "existing_cohorts": existing_summaries,
    }
    OUT_SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    print(
        f"Lead 2 complete | Verdict={verdict['code']} | "
        f"DB={aind_summaries['AIND_Dense_Baited']['bic_win_counts_3m']} | "
        f"DU={aind_summaries['AIND_Dense_Unbaited']['bic_win_counts_3m']} | "
        f"SB={aind_summaries['AIND_Sparse_Baited']['bic_win_counts_3m']}"
    )


if __name__ == "__main__":
    main()
