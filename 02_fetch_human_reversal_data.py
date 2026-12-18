import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DESENDER_OSF_URL = "https://osf.io/download/3t98v/"
DESENDER_GH_URL = "https://raw.githubusercontent.com/kdesende/2020_Cognition_Desender/main/rawData.txt"
TJUXC_API_URL = "https://api.osf.io/v2/nodes/tjuxc/files/osfstorage/66cef4813db1f4a81c89bd2f/"

DATA_DIR = Path("data/v4_datasets")
DESENDER_RAW = DATA_DIR / "desender_2021_raw.csv"
DESENDER_PARQUET = DATA_DIR / "desender_2021_noise.parquet"
TJUXC_DIR = DATA_DIR / "tjuxc_raw"
TJUXC_PARQUET = DATA_DIR / "tjuxc_reversal.parquet"
LOG_PATH = Path("outputs/v4_screening_log.json")


def _make_session():
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=0.6,
        status_forcelist=(429, 500, 502, 503, 504),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=8)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def fetch_desender_2021(session):
    if not DESENDER_RAW.exists():
        text = None
        source_used = None
        for url in (DESENDER_OSF_URL, DESENDER_GH_URL):
            try:
                resp = session.get(url, timeout=30, allow_redirects=True)
                resp.raise_for_status()
                text = resp.text
                source_used = url
                break
            except requests.RequestException:
                continue
        if text is None:
            raise RuntimeError("Failed to download Desender_2021_Cognit from OSF and GitHub")
        DESENDER_RAW.write_text(text)
    else:
        source_used = "cached_local"

    df = pd.read_csv(DESENDER_RAW)
    if df.shape[1] <= 1:
        df = pd.read_csv(DESENDER_RAW, sep=None, engine="python")

    cols = list(df.columns)
    lower_map = {c.lower(): c for c in cols}

    subj_col = next((lower_map[k] for k in ("subj_idx", "subject", "participant", "sub", "id") if k in lower_map), None)
    coh_col = next((lower_map[k] for k in ("coherence", "coh", "stimulus_strength", "difficulty") if k in lower_map), None)
    vol_col = next((lower_map[k] for k in ("volatility", "vol", "noise", "manipulation") if k in lower_map), None)
    cond_col = next((lower_map[k] for k in ("condition", "cond", "response_mode") if k in lower_map), None)
    stim_col = next((lower_map[k] for k in ("stimulus", "stim", "direction", "dot_direction") if k in lower_map), None)
    resp_col = next((lower_map[k] for k in ("response", "resp", "choice") if k in lower_map), None)
    acc_col = next((lower_map[k] for k in ("accuracy", "correct", "acc", "cor") if k in lower_map), None)
    rt_col = next((lower_map[k] for k in ("rt_dec", "rt", "rt_decconf", "reaction_time", "resptime") if k in lower_map), None)
    train_col = next((lower_map[k] for k in ("training", "practice", "is_practice") if k in lower_map), None)

    rt_dec = pd.to_numeric(df[rt_col], errors="coerce") if rt_col else pd.Series(np.nan, index=df.index)
    rt_decconf = pd.to_numeric(df["RT_decConf"], errors="coerce") if "RT_decConf" in df.columns else pd.Series(np.nan, index=df.index)
    rt_coalesced = rt_dec.fillna(rt_decconf)

    stim_s = pd.to_numeric(df[stim_col], errors="coerce") if stim_col else pd.Series(np.nan, index=df.index)
    resp_s = pd.to_numeric(df[resp_col], errors="coerce") if resp_col else pd.Series(np.nan, index=df.index)
    if acc_col:
        corr_s = pd.to_numeric(df[acc_col], errors="coerce")
    else:
        valid_sr = stim_s.isin([0, 1]) & resp_s.isin([0, 1])
        corr_s = pd.Series(np.where(valid_sr, (stim_s == resp_s).astype(float), np.nan), index=df.index)

    out = pd.DataFrame(
        {
            "participant_id": df[subj_col].astype(str) if subj_col else "unknown",
            "coherence": pd.to_numeric(df[coh_col], errors="coerce") if coh_col else np.nan,
            "volatility": pd.to_numeric(df[vol_col], errors="coerce") if vol_col else np.nan,
            "condition": pd.to_numeric(df[cond_col], errors="coerce") if cond_col else np.nan,
            "stimulus": stim_s,
            "response": resp_s,
            "correct": corr_s,
            "rt": rt_coalesced,
        }
    )
    if train_col:
        out["training"] = pd.to_numeric(df[train_col], errors="coerce")
    for extra in ("Confidence", "RT_conf", "RT_decConf", "RT_dec", "Trial", "Block"):
        if extra in df.columns:
            out[extra] = pd.to_numeric(df[extra], errors="coerce")

    out.to_parquet(DESENDER_PARQUET, index=False)

    summary = {
        "name": "Desender_2021_Cognit",
        "source": source_used,
        "status": "PASSED",
        "columns_raw": cols,
        "detected_cols": {
            "subj": subj_col,
            "coherence": coh_col,
            "volatility": vol_col,
            "condition": cond_col,
            "stimulus": stim_col,
            "response": resp_col,
            "accuracy": acc_col,
            "rt": rt_col,
            "training": train_col,
        },
        "n_rows": int(len(out)),
        "n_subjects": int(out["participant_id"].nunique()),
        "unique_coherence": sorted(float(x) for x in out["coherence"].dropna().unique()),
        "unique_volatility": sorted(float(x) for x in out["volatility"].dropna().unique()),
        "unique_condition": sorted(float(x) for x in out["condition"].dropna().unique()),
        "unique_stimulus": sorted(float(x) for x in out["stimulus"].dropna().unique()),
        "unique_response": sorted(float(x) for x in out["response"].dropna().unique()),
        "unique_correct": sorted(float(x) for x in out["correct"].dropna().unique()),
        "rt_quantiles": [float(x) for x in out["rt"].quantile([0.0, 0.05, 0.5, 0.95, 1.0]).tolist()],
    }
    print(
        f"Desender_2021: N={summary['n_subjects']}, rows={summary['n_rows']}, "
        f"coherence={summary['unique_coherence']}, volatility={summary['unique_volatility']}, "
        f"rt_med={summary['rt_quantiles'][2]:.3f}s"
    )
    return summary


def fetch_tjuxc(session):
    TJUXC_DIR.mkdir(parents=True, exist_ok=True)
    cached_files = sorted(TJUXC_DIR.glob("task_*.csv"))

    listing = None
    if not cached_files:
        items = []
        next_url = TJUXC_API_URL
        while next_url:
            resp = session.get(next_url, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            items.extend(payload.get("data", []))
            next_url = payload.get("links", {}).get("next")

        task_items = [
            it for it in items
            if it["attributes"]["name"].startswith("task_") and it["attributes"]["name"].endswith(".csv")
        ]
        listing = [it["attributes"]["name"] for it in task_items]

        for it in task_items:
            fname = it["attributes"]["name"]
            dl_url = it["links"]["download"]
            r_file = session.get(dl_url, timeout=60, allow_redirects=True)
            r_file.raise_for_status()
            (TJUXC_DIR / fname).write_bytes(r_file.content)
        cached_files = sorted(TJUXC_DIR.glob("task_*.csv"))

    frames = []
    file_stats = []
    for fpath in cached_files:
        df_part = pd.read_csv(fpath, low_memory=False)
        df_part["source_file"] = fpath.name
        frames.append(df_part)
        file_stats.append({"file": fpath.name, "rows": int(len(df_part)), "cols": list(df_part.columns)})

    raw = pd.concat(frames, ignore_index=True)
    tr = raw[(raw["display"] == "trial") & (raw["Zone Type"] == "response_keyboard")].copy()
    tr["chosen_color"] = np.where(
        tr["Response"].astype(str).str.lower() == "left",
        tr["left_color"].astype(str).str.lower(),
        np.where(
            tr["Response"].astype(str).str.lower() == "right",
            tr["right_color"].astype(str).str.lower(),
            "missing",
        ),
    )
    tr["choice_blue"] = np.where(
        tr["chosen_color"] == "blue", 1.0, np.where(tr["chosen_color"] == "orange", -1.0, np.nan)
    )
    tr["blue_feedback"] = pd.to_numeric(tr["blue_feedback"], errors="coerce")
    tr["orange_feedback"] = pd.to_numeric(tr["orange_feedback"], errors="coerce")
    tr["reward_chosen"] = np.where(
        tr["chosen_color"] == "blue", tr["blue_feedback"], tr["orange_feedback"]
    )
    tr["u_blue"] = np.where(tr["blue_feedback"] == 1.0, 1.0, -1.0)
    tr["true_blue_state"] = np.where(
        tr["correct_color"].astype(str).str.lower() == "blue", 1.0, -1.0
    )
    tr["rt"] = pd.to_numeric(tr["Reaction Time"], errors="coerce") / 1000.0
    tr["block_nr"] = pd.to_numeric(tr["block_nr"], errors="coerce").astype(int)
    tr["trial_nr"] = pd.to_numeric(tr["trial_nr"], errors="coerce").astype(int)
    tr["miniblock_nr"] = pd.to_numeric(tr["miniblock_nr"], errors="coerce").astype(int)
    tr["Trial Number"] = pd.to_numeric(tr["Trial Number"], errors="coerce").astype(int)
    tr["participant_id"] = tr["Participant Private ID"].astype(str)
    tr["volatility_cond"] = np.where(
        tr["block_cond"].astype(str).str.startswith("highvol"), "HV", "LV"
    )
    tr["noise_cond"] = np.where(
        tr["block_cond"].astype(str).str.endswith("highnoise"), "HN", "LN"
    )

    keep_cols = [
        "participant_id",
        "source_file",
        "block_nr",
        "Trial Number",
        "trial_nr",
        "block_cond",
        "volatility_cond",
        "noise_cond",
        "miniblock_nr",
        "choice_blue",
        "reward_chosen",
        "blue_feedback",
        "orange_feedback",
        "u_blue",
        "true_blue_state",
        "rt",
    ]
    norm = tr[keep_cols].sort_values(["participant_id", "block_nr", "trial_nr"]).reset_index(drop=True)
    norm.to_parquet(TJUXC_PARQUET, index=False)

    p_blue_given_state = (
        norm.groupby(["noise_cond", "true_blue_state"])["blue_feedback"]
        .mean()
        .unstack()
        .to_dict()
    )
    mb_lens = (
        norm.groupby(["participant_id", "block_cond", "miniblock_nr"])
        .size()
        .groupby("block_cond")
        .agg(["min", "median", "max"])
        .to_dict()
    )

    summary = {
        "name": "OSF_tjuxc_VolatileNoise_Reversal",
        "url": "https://osf.io/tjuxc/",
        "status": "PASSED",
        "files_downloaded": listing if listing else [p.name for p in cached_files],
        "file_stats": file_stats,
        "columns_norm": list(norm.columns),
        "n_rows": int(len(norm)),
        "n_subjects": int(norm["participant_id"].nunique()),
        "block_cond_counts": norm["block_cond"].value_counts().to_dict(),
        "miniblock_lengths": mb_lens,
        "p_blue_reward_given_true_state": {str(k): {str(kk): float(vv) for kk, vv in v.items()} for k, v in p_blue_given_state.items()},
    }
    print(
        f"OSF_tjuxc: files={len(cached_files)}, rows={summary['n_rows']}, "
        f"subjects={summary['n_subjects']}, block_conds={summary['block_cond_counts']}"
    )
    return summary


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    session = _make_session()

    desender_info = fetch_desender_2021(session)
    tjuxc_info = fetch_tjuxc(session)

    track1_exclusions = [
        {"name": "Desender_2018_Exp2", "url": "https://osf.io/sh3wy/", "reason": "Only 2 mean color levels (high vs low); fails >=4 stimulus levels."},
        {"name": "Rahnev_2021", "url": "https://osf.io/nhf95/", "reason": "Signal mean scales 3x (+/-2.4 to +/-7.2 deg) jointly with variance across conditions."},
        {"name": "VanBoxtel_2019_Expt1", "url": "https://osf.io/tkydc/", "reason": "Single target angle (+/-22 deg) crossed with 8 noise SDs rather than >=4 signal levels x binary noise."},
        {"name": "Yeon_unpub_Exp2", "url": "https://osf.io/7ryn8/", "reason": "Motion coherence staircased continuously rather than >=4 fixed discrete levels."},
        {"name": "Rausch_2018_Expt2", "url": "https://osf.io/mqyba/", "reason": "Single grating contrast with 5 backward-masking SOAs rather than >=4 signal levels."},
        {"name": "Samaha_2017_exp1", "url": "https://osf.io/rmxvz/", "reason": "Continuous 1-180 deg orientation reproduction rather than 2AFC with >=4 signal strengths."},
        {"name": "Zylberberg_2016_Exp3", "url": "https://elifesciences.org/articles/17688", "reason": "N=3 subjects; fails N>=20 criterion."},
    ]
    track2_exclusions = [
        {"name": "Gagne_etal_2020_Exp1", "url": "https://osf.io/8mzuj/", "reason": "Not needed after osf.io/tjuxc provided N>=80 orthogonal 2x2 volatility x noise trial data."},
        {"name": "Zika_etal_2023", "url": "https://github.com/ozika/trait-anxiety-and-state-inference-rawdata-zika2023", "reason": "Explicit subjective probability rating updates rather than 2-armed reversal choices."},
    ]

    log = {
        "selected": [desender_info, tjuxc_info],
        "track1_exclusions": track1_exclusions,
        "track2_exclusions": track2_exclusions,
    }
    LOG_PATH.write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
