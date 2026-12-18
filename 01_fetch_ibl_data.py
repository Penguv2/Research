from pathlib import Path
import pandas as pd
from one.api import ONE

BASE_URL = "https://openalyx.internationalbrainlab.org"
REQUIRED_COLS = [
    "contrastLeft",
    "contrastRight",
    "probabilityLeft",
    "choice",
    "feedbackType",
    "stimOn_times",
    "response_times",
]
OPTIONAL_COLS = ["firstMovement_times"]


def _normalize_search_info(eids, info):
    records = []
    if isinstance(info, pd.DataFrame):
        for eid, row in zip(eids, info.to_dict("records")):
            records.append(
                {
                    "eid": str(eid),
                    "subject": str(row.get("subject", "")),
                    "lab": str(row.get("lab", "")),
                    "task_protocol": str(row.get("task_protocol", "")),
                }
            )
        return records

    for eid, meta in zip(eids, info):
        if isinstance(meta, dict):
            records.append(
                {
                    "eid": str(eid),
                    "subject": str(meta.get("subject", "")),
                    "lab": str(meta.get("lab", "")),
                    "task_protocol": str(meta.get("task_protocol", "")),
                }
            )
    return records


def _is_biased_protocol(protocol):
    p = str(protocol).lower()
    return ("biasedchoiceworld" in p) or ("ephyschoiceworld" in p)


def collect_session_catalog(one, max_subjects=50, max_sessions_per_subject=5):
    eids, info = one.search(
        project="brainwide",
        datasets="_ibl_trials.table.pqt",
        details=True,
        query_type="local",
    )
    records = [r for r in _normalize_search_info(eids, info) if _is_biased_protocol(r["task_protocol"])]
    seen_eids = {r["eid"] for r in records}
    unique_subjects = {r["subject"] for r in records if r["subject"]}

    if len(unique_subjects) < 40:
        for proto in ("biasedChoiceWorld", "ephysChoiceWorld"):
            extra_eids, extra_info = one.search(
                datasets="_ibl_trials.table.pqt",
                task_protocol=proto,
                details=True,
                query_type="local",
            )
            for rec in _normalize_search_info(extra_eids, extra_info):
                if rec["eid"] not in seen_eids and _is_biased_protocol(rec["task_protocol"]):
                    seen_eids.add(rec["eid"])
                    records.append(rec)

    catalog = pd.DataFrame(records)
    if catalog.empty:
        return catalog

    catalog = catalog[catalog["subject"].astype(bool)].drop_duplicates(subset=["eid"])
    subject_counts = catalog.groupby("subject")["eid"].count().sort_values(ascending=False)
    selected_subjects = subject_counts.head(max_subjects).index.tolist()
    catalog = catalog[catalog["subject"].isin(selected_subjects)]
    catalog = catalog.groupby("subject", group_keys=False).head(max_sessions_per_subject)
    return catalog.reset_index(drop=True)


def main():
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    cache_dir = data_dir / "ibl_cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ONE.setup(
        client=BASE_URL,
        cache_dir=str(cache_dir),
        username="intbrainlab",
        silent=True,
    )
    one = ONE(
        base_url=BASE_URL,
        cache_dir=str(cache_dir),
        username="intbrainlab",
        password="international",
        mode="remote",
    )
    one.load_cache()

    catalog = collect_session_catalog(one)
    if catalog.empty:
        raise RuntimeError("No matching IBL sessions found.")

    print(
        f"catalog_sessions={len(catalog)} catalog_subjects={catalog['subject'].nunique()}"
    )

    frames = []
    skipped = 0
    first_inspected = False

    for row in catalog.itertuples(index=False):
        try:
            df = one.load_dataset(row.eid, "_ibl_trials.table.pqt", query_type="local")
        except Exception:
            skipped += 1
            continue

        if not isinstance(df, pd.DataFrame) or df.empty:
            skipped += 1
            continue

        if not first_inspected:
            print(f"sample_columns={list(df.columns)}")
            first_inspected = True

        if any(col not in df.columns for col in REQUIRED_COLS):
            skipped += 1
            continue

        keep_cols = REQUIRED_COLS + [c for c in OPTIONAL_COLS if c in df.columns]
        sub = df[keep_cols].copy()
        sub["eid"] = row.eid
        sub["subject"] = row.subject
        sub["lab"] = row.lab
        sub["trial_idx"] = range(len(sub))
        sub["n_session_trials"] = len(sub)
        frames.append(sub)

    if not frames:
        raise RuntimeError("Failed to download any valid trial tables.")

    out_df = pd.concat(frames, ignore_index=True)
    out_path = data_dir / "ibl_trials.parquet"
    out_df.to_parquet(out_path, index=False)

    has_fmt = "firstMovement_times" in out_df.columns
    fmt_frac = float(out_df["firstMovement_times"].notna().mean()) if has_fmt else 0.0
    print(
        f"saved={out_path} subjects={out_df['subject'].nunique()} "
        f"sessions={out_df['eid'].nunique()} trials={len(out_df)} "
        f"skipped={skipped} firstMovement_nonnull={fmt_frac:.4f}"
    )


if __name__ == "__main__":
    main()
