# pipeline.py
import os
import re
import io
import json
import time
import zipfile
import tarfile
import traceback
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd


# ============
# Utilities
# ============

LOG_FILE = "/job/logs.txt"
JOB_DIR = Path("/job")
DATA_DIR = JOB_DIR / "data"
REPORT_PATH = JOB_DIR / "report.json"
SUBMISSION_PATH = JOB_DIR / "submission.csv"


def log(msg: str):
    print(msg, flush=True)
    try:
        with open(LOG_FILE, "a") as f:
            f.write(msg + "\n")
    except Exception:
        pass


def parse_competition_slug(url: str) -> str:
    # handles https://www.kaggle.com/competitions/<slug>/...
    m = re.search(r"kaggle\.com/competitions/([a-zA-Z0-9\-\_]+)", url)
    if not m:
        raise ValueError("Unable to parse competition slug from URL")
    return m.group(1)


# ============================
# Download & Recursive Extract
# ============================

def safe_extract_zip(zpath: Path, dest: Path):
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(dest)


def safe_extract_tar(tpath: Path, dest: Path):
    mode = "r:*"  # autodetect gzip/bzip/xz
    with tarfile.open(tpath, mode) as tf:
        tf.extractall(dest)


def recursive_extract_all(dest: Path, max_passes: int = 5):
    """
    Recursively extract all .zip/.tar/.tar.gz/.tgz files until no more archives remain
    or max_passes reached. Avoids needing system 'unzip'.
    """
    for _ in range(max_passes):
        archives = []
        for p in dest.rglob("*"):
            if p.is_file():
                low = p.name.lower()
                if low.endswith(".zip") or low.endswith(".tar") or low.endswith(".tar.gz") or low.endswith(".tgz"):
                    archives.append(p)
        if not archives:
            return
        for a in archives:
            log(f"Extracting: {a}")
            try:
                if a.suffix == ".zip":
                    safe_extract_zip(a, a.parent)
                else:
                    safe_extract_tar(a, a.parent)
            except Exception as e:
                log(f"WARN: failed to extract {a}: {e}")
            # keep original archive (some comps rely on exact filenames), but generally harmless.


def kaggle_download_all(slug: str, dest: Path):
    """
    Use Kaggle API to download competition files into dest, then recursively extract.
    """
    from kaggle import api
    dest.mkdir(parents=True, exist_ok=True)
    log(f"Listing files for competition: {slug}")
    _ = api.competition_list_files(slug)  # validates slug/auth
    log(f"Downloading all files to: {dest}")
    # Downloading as zip per-file is robust; this fetches all files listed by Kaggle
    api.competition_download_files(slug, path=str(dest), quiet=False)
    # The above produces a single <slug>.zip sometimes; extract it first
    for z in dest.glob("*.zip"):
        try:
            log(f"Extracting top-level archive: {z}")
            safe_extract_zip(z, dest)
        except Exception as e:
            log(f"WARN: cannot unzip {z}: {e}")
    # Now recursively extract any nested archives
    recursive_extract_all(dest)


# =======================
# File & Schema Detection
# =======================

TABULAR_EXTS = {".csv", ".parquet", ".json", ".ndjson", ".jsonl"}


def is_tabular_file(path: Path) -> bool:
    ext = path.suffix.lower()
    if ext in TABULAR_EXTS:
        return True
    # handle double extension like .tar.gz already extracted
    if path.name.lower().endswith(".jsonl") or path.name.lower().endswith(".ndjson"):
        return True
    return False


def load_tabular(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    low = path.name.lower()
    if low.endswith(".csv"):
        return pd.read_csv(path, nrows=nrows)
    if low.endswith(".parquet"):
        return pd.read_parquet(path)
    if low.endswith(".jsonl") or low.endswith(".ndjson"):
        return pd.read_json(path, lines=True, nrows=nrows)
    if low.endswith(".json"):
        # Try to load as records
        try:
            return pd.read_json(path, orient="records")
        except ValueError:
            # fallback: normalize nested
            with open(path, "r") as f:
                data = json.load(f)
            return pd.json_normalize(data)
    raise ValueError(f"Unsupported tabular file: {path}")


def list_local_files(root: Path) -> List[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


def detect_primary_modality(files: List[Path]) -> str:
    # crude but effective: if any known image extensions dominate, call it "images"
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
    audio_exts = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
    text_exts = {".txt", ".xml", ".html", ".md"}
    counts = {"tabular": 0, "images": 0, "audio": 0, "text": 0, "others": 0}
    for p in files:
        if is_tabular_file(p):
            counts["tabular"] += 1
        elif p.suffix.lower() in img_exts:
            counts["images"] += 1
        elif p.suffix.lower() in audio_exts:
            counts["audio"] += 1
        elif p.suffix.lower() in text_exts:
            counts["text"] += 1
        else:
            counts["others"] += 1
    # pick the max category
    modality = max(counts, key=counts.get)
    return modality


# ==========================
# Tabular Role Inference
# ==========================

def infer_tabular_roles(data_dir: Path) -> Dict:
    """
    Schema-based inference for train/test/sample across any dataset naming.
    Returns:
      {
        "train": (fname, df),
        "test": (fname, df),
        "sample": Optional[(fname, df)],
        "id_col": str,
        "target_col": Optional[str]
      }
    Raises if cannot infer train/test minimally.
    """
    # Gather tabular files
    file_paths = [p for p in data_dir.rglob("*") if p.is_file() and is_tabular_file(p)]
    if not file_paths:
        raise RuntimeError("No tabular files found after extraction.")

    # Load all into memory (common Kaggle tabular files are small)
    loaded: Dict[str, pd.DataFrame] = {}
    for p in file_paths:
        try:
            df = load_tabular(p)  # full load for robust inference
            if df is not None and df.shape[0] >= 0 and df.shape[1] >= 1:
                loaded[str(p)] = df
        except Exception as e:
            log(f"Skipping unreadable tabular file {p}: {e}")

    if not loaded:
        raise RuntimeError("Tabular files exist but none could be parsed.")

    # Heuristic: detect sample submission candidates first
    sample_candidates = []
    for fname, df in loaded.items():
        name_low = Path(fname).name.lower()
        if any(k in name_low for k in ["sample", "submission", "gender_submission", "format"]):
            if df.shape[1] >= 2:
                sample_candidates.append((fname, df))

    # Fallback: smallest 2+ column file as potential sample
    if not sample_candidates:
        two_plus = [(fname, df) for fname, df in loaded.items() if df.shape[1] >= 2]
        if two_plus:
            sample_candidates = [min(two_plus, key=lambda x: x[1].shape[0])]

    sample: Optional[Tuple[str, pd.DataFrame]] = sample_candidates[0] if sample_candidates else None
    id_col = None
    target_col = None

    # If sample exists, assume first col is ID
    if sample is not None:
        sample_name, sample_df = sample
        id_col = sample_df.columns[0]
        # expected target column(s) are the rest; pick the first for baseline
        if sample_df.shape[1] >= 2:
            target_col = sample_df.columns[1]

    # Try to find train/test by aligning with sample id/target presence
    train = None
    test = None

    if id_col is not None:
        for fname, df in loaded.items():
            if fname == (sample[0] if sample else None):
                continue
            if id_col in df.columns:
                if target_col and target_col in df.columns:
                    train = (fname, df)
                else:
                    # could be test or train without label
                    if test is None:
                        test = (fname, df)

    # If still missing, use larger file as train candidate
    if train is None:
        train = max(loaded.items(), key=lambda x: (x[1].shape[0], x[1].shape[1]))

    # If still missing test: find a df whose columns are subset of train (likely train minus target)
    tr_name, tr_df = train
    # Guess target by columns in train that are not in sample (if sample exists)
    if sample is not None:
        extra_cols = [c for c in tr_df.columns if c not in sample[1].columns]
        if extra_cols:
            target_col = target_col or extra_cols[0]
    # Additional common fallbacks
    if target_col is None:
        for cand in ["target", "Target", "label", "Label", "Survived"]:
            if cand in tr_df.columns:
                target_col = cand
                break

    # Determine id_col if unknown: pick a likely id-like column
    if id_col is None:
        id_like = [c for c in tr_df.columns if re.search(r"(id|Id|ID)$", c)]
        if id_like:
            id_col = id_like[0]
        else:
            # As a last resort, use the first column
            id_col = tr_df.columns[0]

    # Find test by column match (train minus target)
    test_cols_target_removed = None
    if target_col and target_col in tr_df.columns:
        test_cols_target_removed = [c for c in tr_df.columns if c != target_col]

    if test is None and test_cols_target_removed:
        for fname, df in loaded.items():
            if fname == tr_name or (sample and fname == sample[0]):
                continue
            # same set or order-insensitive match
            if set(df.columns) == set(test_cols_target_removed):
                test = (fname, df)
                break

    # If still no test, choose the largest df that lacks target
    if test is None:
        candidates = []
        for fname, df in loaded.items():
            if fname == tr_name or (sample and fname == sample[0]):
                continue
            if (target_col is None) or (target_col not in df.columns):
                candidates.append((fname, df))
        if candidates:
            test = max(candidates, key=lambda x: (x[1].shape[0], x[1].shape[1]))

    if test is None:
        raise RuntimeError("Could not infer a test split.")

    # If sample missing, auto-generate (choice 2B)
    if sample is None:
        test_name, test_df = test
        if id_col in test_df.columns:
            gen_sample = pd.DataFrame({id_col: test_df[id_col]})
        else:
            gen_sample = pd.DataFrame({id_col: np.arange(len(test_df))})
        # Decide a prediction column name
        pred_col = target_col if target_col else "prediction"
        gen_sample[pred_col] = 0
        sample = ("__generated__sample_submission.csv", gen_sample)
        target_col = pred_col

    # Final sanity
    if target_col is None:
        # choose a non-id last column as target if present in train
        for col in reversed(tr_df.columns.tolist()):
            if col != id_col:
                target_col = col
                break

    return {
        "train": train,
        "test": test,
        "sample": sample,
        "id_col": id_col,
        "target_col": target_col,
    }


# ======================
# Modeling (Tabular Only)
# ======================

def basic_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Drop constant columns
    nunique = df.nunique(dropna=False)
    df = df.drop(columns=nunique[nunique <= 1].index.tolist(), errors="ignore")
    return df


def preprocess(train: pd.DataFrame, test: pd.DataFrame, target: str, id_col: Optional[str]):
    y = train[target]
    X = train.drop(columns=[target])
    if id_col and id_col in X.columns:
        X = X.drop(columns=[id_col])
    X_test = test.copy()
    if id_col and id_col in X_test.columns:
        X_test = X_test.drop(columns=[id_col])

    # Identify categorical vs numeric
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OrdinalEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    pre = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, num_cols),
            ("cat", cat_pipeline, cat_cols),
        ],
        remainder="drop",
    )
    return pre, X, y, X_test


def choose_model(task: str):
    try:
        import lightgbm as lgb
        return "lightgbm", (lgb.LGBMClassifier(n_estimators=500) if task == "classification"
                            else lgb.LGBMRegressor(n_estimators=500))
    except Exception:
        try:
            import xgboost as xgb
            return "xgboost", (xgb.XGBClassifier(n_estimators=500, eval_metric="logloss") if task == "classification"
                               else xgb.XGBRegressor(n_estimators=500))
        except Exception:
            from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
            return "rf", (RandomForestClassifier(n_estimators=500) if task == "classification"
                          else RandomForestRegressor(n_estimators=500))


# ============
# Main Runner
# ============

def main():
    JOB_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    report = {"steps": [], "status": "started"}
    t0 = time.time()

    try:
        url = os.environ["KAGGLE_COMP_URL"]
        slug = parse_competition_slug(url)
        report["slug"] = slug

        # Download & extract
        kaggle_download_all(slug, DATA_DIR)

        # Catalog local files
        files = list_local_files(DATA_DIR)
        modality = detect_primary_modality(files)
        report["primary_modality"] = modality
        log(f"Detected primary modality: {modality}")

        if modality != "tabular":
            # With your current deps, we only model tabular. Produce a graceful report.
            report.update({
                "status": "skipped_non_tabular",
                "reason": f"Primary modality '{modality}' not supported for modeling with current dependencies.",
                "note": "All files downloaded and extracted under /job/data.",
                "duration_sec": round(time.time() - t0, 2),
            })
            with open(REPORT_PATH, "w") as f:
                json.dump(report, f, indent=2)
            log("DONE (non-tabular dataset; modeling skipped).")
            return 0

        # Infer roles for tabular
        roles = infer_tabular_roles(DATA_DIR)
        (train_name, train), (test_name, test), (sample_name, sample) = roles["train"], roles["test"], roles["sample"]
        id_col, target = roles["id_col"], roles["target_col"]

        report["files_detected"] = {
            "train": train_name,
            "test": test_name,
            "sample": sample_name,
            "id_col": id_col,
            "target_col": target,
        }

        if target is None or target not in train.columns:
            raise RuntimeError("Could not infer a valid target column in train data.")

        # Basic FE
        train = basic_feature_engineering(train)
        test = basic_feature_engineering(test)

        # Determine task
        if pd.api.types.is_numeric_dtype(train[target]) and train[target].nunique() > 20:
            task = "regression"
        else:
            task = "classification"
        report["task"] = task

        # Build preprocessors
        pre, X, y, X_test = preprocess(train, test, target=target, id_col=id_col if id_col in train.columns else None)

        # Model
        from sklearn.pipeline import Pipeline
        model_name, model = choose_model(task)
        pipe = Pipeline(steps=[("pre", pre), ("model", model)])

        # Simple validation split
        from sklearn.model_selection import train_test_split
        Xtr, Xva, ytr, yva = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y if task == "classification" else None
        )

        log(f"Fitting {model_name} for {task}...")
        pipe.fit(Xtr, ytr)

        # Validation metric
        va_score = None
        try:
            if task == "classification":
                from sklearn.metrics import accuracy_score
                ypred = pipe.predict(Xva)
                va_score = float(accuracy_score(yva, ypred))
            else:
                from sklearn.metrics import r2_score
                ypred = pipe.predict(Xva)
                va_score = float(r2_score(yva, ypred))
        except Exception as e:
            log(f"WARN: validation scoring failed: {e}")

        # Predict on test
        preds = None
        try:
            # If sample expects probabilities for binary, you'd need predict_proba.
            # We'll default to labels unless sample has a single target column that looks continuous.
            preds = pipe.predict(X_test)
        except Exception as e:
            log(f"WARN: prediction failed with predict(); trying predict_proba if available: {e}")
            if hasattr(pipe, "predict_proba"):
                proba = pipe.predict_proba(X_test)
                if proba.ndim == 2 and proba.shape[1] >= 2:
                    preds = proba[:, 1]
                else:
                    preds = proba
            else:
                raise

        # Build submission from sample
        submission = sample.copy()
        # If sample has 2+ columns, fill all non-id with preds; else create a new target column
        if submission.shape[1] >= 2:
            if submission.shape[0] != len(preds):
                # align by id if possible
                if id_col in submission.columns and id_col in test.columns:
                    # Build a map id -> pred by test order
                    sub_ids = submission[id_col].values
                    if id_col in X_test.columns:
                        # Not expected; we dropped id earlier. Use original test df.
                        test_ids = test[id_col].values
                    else:
                        test_ids = test[id_col].values
                    if len(test_ids) == len(preds):
                        pred_by_id = dict(zip(test_ids, preds))
                        fill = np.array([pred_by_id.get(i, preds[0]) for i in sub_ids])
                        for c in submission.columns[1:]:
                            submission[c] = fill
                    else:
                        # fallback: broadcast first n
                        for c in submission.columns[1:]:
                            submission[c] = preds[: len(submission)]
                else:
                    # fallback naive
                    for c in submission.columns[1:]:
                        submission[c] = preds[: len(submission)]
            else:
                for c in submission.columns[1:]:
                    submission[c] = preds
        else:
            # sample had only id; add a target col
            pred_name = target if target else "prediction"
            submission[pred_name] = preds

        submission.to_csv(SUBMISSION_PATH, index=False)

        report.update({
            "status": "done",
            "model": model_name,
            "target": target,
            "val_score": va_score,
            "duration_sec": round(time.time() - t0, 2),
            "submission_path": str(SUBMISSION_PATH),
        })
        with open(REPORT_PATH, "w") as f:
            json.dump(report, f, indent=2)

        log("DONE")
        return 0

    except Exception as e:
        log("ERROR: " + str(e))
        log(traceback.format_exc())
        try:
            with open(REPORT_PATH, "w") as f:
                json.dump({"status": "failed", "error": str(e)}, f)
        except Exception:
            pass
        return 1


if __name__ == "__main__":
    code = main()
    import sys
    sys.exit(code)
