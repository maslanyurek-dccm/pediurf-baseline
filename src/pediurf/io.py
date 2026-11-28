"""Data reading, folder-ID parsing and age encoding.

Only `read_train()` is for general use. `_read_test_raw()` is private: by project rule the test file
may be read only by `pediurf.evaluate` (model evaluation) and `pediurf.audit` (descriptive
audit; no modelling). `tests/test_isolation.py` enforces this statically.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
COLS = ["Category", "Separate folders labeled", "Gender", "Age"]
CLASS_MAP = {
    "Distal ulna and radius fractures": 0,
    "Midshaft ulna and radius fractures": 1,
    "Proximal ulna and radius fractures": 2,
}
CLASSES = ["Distal", "Midshaft", "Proximal"]
DATE_RE = re.compile(r"20[12]\d[01]\d[0-3]\d")


def load_config() -> dict:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _read_csv(path: Path) -> tuple[pd.DataFrame, list[str]]:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    original_header = list(df.columns)
    df.columns = COLS  # column names are assigned from the training-file schema
    return df, original_header


def read_train() -> pd.DataFrame:
    cfg = load_config()
    df, _ = _read_csv(ROOT / cfg["paths"]["train"])
    return prepare(df, "train")


def _read_test_raw() -> tuple[pd.DataFrame, list[str]]:
    cfg = load_config()
    return _read_csv(ROOT / cfg["paths"]["test"])


# ----------------------------------------------------------------------------------------------
def parse_folder_id(fid: str) -> dict:
    """Parse a PediURF folder identifier.

    Canonical form (18 digits): PPPPPP YYYYMMDD SSSS = 6-digit record number, 8-digit field
    interpretable as an examination date, 4-digit sequence number. 17-digit IDs are treated as
    18-digit IDs whose leading zero was lost (numeric conversion). Other forms: the date field is
    located with a regex and the leading 6 digits are used as prefix.
    """
    out = {"id_len": len(fid), "id_form": None, "prefix": None, "date": pd.NaT, "seq": None,
           "has_alpha": bool(re.search(r"[A-Za-z]", fid))}
    if fid.isdigit() and len(fid) in (17, 18):
        s = fid.zfill(18)
        d = pd.to_datetime(s[6:14], format="%Y%m%d", errors="coerce")
        if not pd.isna(d):
            out.update(id_form="18-digit" if len(fid) == 18 else "17-digit (leading zero restored)",
                       prefix=s[:6], date=d, seq=int(s[14:]))
            return out
    m = DATE_RE.search(fid)
    if m:
        d = pd.to_datetime(m.group(0), format="%Y%m%d", errors="coerce")
        lead = re.match(r"\d+", fid)
        out.update(id_form="non-standard (regex date)", date=d,
                   prefix=lead.group(0)[:6] if lead else None,
                   seq=int(fid[m.end():]) if fid[m.end():].isdigit() else None)
    else:
        out["id_form"] = "unparsed"
    return out


def age_months(code: str) -> int:
    """Age code -> months. 'M5'..'M12' are months, 'Y1'..'Y17' years."""
    unit, n = code[0], int(code[1:])
    if unit == "M":
        return n
    if unit == "Y":
        return 12 * n
    raise ValueError(code)


def prepare(df: pd.DataFrame, split: str) -> pd.DataFrame:
    parsed = pd.DataFrame([parse_folder_id(x) for x in df["Separate folders labeled"]], index=df.index)
    out = pd.DataFrame({
        "split": split,
        "folder_id": df["Separate folders labeled"],
        "y": df["Category"].map(CLASS_MAP),
        "sex": df["Gender"],
        "male": (df["Gender"] == "male").astype(int),
        "age_code": df["Age"],
    })
    if out["y"].isna().any():
        raise ValueError("Unknown category label")
    out["y"] = out["y"].astype(int)
    out["age_months"] = out["age_code"].map(age_months)
    out["age_cont"] = out["age_months"] / 12.0                       # primary: M*/12, Y*
    out["age_int"] = np.where(out["age_code"].str[0] == "M", 0, out["age_months"] // 12)  # M* -> 0
    out = pd.concat([out, parsed], axis=1)
    out["year"] = out["date"].dt.year
    return out
