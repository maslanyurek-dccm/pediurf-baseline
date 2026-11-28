from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_cell_table_totals():
    c = pd.read_csv(ROOT / "data_derived/cell_table.csv")
    assert c.train_n.sum() == 4212 and c.test_n.sum() == 1053
    for s in ("train", "test"):
        assert (c[[f"{s}_distal", f"{s}_midshaft", f"{s}_proximal"]].sum(1) == c[f"{s}_n"]).all()


def test_audit_core_facts():
    j = json.loads((ROOT / "results/audit.json").read_text())
    assert j["files_match_figshare_v2"]
    assert j["n_date_unparsed"] == 0
    assert j["n_rep_prefixes"] == 51 and j["n_rep_records"] == 103 and j["n_rep_prefixes_cross_split"] == 13
