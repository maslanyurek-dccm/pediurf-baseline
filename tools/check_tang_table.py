"""Check inputs/tang_table2.csv against Table 2 of Tang et al. (2026).

Place the article PDF at inputs/Tang2026_PediURF.pdf (not redistributed). Requires pypdf==5.4.0,
which is not in requirements.txt. Writes docs/tang_table2_check.md."""
import re
from pathlib import Path
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
r = PdfReader(ROOT / "inputs/Tang2026_PediURF.pdf")
txt = "\n".join(p.extract_text() for p in r.pages)
pat = r"^([A-Za-z][\w\-]*?(?:[_ \-][\w]+)*)\s*(?:\[\d+\])?\s+" + r"\s+".join([r"([\d.]+)±([\d.]+)"] * 4)
norm = lambda s: s.replace("-", "_").replace(" ", "_").lower()
pdf = {norm(m.group(1).strip()): [float(x) for x in m.groups()[1:]] for m in re.finditer(pat, txt, re.M)}
t = pd.read_csv(ROOT / "inputs/tang_table2.csv")
cols = ["accuracy_pct", "accuracy_sd", "precision_pct", "precision_sd", "recall_pct", "recall_sd", "f1_pct", "f1_sd"]
lines = ["# Check of inputs/tang_table2.csv against the PDF (Tang et al. 2026, Table 2)", "",
         "| model | status |", "|---|---|"]
bad = 0
for _, x in t.iterrows():
    v = pdf.get(norm(x.model))
    ok = v is not None and all(abs(a - b) < 1e-9 for a, b in zip(v, x[cols].astype(float)))
    bad += not ok
    lines.append(f"| {x.model} | {'identical (8 values)' if ok else 'MISMATCH / not found'} |")
lines += ["", f"Rows checked: {len(t)}; problems: {bad}. PDF rows not used (ablation rows): "
          f"{', '.join(k for k in pdf if k not in {norm(m) for m in t.model})}."]
(ROOT / "docs/tang_table2_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(lines[-1])
