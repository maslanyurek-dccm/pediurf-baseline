"""Only evaluate.py reads the test file. audit.py (descriptive) and io.py (defines the
private reader) are the documented exceptions."""
from pathlib import Path
import re

SRC = Path(__file__).resolve().parents[1] / "src/pediurf"
ALLOWED = {"evaluate.py", "audit.py", "io.py"}


def test_only_evaluate_reads_test():
    pat = re.compile(r"_read_test_raw|[\"'/]test\.csv|\[\"test\"\]|\['test'\]")
    offenders = [p.name for p in SRC.glob("*.py") if p.name not in ALLOWED and pat.search(p.read_text(encoding="utf-8"))]
    assert not offenders, offenders
