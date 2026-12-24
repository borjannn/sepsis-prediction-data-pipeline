"""Check that decimal numbers in the text of the paper occur in reports/tables.

A number counts as found if some table value, rounded the same way, equals it: as it is, times
100 (percentages) or as exp(value) (odds ratios). A match does not prove that the sentence is
right, least of all for numbers with one or two decimals. It catches typing errors and results
that changed. Numbers from other sources are listed below with their source.
"""

import math
import re
import sys
from pathlib import Path

import polars as pl

PAPER = Path(__file__).resolve().parent
ELSEWHERE = {
    "challenge scores in docs/mining/LITERATURE.md": """0.360 0.337 0.364 0.042 0.146 0.094 0.048
        0.381 0.164 0.282 0.430 0.96""",
    "rule of the challenge": "0.05",
    "ratio or share of two numbers in the tables": "2.2 1.08",
    "exact by construction": "0.5",
}


def values() -> list[float]:
    out: list[float] = []
    for f in sorted((PAPER.parent / "reports/tables").glob("*.csv")):
        t = pl.read_csv(f, infer_schema_length=None)
        for c in t.columns:
            if t[c].dtype.is_numeric():
                out += [abs(float(v)) for v in t[c].drop_nulls() if math.isfinite(v)]
                if c == "coefficient":
                    out += [math.exp(v) for v in t[c].drop_nulls()]
    return out


def main() -> None:
    text = (PAPER / "paper.md").read_text().split("---\n", 2)[2]
    text = re.sub(r"\$.*?\$|\$\$.*?\$\$|`.*?`", " ", text, flags=re.S)
    found = {m for m in re.findall(r"(?<![\w.])\d+\.\d+(?![\w.])", text)}
    known = {n for block in ELSEWHERE.values() for n in block.split()}
    table = values()
    rounded = {d: {f"{v * k:.{d}f}" for v in table for k in (1, 100)} for d in (1, 2, 3)}
    missing = sorted(n for n in found - known if n not in rounded[len(n.split(".")[1])])
    print(f"{len(found)} decimal numbers, {len(found & known)} from other sources")
    if missing:
        sys.exit(f"Not found in reports/tables: {', '.join(missing)}")
    print("All others occur in reports/tables")


if __name__ == "__main__":
    main()
