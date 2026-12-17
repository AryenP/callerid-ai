"""Drop results.csv rows whose commit is unknown (written before the first commit) and exact duplicates."""

import csv
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/results.csv")
rows = list(csv.DictReader(path.open()))
seen, keep = set(), []
for r in rows:
    key = tuple(r.values())
    if r["commit"] != "unknown" and key not in seen:
        seen.add(key)
        keep.append(r)
with path.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(keep)
print(f"{len(rows)} -> {len(keep)} rows")
