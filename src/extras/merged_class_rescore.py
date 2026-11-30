"""Failure-mode test 1 (exploratory, run after the freeze): re-score Real World with look-alike classes merged.

Question: are the most frequent confusions (Bottle/Soda, Computer/Laptop/Monitor, Couch/Bed) mostly
label ambiguity? If merging these classes raises macro-F1 a lot, the errors are ambiguity between
neighbouring classes rather than a general failure. The merged groups were chosen AFTER seeing the
100% fine-tuning confusions, so this analysis is exploratory and changes no selection.

Uses only saved prediction files; no model is run. Writes results/tables/merged_class_rescore.csv.
Run from the repository root:  python3 -m src.extras.merged_class_rescore
"""
import csv
from pathlib import Path

import numpy as np

from src.eval.metrics import confusion, macro_f1

ROOT = Path(".")
GROUPS = [("Bottle", "Soda"), ("Computer", "Laptop", "Monitor"), ("Couch", "Bed")]

names = [r["class"] for r in csv.DictReader(open(ROOT / "results/tables/per_class_recall_100.csv"))]
idx = {n: i for i, n in enumerate(names)}
remap = np.arange(len(names))
dropped = []
for g in GROUPS:
    for n in g[1:]:
        remap[idx[n]] = idx[g[0]]
        dropped.append(idx[n])
kept = np.array([i for i in range(len(names)) if i not in dropped])


def merged_macro_f1(y, p):
    """Macro-F1 over the kept classes only (65 minus the merged-away classes), not over empty ones."""
    cm = confusion(remap[y], remap[p], len(names))
    tp = np.diag(cm).astype(float)
    den = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, den, out=np.zeros(len(names)), where=den > 0)
    return float(f1[kept].mean())

runs = list(csv.DictReader(open(ROOT / "results/tables/per_run.csv")))
out = []
for r in runs:
    f = ROOT / f"results/predictions/real_world/{r['run']}_e{int(r['epoch']):02d}_real_world.csv"
    if not f.exists():
        f = ROOT / f"results/predictions/real_world/{r['run']}_e{int(r['epoch'])}_real_world.csv"
    rows = list(csv.DictReader(open(f)))
    y = np.array([int(x["label"]) for x in rows])
    p = np.array([int(x["pred"]) for x in rows])
    orig = macro_f1(y, p)
    merged = merged_macro_f1(y, p)
    out.append({"budget": r["budget"], "seed": r["seed"], "method": r["method"],
                "macro_f1": round(orig, 4), "macro_f1_merged": round(merged, 4),
                "gain": round(merged - orig, 4), "check_orig_vs_table": round(orig - float(r["rw_macro_f1"]), 6)})

with open(ROOT / "results/tables/merged_class_rescore.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader(); w.writerows(out)

print("max |recomputed - table| =", max(abs(o["check_orig_vs_table"]) for o in out))
print("budget  method                          F1    merged   gain   (mean of 3 seeds)")
for b in ("10", "25", "50", "100"):
    for m in ("Linear probe (val-loss epoch)", "Fine-tuning, val-loss epoch", "Fine-tuning, Rule W"):
        sel = [o for o in out if o["budget"] == b and o["method"] == m]
        a = np.mean([o["macro_f1"] for o in sel]); c = np.mean([o["macro_f1_merged"] for o in sel])
        print(f"{b:>5}  {m:<30} {a:.3f}  {c:.3f}  {c-a:+.3f}")
