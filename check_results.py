"""Recomputes the headline numbers from the raw predictions and fails if any of them is wrong."""
import glob
import pandas as pd

EXPECTED = {"0.5b": (73.9, 63.6), "1.5b": (86.4, 71.7), "3b": (63.9, 55.8), "7b": (88.9, 71.7),
            "14b": (91.9, 75.6), "32b": (95.0, 82.5), "72b": (93.6, 79.7)}


def auc(d):
    """Chance that a real-yes item gets a higher yes score than a real-no item."""
    s = d.logp_yes - d.logp_no
    r, y = s.rank(), d.gold == "Yes"
    n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


print(f"{'model':<14}{'original':>10}{'casual':>9}{'lost':>7}{'AUC orig':>10}{'AUC casual':>12}")
for size, (want_a, want_b) in EXPECTED.items():
    d = pd.read_json(f"results/preds/qwen2.5-{size}__zero.jsonl.gz", lines=True)
    a, b = d[d.level == "L0"], d[d.level == "L3"]
    acc_a, acc_b = 100 * a.correct.mean(), 100 * b.correct.mean()
    print(f"qwen2.5-{size:<6}{acc_a:>10.1f}{acc_b:>9.1f}{acc_a - acc_b:>7.1f}{auc(a):>10.3f}{auc(b):>12.3f}")
    assert abs(acc_a - want_a) < 0.06 and abs(acc_b - want_b) < 0.06, f"{size} does not match the README"

files = sorted(glob.glob("results/preds/*.jsonl.gz"))
allp = pd.concat([pd.read_json(f, lines=True) for f in files], ignore_index=True)
ex = allp[allp.exemplars.map(lambda e: isinstance(e, list) and len(e) > 0)]
used = sum(ex.exemplars.map(len))
leaks = sum(b in e for b, e in zip(ex.base_id, ex.exemplars))
print(f"\n{len(allp):,} predictions, {used:,} solved examples used, {leaks} from the item being tested")
assert len(allp) == 123_333 and used == 158_571 and leaks == 0
print("All headline numbers match.")
