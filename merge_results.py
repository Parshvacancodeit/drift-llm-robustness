"""Combine GPU (results/) and CPU (results_cpu/) runs without mixing sources inside one model.

For each model in the config: if results/ already has COMPLETE predictions for every condition, keep them (GPU).
Otherwise, if results_cpu/ is complete for that model, copy all of that model's files into results/ (CPU).
A model is never half-GPU, half-CPU. Prints a status table; run it any time, it is safe to repeat.

    python merge_results.py            # status + merge
    python merge_results.py --dry      # status only
"""
import argparse, glob, json, os, shutil

import pandas as pd
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config_carc.yaml")
ap.add_argument("--gpu", default="results")
ap.add_argument("--cpu", default="results_cpu")
ap.add_argument("--dry", action="store_true")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
n_versions = len(pd.read_csv(cfg["data"]["versions"]))
conds = list(cfg["conditions"])


def done(folder, model):
    """rows per condition (unique variant_ids), and whether every condition is complete"""
    got = {}
    for c in conds:
        f = f"{folder}/preds/{model}__{c}.jsonl"
        got[c] = len({json.loads(l)["variant_id"] for l in open(f)}) if os.path.exists(f) else 0
    return got, all(v >= n_versions for v in got.values())


rows = []
for spec in cfg["models"]:
    m = spec["name"]
    g, g_ok = done(args.gpu, m)
    c, c_ok = done(args.cpu, m)
    use = "GPU" if g_ok else ("CPU" if c_ok else "-")
    if use == "CPU" and not args.dry:
        os.makedirs(f"{args.gpu}/preds", exist_ok=True)
        for f in glob.glob(f"{args.cpu}/preds/{m}__*.jsonl"):
            shutil.copy(f, f"{args.gpu}/preds/")
    memo_src, memo_dst = f"{args.cpu}/memorization/{m}.jsonl", f"{args.gpu}/memorization/{m}.jsonl"
    if not args.dry and use != "-" and os.path.exists(memo_src) and not os.path.exists(memo_dst):
        os.makedirs(os.path.dirname(memo_dst), exist_ok=True)   # memorization probe: take whichever side has it
        shutil.copy(memo_src, memo_dst)
    rows.append({"model": m, "gpu_rows": sum(g.values()), "cpu_rows": sum(c.values()),
                 "needed": n_versions * len(conds), "using": use})
print(pd.DataFrame(rows).to_string(index=False))
print("\n'-' = not finished anywhere yet. Run analyze.py once the models you want say GPU or CPU.")
