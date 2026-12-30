"""Run every model on every version of every item, under each condition.

usage: python run_eval.py [--config config.yaml] [--models qwen2.5-0.5b ...] [--conditions zero three ...] [--limit N]
Writes one JSONL per (model, condition) under results/preds/, resuming where a previous run stopped.
"""
import argparse, json, math, os, time
import yaml
from tqdm import tqdm
from drift_eval import backends, data, prompts

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--models", nargs="*")
ap.add_argument("--conditions", nargs="*")
ap.add_argument("--limit", type=int, help="first N eval originals only (smoke test)")
ap.add_argument("--out", default="results")
args = ap.parse_args()

cfg = yaml.safe_load(open(args.config))
os.chdir(os.path.dirname(os.path.abspath(args.config)))
o, v = data.load(cfg)
if "rewritten_answer" not in v.columns:
    raise SystemExit("This repo ships labels and predictions, not the item text. See data/README.md to build the full dataset.")
items = v
if args.limit:
    items = items[items.base_id.isin(items.base_id.drop_duplicates().head(args.limit))]
os.makedirs(f"{args.out}/preds", exist_ok=True)

for spec in cfg["models"]:
    if args.models and spec["name"] not in args.models:
        continue
    bk = None
    for cond, cc in cfg["conditions"].items():
        if args.conditions and cond not in args.conditions:
            continue
        path = f"{args.out}/preds/{spec['name']}__{cond}.jsonl"
        done = set()
        if os.path.exists(path):
            done = {json.loads(l)["variant_id"] for l in open(path)}
        todo = items[~items.variant_id.isin(done)]
        if todo.empty:
            continue
        bk = bk or backends.make(spec)
        with open(path, "a") as f:
            for it in tqdm(todo.itertuples(), total=len(todo), desc=f"{spec['name']} {cond}"):
                t0 = time.time()
                extra = {}
                answer = it.rewritten_answer
                if cond == "answer_only":
                    msgs = prompts.answer_only(answer)
                elif cond == "normalize":
                    answer = bk.generate(prompts.normalize(answer), cc.get("max_tokens", 60)).strip().strip('"')
                    extra["normalized_answer"] = answer
                    msgs = prompts.classify(it.context, it.question, answer)
                else:
                    shots = data.exemplars(o, v, it, cc["shots"], cc.get("exemplar_level", "L0"), cfg["seed"]) if cc.get("shots") else []
                    extra["exemplars"] = [s["base_id"] for s in shots]
                    msgs = prompts.classify(it.context, it.question, answer, shots, cc.get("template", 0))
                    extra["template"] = cc.get("template", 0)
                if hasattr(bk, "skill"):
                    bk.hint = it.gold_label
                ly, ln = bk.score_yes_no(msgs)
                p_yes = 1 / (1 + math.exp(ln - ly))
                pred = "Yes" if ly >= ln else "No"
                rec = dict(model=spec["name"], params_b=spec.get("params_b"), condition=cond, variant_id=it.variant_id,
                           base_id=it.base_id, level=it.level, transformations=it.transformations, gold=it.gold_label,
                           logp_yes=round(ly, 4), logp_no=round(ln, 4), p_yes=round(p_yes, 5), pred=pred,
                           correct=pred == it.gold_label, p_gold=round(p_yes if it.gold_label == "Yes" else 1 - p_yes, 5),
                           secs=round(time.time() - t0, 3), **extra)
                f.write(json.dumps(rec) + "\n"); f.flush()
print("done")
