"""Memorization probe: do models know the public CIRCA/LUDWIG answers better than equally plausible new text?

For each original we compare the public answer (L0) with its reframed version, which has the
same words and meaning but a new word order that cannot appear in any training corpus.
  * completion: give "Question: q / Answer: <first half>", greedy-continue, compare to the true second half
  * min-k% log-prob: mean of the lowest k% token log-probs of the answer given the question (Shi et al., 2024)
A model that memorised the benchmark completes and scores L0 far better than the reframed control.

usage: python run_memorization.py [--config config.yaml] [--models ...] [--limit N]
"""
import argparse, json, os
import yaml
from tqdm import tqdm
from drift_eval import backends, data

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--models", nargs="*")
ap.add_argument("--limit", type=int)
ap.add_argument("--out", default="results")
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))
os.chdir(os.path.dirname(os.path.abspath(args.config)))
o, v = data.load(cfg)
mc = cfg.get("memorization", {})
k = mc.get("min_k_percent", 20) / 100

ev = o
restr = v[v.transformations == "reframe"].set_index("base_id").rewritten_answer   # same meaning, new wording
ev = ev[ev.base_id.isin(restr.index)]
lim = args.limit or mc.get("max_items")
if lim:
    ev = ev.head(lim)


def lcs(a, b):
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            m[i + 1][j + 1] = m[i][j] + 1 if x == y else max(m[i][j + 1], m[i + 1][j])
    return m[-1][-1]


def rouge_l(pred, ref):
    p, r = pred.lower().split(), ref.lower().split()
    if not p or not r:
        return 0.0
    l = lcs(p, r)
    return 0.0 if l == 0 else 2 * l / (len(p) + len(r))


def probe(bk, q, ans):
    w = ans.split()
    cut = max(1, len(w) // 2)
    head, tail = " ".join(w[:cut]), " ".join(w[cut:])
    prefix = f"Question: {q}\nAnswer: "
    cont = bk.complete(prefix + head + " ", max(4, 2 * len(tail.split()))).split("\n")[0]
    cont = " ".join(cont.split()[:len(tail.split())])
    lps = bk.token_logprobs(prefix, ans)
    low = sorted(lps)[:max(1, int(len(lps) * k))]
    return dict(rougeL=round(rouge_l(cont, tail), 4), exact=cont.strip(" .").lower() == tail.strip(" .").lower(),
                min_k=round(sum(low) / len(low), 4), mean_lp=round(sum(lps) / len(lps), 4), continuation=cont)


os.makedirs(f"{args.out}/memorization", exist_ok=True)
for spec in cfg["models"]:
    if args.models and spec["name"] not in args.models:
        continue
    path = f"{args.out}/memorization/{spec['name']}.jsonl"
    done = {json.loads(l)["base_id"] for l in open(path)} if os.path.exists(path) else set()
    todo = ev[~ev.base_id.isin(done)]
    if todo.empty:
        continue
    bk = backends.make(spec)
    with open(path, "a") as f:
        for r in tqdm(todo.itertuples(), total=len(todo), desc=f"memorization {spec['name']}"):
            for kind, ans in [("public_L0", r.answer), ("reframe_control", restr[r.base_id])]:
                rec = dict(model=spec["name"], params_b=spec.get("params_b"), base_id=r.base_id, source=r.source,
                           kind=kind, answer=ans, **probe(bk, r.question, ans))
                f.write(json.dumps(rec) + "\n"); f.flush()
print("done")
