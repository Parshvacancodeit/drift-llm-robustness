"""PRIOR-METHOD BASELINE (GPU job): the Circa paper's approach (Louis et al., 2020), a fine-tuned classifier.

Louis et al. solved Circa by fine-tuning BERT on (question, answer) pairs, starting from an MNLI-trained model.
We do the same with RoBERTa-large-MNLI, a different model family from the Qwen models we test:
  - TRAIN on clean Circa (+LUDWIG) from ft_prepare.py, with our 360 items and their questions removed;
  - SCORE every version of our 360 items (L0 ... L3) - it never sees any informal rewrite in training.
Question it answers: does the task-trained prior method break on informal text more or less than the LLMs?

    python roberta_baseline.py                  # train 3 seeds, save them, score data/versions.csv
    python roberta_baseline.py --score-only     # later: re-score the CURRENT data/versions.csv with the saved models
Outputs: results_roberta/preds/roberta-large-circa-s<seed>__zero.jsonl (same format as run_eval.py)
         results_roberta/roberta_ladder.csv  (accuracy, AUC per level, drop vs L0 with paired 95% range)
"""
import argparse, json, math, os, random, time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="FacebookAI/roberta-large-mnli")
ap.add_argument("--data", default="ft_data")
ap.add_argument("--originals", default="data/originals.csv")
ap.add_argument("--versions", default="data/versions.csv")
ap.add_argument("--out", default="results_roberta")
ap.add_argument("--seeds", type=int, nargs="+", default=[544, 545, 546])
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--max-train", type=int, help="first N training rows only (smoke test)")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--save", default="adapters/roberta", help="saved classifiers go to <save>-s<seed>")
ap.add_argument("--score-only", action="store_true", help="skip training; load the saved classifiers and score")
args = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
# bf16 mixed precision only on Ampere-or-newer GPUs (A40/A100/L40S); older V100/P100 train in plain float32
USE_BF16 = dev == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
os.makedirs(f"{args.out}/preds", exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model)
YES = 1  # label index used for "Yes" in our 2-way head


def rows(path, n=None):
    return [json.loads(l) for l in open(path)][:n]


def batches(pairs, labels, shuffle, bs):
    idx = list(range(len(pairs)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([pairs[k][0] for k in j], [pairs[k][1] for k in j], truncation=True, max_length=128,
                  padding=True, return_tensors="pt").to(dev)
        yield enc, (torch.tensor([labels[k] for k in j], device=dev) if labels is not None else None)


@torch.no_grad()
def p_yes(model, pairs):
    model.eval()
    out = []
    for enc, _ in batches(pairs, None, False, 128):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=USE_BF16):
            logits = model(**enc).logits.float()
        out += torch.softmax(logits, -1)[:, YES].tolist()
    return np.array(out)


train = rows(f"{args.data}/train.jsonl", args.max_train)
val = rows(f"{args.data}/val.jsonl")
tr_pairs, tr_y = [(r["question"], r["answer"]) for r in train], [int(r["label"] == "Yes") for r in train]
va_pairs, va_y = [(r["question"], r["answer"]) for r in val], np.array([int(r["label"] == "Yes") for r in val])

o = pd.read_csv(args.originals)
v = pd.read_csv(args.versions)
test_q = set(o.question.str.lower().str.strip())
assert not any(q.lower().strip() in test_q for q, _ in tr_pairs), "a test question is in the training data"
te_pairs = list(zip(v.question, v.rewritten_answer))
print(f"train {len(train)}  val {len(val)}  test versions {len(v)}  device {dev}  model {args.model}")

all_runs = []
for seed in args.seeds:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    saved = f"{args.save}-s{seed}"
    if args.score_only:
        model = AutoModelForSequenceClassification.from_pretrained(saved).to(dev)
        best = json.load(open(f"{saved}/val.json"))["val_acc"]
        best_state = None
        print(f"seed {seed}: loaded {saved} (validation accuracy {best:.3f})")
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model, num_labels=2, ignore_mismatched_sizes=True).to(dev)  # fresh 2-way head on the MNLI body
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total = args.epochs * math.ceil(len(train) / args.batch)
        warm = max(1, total // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))
        best, best_state, t0 = -1, None, time.time()
        for ep in range(args.epochs):
            model.train()
            for step, (enc, y) in enumerate(batches(tr_pairs, tr_y, True, args.batch)):
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=USE_BF16):
                    loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                if step % 100 == 0:
                    print(f"seed {seed} epoch {ep + 1} step {step}  loss {loss.item():.4f}  {time.time() - t0:.0f}s", flush=True)
            acc = ((p_yes(model, va_pairs) > 0.5) == va_y).mean()
            print(f"seed {seed} epoch {ep + 1}: validation accuracy {acc:.3f}")
            if acc > best:  # checkpoint chosen on validation only, never on our test items
                best, best_state = acc, {k: t.detach().clone() for k, t in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.save_pretrained(saved)  # keep it, so the final dataset can be scored later without retraining
        json.dump({"val_acc": float(best), "seed": seed, "base_model": args.model, "train_rows": len(train)},
                  open(f"{saved}/val.json", "w"))
    p = p_yes(model, te_pairs)
    name = f"roberta-large-circa-s{seed}"
    with open(f"{args.out}/preds/{name}__zero.jsonl", "w") as f:
        for r, py in zip(v.itertuples(), p):
            py = float(min(max(py, 1e-6), 1 - 1e-6))
            pred = "Yes" if py > 0.5 else "No"
            f.write(json.dumps({"model": name, "params_b": 0.355, "condition": "zero", "variant_id": r.variant_id,
                                "base_id": r.base_id, "level": r.level, "transformations": r.transformations,
                                "gold": r.gold_label, "logp_yes": math.log(py), "logp_no": math.log(1 - py),
                                "p_yes": round(py, 5), "pred": pred, "correct": pred == r.gold_label,
                                "p_gold": round(py if r.gold_label == "Yes" else 1 - py, 5), "val_acc": round(best, 4)}) + "\n")
    all_runs.append(pd.DataFrame({"seed": seed, "base_id": v.base_id, "t": v.transformations,
                                  "gold": v.gold_label.eq("Yes").to_numpy(), "p": p}))
    del model, best_state
    if dev == "cuda":
        torch.cuda.empty_cache()

# ---- ladder table: mean over seeds, paired item bootstrap for the drop vs L0 -----------------
from drift_eval import data as D


def auc(y, p):
    pos, neg = p[y], p[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()[: len(pos)]
    return (r.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


R = pd.concat(all_runs)
P = R.groupby(["base_id", "t"]).p.mean().unstack()          # seed-averaged P(Yes), items x versions
G = R.drop_duplicates("base_id").set_index("base_id").gold.loc[P.index].to_numpy()
order = D.ladder_order(v)
rng = np.random.default_rng(544)
out = []
for t in order:
    ok = P[t].notna().to_numpy() & P["orig"].notna().to_numpy()
    pt, p0, g = P[t].to_numpy()[ok], P["orig"].to_numpy()[ok], G[ok]
    acc_t, acc_0 = ((pt > 0.5) == g).mean(), ((p0 > 0.5) == g).mean()
    auc_t, auc_0 = auc(g, pt), auc(g, p0)
    d_acc, d_auc = [], []
    for _ in range(args.boot):
        i = rng.integers(0, len(g), len(g))
        d_acc.append(((p0[i] > 0.5) == g[i]).mean() - ((pt[i] > 0.5) == g[i]).mean())
        d_auc.append(auc(g[i], p0[i]) - auc(g[i], pt[i]))
    seed_acc = [((R[(R.seed == s) & (R.t == t)].p > 0.5) == R[(R.seed == s) & (R.t == t)].gold).mean() for s in args.seeds]
    out.append({"transformation": t, "label": D.label(t), "items": int(ok.sum()),
                "acc": round(acc_t, 3), "acc_seed_min": round(min(seed_acc), 3), "acc_seed_max": round(max(seed_acc), 3),
                "auc": round(auc_t, 3), "acc_drop": round(acc_0 - acc_t, 3),
                "acc_drop_lo": round(np.nanpercentile(d_acc, 2.5), 3), "acc_drop_hi": round(np.nanpercentile(d_acc, 97.5), 3),
                "auc_drop": round(auc_0 - auc_t, 3),
                "auc_drop_lo": round(np.nanpercentile(d_auc, 2.5), 3), "auc_drop_hi": round(np.nanpercentile(d_auc, 97.5), 3)})
T = pd.DataFrame(out)
T.to_csv(f"{args.out}/roberta_ladder.csv", index=False)
print("\nRoBERTa-large-MNLI fine-tuned on Circa (prior method), mean of seeds", args.seeds)
print(T.to_string(index=False))
