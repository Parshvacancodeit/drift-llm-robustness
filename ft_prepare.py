"""FINE-TUNING STEP 1 (run on a LOGIN / TRANSFER node: it needs internet, no GPU).

Builds the training data for the side experiment "does training on clean indirect answers make a model
robust to informal ones?". Downloads Circa (and LUDWIG if reachable), keeps only clear Yes / No labels,
and REMOVES everything that overlaps with our 360 test items:
  - the same answer text (any version, clean or informal),
  - the same question text,
  - the same canonical question (Circa's canquestion-X, our question_group).
So every item we later score is one the fine-tuned model has never seen, not even its question.

    python ft_prepare.py                       # downloads Circa from GitHub, tries LUDWIG from Hugging Face
    python ft_prepare.py --circa circa-data.tsv --no-ludwig

Writes ft_data/train.jsonl, ft_data/val.jsonl and ft_data/report.json (counts removed, label balance).
"""
import argparse, glob, json, os, re

import pandas as pd

CIRCA_URL = "https://raw.githubusercontent.com/google-research-datasets/circa/main/circa-data.tsv"

ap = argparse.ArgumentParser()
ap.add_argument("--circa", default=CIRCA_URL, help="path or URL of circa-data.tsv")
ap.add_argument("--no-ludwig", action="store_true", help="Circa only")
ap.add_argument("--ludwig", help="optional local LUDWIG file (csv/json/jsonl/parquet); default: try Hugging Face UCL-DARK/ludwig")
ap.add_argument("--originals", default="data/originals.csv")
ap.add_argument("--versions", default="data/versions.csv")
ap.add_argument("--out", default="ft_data")
ap.add_argument("--val-frac", type=float, default=0.05)
ap.add_argument("--seed", type=int, default=544)
args = ap.parse_args()


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def qslug(q):  # same rule prepare_data.py uses for question_group
    return "q_" + re.sub(r"[^a-z0-9]+", "_", str(q).lower()).strip("_")[:60]


def pick(df, *names):
    for n in names:
        for c in df.columns:
            if c.lower() == n:
                return c
    return None


# ---- what must never appear in training: our 360 test items --------------------------------
o = pd.read_csv(args.originals)
v = pd.read_csv(args.versions)
ban_ans = set(v.rewritten_answer.map(norm)) | set(o.answer.map(norm))
ban_q = set(o.question.map(norm))
ban_grp = set(o.question_group.dropna()) | set(o.question.map(qslug))

# ---- Circa ----------------------------------------------------------------------------------
c = pd.read_csv(args.circa, sep="\t")
qc, cq, ac = pick(c, "question-x"), pick(c, "canquestion-x"), pick(c, "answer-y")
lc = pick(c, "goldstandard1")
assert all([qc, ac, lc]), f"unexpected Circa columns: {list(c.columns)}"
circa = pd.DataFrame({"question": c[qc], "answer": c[ac], "label": c[lc].astype(str).str.strip(),
                      "canon": c[cq] if cq else c[qc], "source": "circa"})
n_circa_all = len(circa)
circa = circa[circa.label.isin(["Yes", "No"])]  # strict labels only: drop 'in the middle', 'conditional', 'other' ...
n_circa_yn = len(circa)
frames = [circa]

# ---- LUDWIG (optional) ------------------------------------------------------------------------
n_lud = 0
if not args.no_ludwig:
    try:
        if args.ludwig:
            files = [args.ludwig]
        else:
            from huggingface_hub import snapshot_download
            root = snapshot_download("UCL-DARK/ludwig", repo_type="dataset")
            files = [f for e in ("csv", "json", "jsonl", "parquet") for f in glob.glob(f"{root}/**/*.{e}", recursive=True)]
        parts = []
        for f in files:
            d = (pd.read_parquet(f) if f.endswith(".parquet") else pd.read_json(f, lines=f.endswith(".jsonl"))
                 if f.endswith(("json", "jsonl")) else pd.read_csv(f))
            q, a, l = pick(d, "utterance", "question"), pick(d, "response", "answer"), pick(d, "implicature", "label")
            if q and a and l:
                parts.append(pd.DataFrame({"question": d[q], "answer": d[a],
                                           "label": d[l].astype(str).str.strip().str.capitalize(), "source": "ludwig"}))
        lud = pd.concat(parts).drop_duplicates(["question", "answer"])
        lud = lud[lud.label.isin(["Yes", "No"])]
        lud["canon"] = lud.question
        n_lud = len(lud)
        frames.append(lud)
        print(f"LUDWIG: {n_lud} Yes/No pairs from {len(files)} file(s)")
    except Exception as e:  # never block the experiment on the small extra dataset
        print(f"LUDWIG skipped ({type(e).__name__}: {e}); continuing with Circa only")

d = pd.concat(frames, ignore_index=True).dropna(subset=["question", "answer"])
d = d.drop_duplicates(["question", "answer"])

# ---- remove overlap with the test set ---------------------------------------------------------
hit_ans = d.answer.map(norm).isin(ban_ans)
hit_q = d.question.map(norm).isin(ban_q)
hit_grp = d.canon.map(qslug).isin(ban_grp) | d.question.map(qslug).isin(ban_grp)
drop = hit_ans | hit_q | hit_grp
kept = d[~drop].copy()

# ---- balance Yes / No (a 50/50 training set, so training does not just teach "say Yes") --------
n = kept.label.value_counts().min()
kept = pd.concat([g.sample(n, random_state=args.seed) for _, g in kept.groupby("label")])
kept["qgroup"] = kept.canon.map(qslug)

# ---- small validation slice, split by question (only for watching training, never for results) -
groups = kept.qgroup.drop_duplicates().sample(frac=1, random_state=args.seed)
val_groups = set(groups.iloc[: max(1, int(len(groups) * args.val_frac))])
val, train = kept[kept.qgroup.isin(val_groups)], kept[~kept.qgroup.isin(val_groups)]

# ---- hard check: zero overlap with the test items -----------------------------------------------
leak = (train.answer.map(norm).isin(ban_ans) | train.question.map(norm).isin(ban_q) | train.qgroup.isin(ban_grp)).sum()
assert leak == 0, f"{leak} training rows overlap the test set"

os.makedirs(args.out, exist_ok=True)
cols = ["question", "answer", "label", "source", "qgroup"]
train.sample(frac=1, random_state=args.seed)[cols].to_json(f"{args.out}/train.jsonl", orient="records", lines=True)
val[cols].to_json(f"{args.out}/val.jsonl", orient="records", lines=True)
rep = {
    "circa_rows": n_circa_all, "circa_yes_no": n_circa_yn, "ludwig_yes_no": n_lud,
    "removed_same_answer": int(hit_ans.sum()), "removed_same_question": int((hit_q & ~hit_ans).sum()),
    "removed_same_canonical_question": int((hit_grp & ~hit_q & ~hit_ans).sum()), "removed_total": int(drop.sum()),
    "train": len(train), "val": len(val), "train_label_counts": train.label.value_counts().to_dict(),
    "overlap_with_test_items": int(leak),
}
json.dump(rep, open(f"{args.out}/report.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
