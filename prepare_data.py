"""STEP 1 - turn the one-row-per-item ladder sheet into the files the pipeline reads.

Input: a "ladder wide" CSV, one row per item:
    base_id, source, question, gold_label, implicature_type, L0 original,
    then one column per version, named "L<level> <transformation>", e.g.
    L1 slang, L1 frag, L1 reframe, L2 slang+reframe, L3 slang+reframe+frag
    (any spelling like "L1-SLANG", "L1-FRAGMENTATION", "L3-SLANG-REFRAME-FRAG" is understood)
The ladder is read from these column names, so changing what L2/L3 are needs no code change.
Optional extra columns are used if present: context, figurative, question_group.
Every item is scored. There is no train/test split: worked examples for the learn_k runs are taken
from OTHER items at run time (never the same item, never one asking the same question).
A blank cell (e.g. no reframe possible) just means that version does not exist.

Output (in --out, default data/):
    originals.csv            one row per item
    versions.csv             one row per (item, version) - what the models are tested on
    annotation_sheet.csv     blind sheet for human checkers: shuffled, NO gold label, NO version name
    annotation_key.csv       private key that maps sheet rows back to variant_id (keep away from annotators)

usage: python prepare_data.py ../DRIFT_ladder_wide_v1.0.csv [--out data]   (no scenario context by default: prompts are just X asks / Y answers)
"""
import argparse, hashlib, os, re, warnings
import pandas as pd
from drift_eval.data import SYNONYMS

warnings.filterwarnings("ignore", category=FutureWarning)

BASE = ["base_id", "source", "question", "gold_label", "implicature_type", "L0 original"]
LADDER_COL = re.compile(r"^L([0-3])\s*[-_:. ]\s*(.+)$", re.I)   # "L<level> <transformation(s)>", e.g. "L2-SLANG+REFRAME"
STOP = set("a an the and or but so to of in on at for with is am are was were be been i im i'm you we it it's its my me "
           "that this do does did have has had will would can could just".split())


def h(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def qgroup(q):
    return "q_" + re.sub(r"[^a-z0-9]+", "_", str(q).lower()).strip("_")[:60]


def content_words(s):
    return {w for w in re.findall(r"[a-z0-9']+", str(s).lower()) if w not in STOP}


ap = argparse.ArgumentParser()
ap.add_argument("wide")
ap.add_argument("--out", default="data")
ap.add_argument("--groups", default="question_groups.csv",
                help="base_id -> question_group for the v1.0 items (same question, different wording); others use the question text")
ap.add_argument("--context-from", help="optional CSV with base_id,context (e.g. ../DRIFT_originals_v1.0.csv)")
ap.add_argument("--seed", type=int, default=544)
args = ap.parse_args()

w = pd.read_csv(args.wide)
w.columns = [c.strip() for c in w.columns]
COLS = {}
for c in w.columns:
    mt = LADDER_COL.match(c)
    if mt:
        parts = [p for p in re.split(r"[\s+\-_,&/]+", mt.group(2).lower()) if p]
        unknown = [p for p in parts if p not in SYNONYMS]
        if unknown:
            raise SystemExit(f"column '{c}': unknown transformation name(s) {unknown}; known: {sorted(set(SYNONYMS))}")
        COLS[c] = (f"L{mt.group(1)}", "+".join(SYNONYMS[p] for p in parts))
if "L0 original" not in w.columns:  # accept "L0-ORIGINAL" etc.
    l0 = [c for c, (l, t) in COLS.items() if t == "orig"]
    if l0:
        w = w.rename(columns={l0[0]: "L0 original"}); COLS = {("L0 original" if c == l0[0] else c): x for c, x in COLS.items()}
missing = [c for c in BASE if c not in w.columns]
if missing:
    raise SystemExit(f"the ladder file is missing columns: {missing}")
if w.base_id.duplicated().any():
    raise SystemExit(f"duplicate base_id values: {w.base_id[w.base_id.duplicated()].tolist()[:5]}")
w["gold_label"] = w.gold_label.str.strip().str.capitalize()
bad = w[~w.gold_label.isin(["Yes", "No"])]
if len(bad):
    raise SystemExit(f"gold_label must be Yes/No; bad rows: {bad.base_id.tolist()[:5]}")
if w["L0 original"].isna().any():
    raise SystemExit("every item needs an 'L0 original' answer")

# --- originals -------------------------------------------------------------------------------------
o = w[["base_id", "source", "question", "gold_label", "implicature_type"]].copy()
o["answer"] = w["L0 original"]
o["context"] = w["context"] if "context" in w else pd.NA
if args.context_from:
    ctx = pd.read_csv(args.context_from)[["base_id", "context"]].set_index("base_id").context
    o["context"] = o.context.fillna(o.base_id.map(ctx))
o["figurative"] = w["figurative"].astype(bool) if "figurative" in w else o.implicature_type.eq("figurative")
o["question_group"] = w["question_group"] if "question_group" in w else pd.NA

# question_group: items asking the same question; used only so a worked example never asks the item's own question
grp = pd.read_csv(args.groups).set_index("base_id").question_group if os.path.exists(args.groups) else pd.Series(dtype=object)
o["question_group"] = o.question_group.fillna(o.base_id.map(grp)).fillna(o.question.map(qgroup))

# --- versions (long format) ------------------------------------------------------------------------
rows = []
for rec in w.to_dict("records"):
    l0 = rec["L0 original"]
    for col, (lvl, t) in COLS.items():
        ans = rec[col]
        if pd.isna(ans) or not str(ans).strip():
            continue
        kept = content_words(l0)
        rows.append(dict(variant_id=f"{rec['base_id']}__{lvl}__{t}__v1", base_id=rec["base_id"], source=rec["source"], level=lvl,
                         n_transforms=0 if t == "orig" else len(t.split("+")), transformations=t,
                         question=rec["question"], rewritten_answer=str(ans).strip(), gold_label=rec["gold_label"].strip().capitalize(),
                         n_words=len(str(ans).split()), len_ratio=round(len(str(ans).split()) / max(1, len(str(l0).split())), 3),
                         word_overlap=round(len(kept & content_words(ans)) / len(kept), 3) if kept else 1.0))
v = pd.DataFrame(rows)

# --- blind annotation sheet: shuffled, no gold label, no version name ---------------------------------
av = v[v.level != "L0"].merge(o[["base_id", "context"]], on="base_id", how="left")
av = av.assign(_k=av.variant_id.map(lambda x: h(args.seed, "ann", x))).sort_values("_k").reset_index(drop=True)
av["sheet_row"] = range(1, len(av) + 1)
sheet = av[["sheet_row", "context", "question", "rewritten_answer"]].rename(columns={"rewritten_answer": "answer"})
sheet["label (Yes/No/Unclear)"] = ""
sheet["meaning_preserved vs original? (Y/N) - second pass only"] = ""

os.makedirs(args.out, exist_ok=True)
o.to_csv(f"{args.out}/originals.csv", index=False)
v.to_csv(f"{args.out}/versions.csv", index=False)
sheet.to_csv(f"{args.out}/annotation_sheet.csv", index=False)
av[["sheet_row", "variant_id"]].to_csv(f"{args.out}/annotation_key.csv", index=False)

print(f"items: {len(o)}  (Yes {int((o.gold_label == 'Yes').sum())} / No {int((o.gold_label == 'No').sum())})")
print(f"all {len(o)} items are scored; question groups: {o.question_group.nunique()}")
print("ladder read from columns:", {c: t for c, (l, t) in COLS.items()})
print("versions per transformation:", v.transformations.value_counts().reindex([c[1] for c in COLS.values()]).to_dict())
for c, (l, t) in COLS.items():
    if len(t.split("+")) != int(l[1]) and t != "orig":
        print(f"  note: column '{c}' has {len(t.split('+'))} transformation(s) but is labelled {l}")
steps = sorted([set(t.split("+")) for l, t in COLS.values() if t != "orig" and int(l[1]) >= 2], key=len)
print("L2 inside L3 (ladder is nested):", all(a <= b for a, b in zip(steps, steps[1:])) if len(steps) > 1 else "n/a")
print(f"context available for {o.context.notna().sum()}/{len(o)} items"
      + ("" if o.context.notna().any() else " (none: prompts will show only the question and answer)"))
print(f"wrote {args.out}/originals.csv, versions.csv, annotation_sheet.csv, annotation_key.csv")
