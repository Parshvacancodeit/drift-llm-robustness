"""Load DRIFT files and pick worked examples that never come from the item being scored or its question."""
import hashlib
import pandas as pd

# The ladder is read from the data's column names, so changing what L1/L2/L3 are needs no code change.
# Final DRIFT ladder: L1 slang, L1 frag, L1 reframe, L2 slang+reframe, L3 slang+reframe+frag.
PART_ORDER = ["slang", "frag", "reframe", "depunct"]
PRETTY = {"orig": "original", "slang": "slang", "frag": "fragmentation", "reframe": "reframe", "depunct": "no punct."}
SHORT = {"slang": "slang", "frag": "frag", "reframe": "reframe", "depunct": "no-p"}
# spellings accepted in column headers -> canonical name
SYNONYMS = {"original": "orig", "orig": "orig", "slang": "slang", "frag": "frag", "fragment": "frag",
            "fragmentation": "frag", "fragmented": "frag", "reframe": "reframe", "reframed": "reframe", "reframing": "reframe",
            "restruct": "reframe", "restructure": "reframe", "restructured": "reframe", "depunct": "depunct", "nopunct": "depunct"}


def _key(t):
    parts = t.split("+")
    return (0 if t == "orig" else len(parts), [PART_ORDER.index(x) if x in PART_ORDER else 99 for x in parts], t)


def ladder_order(v):
    """Transformations present in the data, ordered L0, L1 (slang, frag, reframe), L2, L3."""
    return sorted(v.transformations.unique(), key=_key)


def label(t):
    if t == "orig":
        return "L0 original"
    parts = t.split("+")
    return f"L{len(parts)} " + " + ".join(PRETTY.get(x, x) for x in parts)


def short(t):
    parts = t.split("+")
    return SHORT.get(t, t) if len(parts) == 1 else f"L{len(parts)}"


def top(v):
    """The most informal version (highest level), e.g. slang+reframe+frag."""
    return [t for t in ladder_order(v) if t != "orig"][-1]


def load(cfg):
    """Every item is scored; there is no train/test split."""
    o = pd.read_csv(cfg["data"]["originals"])
    v = pd.read_csv(cfg["data"]["versions"])
    o = o.drop(columns=[c for c in ["split"] if c in o.columns])
    v = v.drop(columns=[c for c in ["split", "context", "implicature_type", "figurative"] if c in v.columns])
    v = v.merge(o[["base_id", "context", "implicature_type", "figurative"]], on="base_id", how="left")
    v["context"] = v.context.fillna("")
    acc = cfg["data"].get("accepted_variants")
    if acc:
        ok = set(pd.read_csv(acc).variant_id)
        v = v[(v.level == "L0") | v.variant_id.isin(ok)]
    return o, v


def _seed(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def exemplars(o, v, item, k, level_mode, seed):
    """k worked examples from the OTHER items, label-balanced, never the item itself or one asking the same question.

    level_mode 'L0' uses original answers; 'matched' uses the same transformation as the item.
    """
    pool = o[o.base_id != item.base_id]
    if "question_group" in o.columns:
        g = o.loc[o.base_id == item.base_id, "question_group"]
        if len(g):
            pool = pool[pool.question_group != g.iloc[0]]
    s = _seed(seed, item.base_id)
    yes = pool[pool.gold_label == "Yes"].sample(frac=1, random_state=s % 2**31)
    no = pool[pool.gold_label == "No"].sample(frac=1, random_state=(s // 7) % 2**31)
    first, second = (yes, no) if s % 2 else (no, yes)   # alternate which label gets the extra slot
    picks = []
    for i in range(k):
        src = first if i % 2 == 0 else second
        picks.append(src.iloc[i // 2])
    out = []
    for p in picks:
        if level_mode == "matched" and item.transformations != "orig":
            row = v[(v.base_id == p.base_id) & (v.transformations == item.transformations)]
            ans = row.rewritten_answer.iloc[0] if len(row) else p.answer
        else:
            ans = p.answer
        out.append(dict(context=p.context if isinstance(p.context, str) else "", question=p.question,
                        answer=ans, label=p.gold_label, base_id=p.base_id))
    return out
