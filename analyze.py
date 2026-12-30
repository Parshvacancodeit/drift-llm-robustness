"""Turn prediction logs into the report's tables, statistics and figures.

usage: python analyze.py [--config config.yaml] [--results results] [--boot 2000]
Outputs results/tables/*.csv, results/figures/*.png and results/summary.md.
"""
import argparse, glob, json, os, warnings
import numpy as np, pandas as pd, yaml
from scipy.stats import wilcoxon
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from drift_eval import data

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--config", default="config.yaml")
ap.add_argument("--results", default="results")
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
cfg = yaml.safe_load(open(args.config))
os.chdir(os.path.dirname(os.path.abspath(args.config)))
R = args.results
os.makedirs(f"{R}/tables", exist_ok=True); os.makedirs(f"{R}/figures", exist_ok=True)
rng = np.random.default_rng(cfg["seed"])

o, V = data.load(cfg)
ORDER = data.ladder_order(V)            # read from the data: L0, the L1s, then whatever L2/L3 are
LABEL = {t: data.label(t) for t in ORDER}
TOP = data.top(V)                       # the most informal version (L3)
EQ = cfg.get("analysis", {}).get("equivalence_margin", 0.05)   # "no real change" = within +-5 accuracy points
p = pd.concat([pd.read_json(f, lines=True) for f in sorted(glob.glob(f"{R}/preds/*.jsonl*"))], ignore_index=True)
p = p.merge(o[["base_id", "source", "implicature_type", "figurative"]], on="base_id", how="left")
p["correct"] = p.correct.astype(int)
# margin = how sure the model is of the RIGHT answer, in log-odds: >0 right, <0 wrong, bigger = surer.
# Unlike accuracy it still moves when a model is right 100% of the time, so it is the ceiling-proof measure.
p["margin"] = np.where(p.gold == "Yes", p.logp_yes - p.logp_no, p.logp_no - p.logp_yes)
models = [m["name"] for m in cfg["models"] if m["name"] in set(p.model)]
c0 = "zero" if "zero" in set(p.condition) else sorted(p.condition.unique())[0]   # main condition
size = {m["name"]: m.get("params_b") for m in cfg["models"]}
out, md = {}, ["# DRIFT results\n"]


def boot_ci(df, fn):
    """95% CI by resampling source items (base_id), so all versions of an item move together."""
    df = df.reset_index(drop=True)
    codes, ids = pd.factorize(df.base_id)
    pos = [np.flatnonzero(codes == i) for i in range(len(ids))]
    vals = []
    for _ in range(args.boot):
        s = rng.integers(0, len(ids), len(ids))
        vals.append(fn(df.iloc[np.concatenate([pos[i] for i in s])]))
    return np.nanpercentile(vals, [2.5, 97.5])


def boot_rows(M, fn, level=95):
    """CI for fn over an items x columns matrix, resampling items (rows)."""
    M = np.asarray(M, float)
    n = len(M)
    vals = [fn(M[rng.integers(0, n, n)]) for _ in range(args.boot)]
    a = (100 - level) / 2
    return np.nanpercentile(vals, [a, 100 - a])


def acc(df):
    return df.correct.mean()


def auc(df):
    """Bias-free skill: chance that a real-Yes item gets a higher P(Yes) than a real-No item (0.5 = no skill, 1 = perfect).
    Unlike accuracy it is not fooled by a model that just says Yes to everything (Qwen 0.5B does this)."""
    # Same value as sklearn's roc_auc_score (Mann-Whitney U with average ranks for ties), ~50x faster:
    # the bootstrap calls this tens of thousands of times.
    from scipy.stats import rankdata
    y = (df.gold == "Yes").to_numpy()
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    # Rank by the log-odds log P(Yes) - log P(No), not by p_yes: p_yes is stored rounded to 5 decimals, so a very
    # confident model (3B: P(Yes) ~ 1e-6) gets many artificial ties that distort AUC. Same ordering otherwise.
    score = (df.logp_yes - df.logp_no).to_numpy() if "logp_yes" in df else df.p_yes.to_numpy()
    r = rankdata(score)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def save(name, df):
    df.to_csv(f"{R}/tables/{name}.csv", index=False); out[name] = df


# 1. accuracy per transformation, with item-bootstrap CIs and per-label accuracy (answer bias)
rows = []
for (m, c, t), d in p.groupby(["model", "condition", "transformations"]):
    lo, hi = boot_ci(d, acc)
    alo, ahi = boot_ci(d, auc)
    rows.append(dict(model=m, condition=c, transformation=t, level=d.level.iloc[0], n=len(d), acc=acc(d),
                     ci_lo=lo, ci_hi=hi, auc=auc(d), auc_lo=alo, auc_hi=ahi, acc_yes=d[d.gold == "Yes"].correct.mean(), acc_no=d[d.gold == "No"].correct.mean(),
                     yes_no_gap=d[d.gold == "Yes"].correct.mean() - d[d.gold == "No"].correct.mean(),
                     pred_yes_rate=(d.pred == "Yes").mean(), mean_p_gold=d.p_gold.mean()))
A = pd.DataFrame(rows)
A["t_order"] = A.transformation.map(ORDER.index)
save("accuracy", A.sort_values(["condition", "model", "t_order"]).drop(columns="t_order"))

# 2. PDR and McNemar (paired on items, Holm-corrected within each model x condition)
rows = []
for (m, c), d in p.groupby(["model", "condition"]):
    piv = d.pivot_table(index="base_id", columns="transformations", values="correct")
    if "orig" not in piv:
        continue
    tests = []
    for t in [x for x in ORDER[1:] if x in piv]:
        pair = piv[["orig", t]].dropna()
        a, b = pair.orig, pair[t]
        tab = [[((a == 1) & (b == 1)).sum(), ((a == 1) & (b == 0)).sum()], [((a == 0) & (b == 1)).sum(), ((a == 0) & (b == 0)).sum()]]
        pv = mcnemar(tab, exact=True).pvalue
        sub = d[d.base_id.isin(pair.index) & d.transformations.isin(["orig", t])]
        pdr_fn = lambda s: (lambda a0, at: (a0 - at) / a0 if a0 else np.nan)(s[s.transformations == "orig"].correct.mean(), s[s.transformations == t].correct.mean())
        lo, hi = boot_ci(sub, pdr_fn)
        e_lo, e_hi = boot_rows(pair.values, lambda X: (X[:, 0] - X[:, 1]).mean(), level=90)  # for the equivalence test
        a0, at = a.mean(), b.mean()
        tests.append(dict(model=m, condition=c, transformation=t, n_pairs=len(pair), acc_L0=a0, acc_T=at,
                          drop_points=100 * (a0 - at), PDR=(a0 - at) / a0 if a0 else np.nan, PDR_lo=lo, PDR_hi=hi,
                          # above-chance drop: share of the model's skill BEYOND coin-flipping that is lost (fair for weak models)
                          drop_above_chance=1 - (at - 0.5) / (a0 - 0.5) if a0 > 0.55 else np.nan,
                          lost=tab[0][1], gained=tab[1][0], p_mcnemar=pv, drop_ci90_lo=e_lo, drop_ci90_hi=e_hi))
    if tests:
        adj = multipletests([x["p_mcnemar"] for x in tests], method="holm")[1]
        for x, q in zip(tests, adj):
            x["p_holm"] = q; x["significant"] = q < 0.05
            # TOST-style equivalence: the whole 90% CI of the drop sits inside +-EQ -> "proven unaffected"
            if q < 0.05:
                x["verdict"] = "hurt" if x["drop_points"] > 0 else "helped"
            elif x["drop_ci90_lo"] > -EQ and x["drop_ci90_hi"] < EQ:
                x["verdict"] = f"unaffected (within +-{EQ * 100:.0f} pts)"
            else:
                x["verdict"] = "unclear (need more items)"
        rows += tests
save("pdr_mcnemar", pd.DataFrame(rows))

# 2b. AUC drop, paired on items (bias-free version of the drop; the main measure for models with a strong Yes/No bias)
from sklearn.metrics import roc_auc_score
rows = []
for (m, c), d in p.groupby(["model", "condition"]):
    piv = d.pivot_table(index="base_id", columns="transformations", values="p_yes")
    gold = (d.groupby("base_id").gold.first() == "Yes").astype(float)
    if "orig" not in piv:
        continue
    for t in [x for x in ORDER[1:] if x in piv]:
        pr = piv[["orig", t]].dropna()
        M = np.column_stack([gold[pr.index].values, pr.orig.values, pr[t].values])
        f = lambda X: (roc_auc_score(X[:, 0], X[:, 1]) - roc_auc_score(X[:, 0], X[:, 2])) if 0 < X[:, 0].sum() < len(X) else np.nan
        est = f(M); lo, hi = boot_rows(M, f)
        rows.append(dict(model=m, condition=c, transformation=t, n=len(M), auc_L0=roc_auc_score(M[:, 0], M[:, 1]),
                         auc_T=roc_auc_score(M[:, 0], M[:, 2]), auc_drop=est, ci_lo=lo, ci_hi=hi,
                         verdict="hurt" if lo > 0 else "helped" if hi < 0 else "no clear change"))
save("auc_drop", pd.DataFrame(rows))

# 3. consistency vs robust accuracy (consistency alone rewards being consistently wrong)
rows = []
for (m, c), d in p.groupby(["model", "condition"]):
    g = d.groupby("base_id")
    cons = g.pred.nunique().eq(1)
    rob = g.correct.min().eq(1)
    rows.append(dict(model=m, condition=c, items=len(cons), full_consistency=cons.mean(), robust_accuracy=rob.mean(),
                     L0_accuracy=d[d.transformations == "orig"].correct.mean(),
                     consistently_wrong=(cons & ~g.correct.max().eq(1)).mean()))
save("consistency", pd.DataFrame(rows))

# 4. what happens to each item between L0 and a rewrite
#    conditional retention = of the items right at L0, share still right after the rewrite
#    correct->wrong rate   = of the items right at L0, share that break      (= 1 - retention)
#    wrong->correct rate   = of the items wrong at L0, share that get fixed (luck / noise level)
rows = []
for (m, c), d in p.groupby(["model", "condition"]):
    piv = d.pivot_table(index="base_id", columns="transformations", values="correct")
    gold = d.groupby("base_id").gold.first()
    if "orig" not in piv:
        continue
    for t in [x for x in ORDER[1:] if x in piv]:
        pr = piv[["orig", t]].dropna()
        ok, bad = pr[pr.orig == 1], pr[pr.orig == 0]
        broke = ok[ok[t] == 0].index
        rows.append(dict(model=m, condition=c, transformation=t, n_L0_correct=len(ok), n_L0_wrong=len(bad),
                         conditional_retention=(ok[t] == 1).mean() if len(ok) else np.nan,
                         correct_to_wrong=(ok[t] == 0).mean() if len(ok) else np.nan,
                         wrong_to_correct=(bad[t] == 1).mean() if len(bad) else np.nan,
                         net_flips=int((bad[t] == 1).sum() - (ok[t] == 0).sum()),
                         broke_gold_yes=int((gold[broke] == "Yes").sum()), broke_gold_no=int((gold[broke] == "No").sum())))
save("flips", pd.DataFrame(rows))

# 5. hidden brittleness: confidence in the gold label drops even on items still answered correctly
rows = []
for (m, c), d in p.groupby(["model", "condition"]):
    piv = d.pivot_table(index="base_id", columns="transformations", values="p_gold")
    cor = d.pivot_table(index="base_id", columns="transformations", values="correct")
    for t in [x for x in ORDER[1:] if x in piv]:
        both = cor[(cor.orig == 1) & (cor[t] == 1)].index
        rows.append(dict(model=m, condition=c, transformation=t, n_both_correct=len(both),
                         p_gold_L0=piv.loc[both, "orig"].mean(), p_gold_T=piv.loc[both, t].mean(),
                         confidence_drop=(piv.loc[both, "orig"] - piv.loc[both, t]).mean()))
save("confidence", pd.DataFrame(rows))

# 6. by implicature type and figurative (main condition)
rows = []
for (m, c, it), d in p[p.condition == c0].groupby(["model", "condition", "implicature_type"]):
    a0 = d[d.transformations == "orig"].correct.mean(); a3 = d[d.transformations == TOP].correct.mean()
    rows.append(dict(model=m, condition=c, implicature_type=it, items=d.base_id.nunique(), acc_L0=a0, acc_L3=a3,
                     PDR_L3=(a0 - a3) / a0 if a0 else np.nan))
for (m, c, fg), d in p[p.condition == c0].groupby(["model", "condition", "figurative"]):
    a0 = d[d.transformations == "orig"].correct.mean(); a3 = d[d.transformations == TOP].correct.mean()
    rows.append(dict(model=m, condition=c, implicature_type="FIGURATIVE" if fg else "LITERAL", items=d.base_id.nunique(),
                     acc_L0=a0, acc_L3=a3, PDR_L3=(a0 - a3) / a0 if a0 else np.nan))
save("by_type", pd.DataFrame(rows))

# 7. normalization recovery: share of the zero-shot drop won back by rewriting formally first
if {"zero", "normalize"} <= set(p.condition):
    rows = []
    for m in models:
        z = A[(A.model == m) & (A.condition == "zero")].set_index("transformation").acc
        nz = A[(A.model == m) & (A.condition == "normalize")].set_index("transformation").acc
        for t in ORDER[1:]:
            if t in z and t in nz and "orig" in z:
                gap = z["orig"] - z[t]
                rows.append(dict(model=m, transformation=t, acc_zero=z[t], acc_normalized=nz[t], acc_L0_zero=z["orig"],
                                 recovery=(nz[t] - z[t]) / gap if gap > 0 else np.nan))
    save("normalization", pd.DataFrame(rows))

# 8. mixed-effects logistic regression: correct ~ level x log2(size), random intercept per source item
try:
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    lines = []
    for c in [c0]:
        d = p[(p.condition == c)].copy()
        if d.model.nunique() < 2:
            continue
        d["lsize"] = np.log2(d.model.map(size).astype(float))
        d["lsize"] -= d.lsize.mean()
        md_ = BinomialBayesMixedGLM.from_formula("correct ~ C(level, Treatment('L0')) * lsize", {"item": "0 + C(base_id)"}, d)
        fit = md_.fit_vb()
        lines.append(f"## condition = {c}\n\n```\n{fit.summary()}\n```\n")
    if lines:
        open(f"{R}/tables/mixed_effects.md", "w").write("\n".join(lines))
except Exception as e:  # keep the rest of the analysis usable if the model fails to converge
    open(f"{R}/tables/mixed_effects.md", "w").write(f"mixed-effects fit failed: {e}\n")

# 9. memorization probe
mem_files = sorted(glob.glob(f"{R}/memorization/*.jsonl"))
if mem_files:
    mm = pd.concat([pd.read_json(f, lines=True) for f in mem_files])
    rows = []
    for m, d in mm.groupby("model"):
        pub, ctl = d[d.kind == "public_L0"].set_index("base_id"), d[d.kind == "reframe_control"].set_index("base_id")
        ids = pub.index.intersection(ctl.index)
        st = wilcoxon(pub.loc[ids, "min_k"], ctl.loc[ids, "min_k"]) if len(ids) > 5 else None
        rows.append(dict(model=m, items=len(ids), exact_public=pub.loc[ids, "exact"].mean(), exact_control=ctl.loc[ids, "exact"].mean(),
                         rougeL_public=pub.loc[ids, "rougeL"].mean(), rougeL_control=ctl.loc[ids, "rougeL"].mean(),
                         min_k_public=pub.loc[ids, "min_k"].mean(), min_k_control=ctl.loc[ids, "min_k"].mean(),
                         p_wilcoxon_min_k=st.pvalue if st else np.nan))
    save("memorization", pd.DataFrame(rows))

# 10. compounding: is a combined version worse than its pieces' damages added up?
# Every combined version t = (a + b) is tested against its two pieces, which exist on the same items:
#     extra = drop(t) - [drop(a) + drop(b)]      e.g. L2 slang+reframe vs slang and reframe,
#                                                     L3 (L2 + frag) vs L2 and frag.
# >0 compounds (worse together), <0 overlaps (they hurt the same thing), CI spans 0 -> adds up.
rows, TESTS = [], []
_fn = lambda X: (X[:, 0] - X[:, 3]).mean() - (X[:, 0] - X[:, 1]).mean() - (X[:, 0] - X[:, 2]).mean()
_parts = lambda X: ((X[:, 0] - X[:, 1]).mean() + (X[:, 0] - X[:, 2]).mean(), (X[:, 0] - X[:, 3]).mean())
for t in [x for x in ORDER if "+" in x]:
    a_, b_ = "+".join(t.split("+")[:-1]), t.split("+")[-1]
    if a_ in ORDER and b_ in ORDER:
        first = data.short(a_) if "+" in a_ else data.PRETTY.get(a_, a_)
        TESTS.append((f"{first} + {data.PRETTY.get(b_, b_)} -> {data.short(t)}", ["orig", a_, b_, t], _fn, _parts))
for (m, c), d in p.groupby(["model", "condition"]):
    for val, unit in [("correct", "accuracy"), ("margin", "confidence (log-odds)")]:
        piv = d.pivot_table(index="base_id", columns="transformations", values=val)
        for name, need, fn, parts in TESTS:
            if not all(x in piv for x in need):
                continue
            M = piv[need].dropna().values
            est = fn(M); lo, hi = boot_rows(M, fn)
            exp_, obs = parts(M)
            scale = 100 if val == "correct" else 1
            rows.append(dict(model=m, condition=c, measure=unit, test=name, items=len(M),
                             expected_if_independent=scale * exp_, observed=scale * obs, extra=scale * est,
                             ci_lo=scale * lo, ci_hi=scale * hi,
                             verdict="no drop to combine" if val == "correct" and max(abs(exp_), abs(obs)) < 0.005 else
                             "compounds" if lo > 0 else "overlaps" if hi < 0 else "adds up"))
if rows:
    save("compounding", pd.DataFrame(rows))

# 11. do the SAME items break under every transformation? (item-level correlation of confidence drops)
rows, rank_rows, CORR = [], {}, {}
for m in models:
    d = p[(p.model == m) & (p.condition == c0)]
    piv = d.pivot_table(index="base_id", columns="transformations", values="margin")
    T = [t for t in ORDER[1:] if t in piv]
    drop = piv[T].rsub(piv["orig"], axis=0)  # confidence lost per item
    C = drop.corr(method="spearman")
    CORR[m] = C
    off = C.values[~np.eye(len(T), dtype=bool)]
    for a_ in T:
        for b_ in T:
            if a_ < b_:
                rows.append(dict(model=m, condition=c0, transformation_a=a_, transformation_b=b_, spearman=C.loc[a_, b_]))
    rows.append(dict(model=m, condition=c0, transformation_a="ALL", transformation_b="mean of pairs", spearman=np.nanmean(off)))
    rank_rows[m] = drop.mean()
if rows:
    save("same_items_break", pd.DataFrame(rows))
if len(rank_rows) >= 2:  # Kendall's W: do all model sizes rank the transformations from hardest to easiest the same way?
    RK = pd.DataFrame(rank_rows).T.dropna(axis=1)
    ranks = RK.rank(axis=1).values
    k_, n_ = ranks.shape
    S = ((ranks.sum(0) - ranks.sum(0).mean()) ** 2).sum()
    W = 12 * S / (k_ ** 2 * (n_ ** 3 - n_))
    hard = RK.mean().sort_values(ascending=False)
    save("difficulty_ranking", pd.DataFrame(dict(transformation=hard.index, mean_confidence_drop=hard.values,
                                                 kendalls_W_all_models=W)))

# 12. is the damage explained by lost meaning? correlate each rewrite's confidence drop with how much it changed
meas = [c for c in ["sem_sim", "content_retention", "nli_fwd_entail", "word_overlap", "len_ratio"] if c in V.columns]
if meas:
    from scipy.stats import spearmanr
    rows = []
    d = p[p.condition == c0].merge(V[["variant_id"] + meas], on="variant_id", how="left")
    base = d[d.transformations == "orig"].set_index(["model", "base_id"]).margin
    d = d[d.transformations != "orig"].copy()
    d["conf_drop"] = d.set_index(["model", "base_id"]).index.map(base) - d.margin
    for m, dm in d.groupby("model"):
        for col in meas:
            s = dm[["conf_drop", col]].dropna()
            if len(s) > 10 and s[col].nunique() > 1:
                r, pv = spearmanr(s.conf_drop, s[col])
                rows.append(dict(model=m, condition=c0, meaning_measure=col, n=len(s), spearman=r, p=pv,
                                 reading="drop tracks meaning change" if pv < 0.05 and abs(r) >= 0.3 else
                                 "weak link" if pv < 0.05 else "no link (drop is about style)"))
    save("meaning_loss_check", pd.DataFrame(rows))

# 13. answer bias and over-confidence per version
rows = []
for (m, c, t), d in p.groupby(["model", "condition", "transformations"]):
    conf = np.maximum(d.p_yes, 1 - d.p_yes)
    bins = np.clip(((conf - 0.5) / 0.1).astype(int), 0, 4)
    ece = sum(abs(d.correct[bins == b].mean() - conf[bins == b].mean()) * (bins == b).sum() for b in range(5) if (bins == b).any()) / len(d)
    rows.append(dict(model=m, condition=c, transformation=t, mean_p_yes=d.p_yes.mean(), said_yes=(d.pred == "Yes").mean(),
                     calibration_error=ece, confident_but_wrong=((conf > 0.8) & (d.correct == 0)).mean()))
B = pd.DataFrame(rows)
B["yes_shift_vs_L0"] = B.mean_p_yes - B.groupby(["model", "condition"]).apply(
    lambda g: g.set_index("transformation").mean_p_yes.get("orig", np.nan)).reindex(
    pd.MultiIndex.from_frame(B[["model", "condition"]])).values
save("bias_calibration", B)

# 14. can a model LEARN the informal style from a few examples in the prompt?
# The model's weights never change between questions, so it cannot learn from one row to the next on its own.
# Instead we show it k worked examples written in the SAME style as the question (k = 0, 1, 3, 5):
# clean examples before clean questions, L3 examples before L3 questions. If the gap between clean and
# informal shrinks as k grows, the model is picking up the style from the examples (in-context learning).
LEARN = {c0: 0, **{c: cc["shots"] for c, cc in cfg["conditions"].items()
                   if cc.get("shots") and cc.get("exemplar_level") == "matched" and c in set(p.condition)}}
if len(LEARN) >= 2:
    rows, gaps = [], []
    kmax_c = max(LEARN, key=LEARN.get)
    for m in models:
        for c, k in sorted(LEARN.items(), key=lambda x: x[1]):
            d = p[(p.model == m) & (p.condition == c)]
            a0, at = d[d.transformations == "orig"].correct.mean(), d[d.transformations == TOP].correct.mean()
            rows.append(dict(model=m, condition=c, examples=k, acc_L0=a0, acc_top=at, gap_points=100 * (a0 - at),
                             conf_L0=d[d.transformations == "orig"].p_gold.mean(), conf_top=d[d.transformations == TOP].p_gold.mean()))
        # did the gap shrink from 0 examples to the most examples? paired on items, bootstrap CI
        d = p[(p.model == m) & p.condition.isin([c0, kmax_c]) & p.transformations.isin(["orig", TOP])]
        piv = d.pivot_table(index="base_id", columns=["condition", "transformations"], values="correct")
        cols = [(c0, "orig"), (c0, TOP), (kmax_c, "orig"), (kmax_c, TOP)]
        if all(x in piv.columns for x in cols):
            M = piv[cols].dropna().values
            f = lambda X: 100 * ((X[:, 0] - X[:, 1]).mean() - (X[:, 2] - X[:, 3]).mean())
            est = f(M); lo, hi = boot_rows(M, f)
            gaps.append(dict(model=m, examples=LEARN[kmax_c], gap_shrink_points=est, ci_lo=lo, ci_hi=hi,
                             top_gain_points=100 * (M[:, 3].mean() - M[:, 1].mean()),
                             verdict="learns the style from examples" if lo > 0 else "gap grows" if hi < 0 else "no clear learning"))
    save("learning_curve", pd.DataFrame(rows))
    if gaps:
        save("learning_test", pd.DataFrame(gaps))

# 15. prompt sensitivity: same task, 3 wordings of the question. Shows the natural fluctuation of results,
# and whether the L0 -> L3 drop survives a different phrasing (so it is not an artefact of one prompt).
TPL = [c0] + [c for c, cc in cfg["conditions"].items() if not cc.get("shots") and cc.get("template") and c in set(p.condition)]
if len(TPL) >= 2:
    rows = []
    for m in models:
        for t in ORDER:
            accs = {c: A[(A.model == m) & (A.condition == c) & (A.transformation == t)].acc for c in TPL}
            accs = {c: float(x.iloc[0]) for c, x in accs.items() if len(x)}
            if accs:
                rows.append(dict(model=m, transformation=t, **{f"acc_{c}": a for c, a in accs.items()}, mean=np.mean(list(accs.values())),
                                 low=min(accs.values()), high=max(accs.values()), spread_points=100 * (max(accs.values()) - min(accs.values()))))
    PS = pd.DataFrame(rows)
    save("prompt_sensitivity", PS)
    Pm = out["pdr_mcnemar"]
    rows = []
    for m in models:
        d = Pm[(Pm.model == m) & Pm.condition.isin(TPL) & (Pm.transformation == TOP)]
        if len(d):
            rows.append(dict(model=m, wordings=len(d), drop_min=d.drop_points.min(), drop_max=d.drop_points.max(),
                             hurt_in=int((d.verdict == "hurt").sum()),
                             verdict=("drop holds in every wording" if (d.verdict == "hurt").all() else
                                      "no drop in any wording" if d.verdict.str.startswith("unaffected").all() else "depends on wording")))
    save("prompt_sensitivity_drop", pd.DataFrame(rows))

# figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
pal = ["#9ecae1", "#4292c6", "#2171b5", "#08306b", "#6a51a3", "#cb181d"]
lv = ["orig"] + [t for t in ORDER if "+" in t]          # L0 -> L2 -> L3
for c in [c0]:
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, m in enumerate(models):
        s = A[(A.model == m) & (A.condition == c)].set_index("transformation")
        s = s.reindex([x for x in lv if x in s.index])
        ax.errorbar(range(len(s)), s.acc, yerr=[s.acc - s.ci_lo, s.ci_hi - s.acc], marker="o", capsize=3, color=pal[i % 6], label=m)
        if "prompt_sensitivity" in out:  # shaded band = lowest..highest accuracy across the 3 question wordings
            ps = out["prompt_sensitivity"].query("model == @m").set_index("transformation").reindex(s.index)
            ax.fill_between(range(len(s)), ps.low, ps.high, color=pal[i % 6], alpha=0.15, lw=0)
    ax.axhline(0.5, ls=":", color="grey", lw=1); ax.text(0.02, 0.51, "chance", color="grey", fontsize=8)
    ax.set_xticks(range(len(lv))); ax.set_xticklabels(["L0"] + [data.short(t) for t in lv[1:]]); ax.set_ylabel("accuracy"); ax.set_ylim(0.4, 1.0)
    ax.set_title("Accuracy along the ladder" + (" (band = 3 question wordings)" if "prompt_sensitivity" in out else ""), fontsize=10)
    ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(f"{R}/figures/ladder_{c}.png", dpi=200); plt.close(fig)
if A.auc.notna().any():  # same ladder plot, bias-free skill
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, m in enumerate(models):
        s = A[(A.model == m) & (A.condition == c0)].set_index("transformation").reindex([x for x in ORDER])
        ax.errorbar(range(len(s)), s.auc, yerr=[s.auc - s.auc_lo, s.auc_hi - s.auc], marker="o", capsize=3, color=pal[i % 6], label=m)
    ax.axhline(0.5, ls=":", color="grey", lw=1); ax.text(0.02, 0.51, "guessing", color="grey", fontsize=8)
    ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(["L0"] + [data.short(t) for t in ORDER[1:]], fontsize=8)
    ax.set_ylabel("AUC (bias-free skill)"); ax.set_ylim(0.4, 1.0)
    ax.set_title("Skill along the ladder, ignoring Yes/No bias", fontsize=10); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{R}/figures/ladder_auc.png", dpi=200); plt.close(fig)
P = out["pdr_mcnemar"]
for c in [c0]:
    h = P[P.condition == c].pivot(index="model", columns="transformation", values="PDR").reindex(models)
    h = h[[t for t in ORDER[1:] if t in h]]
    sig = P[P.condition == c].pivot(index="model", columns="transformation", values="significant").reindex(models)[h.columns]
    fig, ax = plt.subplots(figsize=(7.2, 1.6 + 0.5 * len(models)))
    lim = max(0.05, np.nanmax(np.abs(h.values.astype(float))))
    im = ax.imshow(h.values.astype(float), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            val = h.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.2f}{'*' if sig.values[i, j] else ''}", ha="center", va="center", fontsize=7,
                        color="white" if abs(val) > 0.6 * lim else "black")
    ax.set_xticks(range(h.shape[1])); ax.set_xticklabels([LABEL[t] for t in h.columns], rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(h.shape[0])); ax.set_yticklabels(h.index, fontsize=7)
    ax.set_title(f"Performance Drop Rate vs L0 ({c}); * Holm p<.05", fontsize=9); fig.colorbar(im, fraction=0.03)
    fig.tight_layout(); fig.savefig(f"{R}/figures/pdr_{c}.png", dpi=200); plt.close(fig)

# does a bigger model fix it? accuracy vs size, one line per ladder level
if len(models) >= 2:
    lv2 = [(t, LABEL[t]) for t in ORDER if t in ("orig", "slang") or "+" in t][:5]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for i, (t, lab) in enumerate(lv2):
        s = A[(A.condition == c0) & (A.transformation == t)].set_index("model").reindex(models)
        ax.plot([size[m] for m in models], s.acc, marker="o", label=lab, lw=2.4 if t == "orig" else 1.4,
                color=["#222222", "#e6550d", "#31a354", "#3182bd", "#cb181d"][i])
    ax.set_xscale("log"); ax.set_xticks([size[m] for m in models]); ax.set_xticklabels([f"{size[m]:g}B" for m in models], fontsize=8)
    ax.minorticks_off(); ax.axhline(0.5, ls=":", color="grey", lw=1)
    ax.set_xlabel("model size (billions of parameters)"); ax.set_ylabel("accuracy")
    ax.set_title("Does a bigger model close the gap?", fontsize=10); ax.legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(f"{R}/figures/scale.png", dpi=200); plt.close(fig)
if "compounding" in out:
    cp = out["compounding"]; cp = cp[(cp.condition == c0) & (cp.measure == "accuracy")]
    if len(cp):
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        tests = list(dict.fromkeys(cp.test)); w_ = 0.8 / len(tests)
        for j, tname in enumerate(tests):
            s = cp[cp.test == tname].set_index("model").reindex(models)
            x = np.arange(len(models)) + j * w_
            ax.bar(x, s.extra, w_, yerr=[s.extra - s.ci_lo, s.ci_hi - s.extra], capsize=3, label=tname, color=pal[(1 + 3 * j) % 6])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(np.arange(len(models)) + w_ * (len(tests) - 1) / 2); ax.set_xticklabels(models, fontsize=7)
        ax.set_ylabel("extra drop beyond the sum\n(accuracy points)", fontsize=8)
        ax.set_title("Do informal changes compound? (above 0 = worse together)", fontsize=9); ax.legend(fontsize=7, frameon=False)
        fig.tight_layout(); fig.savefig(f"{R}/figures/compounding.png", dpi=200); plt.close(fig)
if "learning_curve" in out:
    lc = out["learning_curve"]
    fig, axs = plt.subplots(1, len(models), figsize=(2.3 * len(models) + 0.6, 2.8), sharey=True, squeeze=False)
    for ax, m in zip(axs[0], models):
        s_ = lc[lc.model == m].sort_values("examples")
        ax.plot(s_.examples, s_.acc_L0, marker="o", color="#222222", lw=2, label="original (L0)")
        ax.plot(s_.examples, s_.acc_top, marker="o", color="#cb181d", lw=2, label=f"most informal ({data.short(TOP)})")
        ax.fill_between(s_.examples, s_.acc_top, s_.acc_L0, color="#cb181d", alpha=0.08)
        ax.set_xticks(sorted(s_.examples.unique())); ax.set_title(m, fontsize=8); ax.set_xlabel("examples shown", fontsize=7)
        ax.axhline(0.5, ls=":", color="grey", lw=1)
    axs[0][0].set_ylabel("accuracy"); axs[0][0].legend(fontsize=6, frameon=False)
    fig.suptitle("Can the model learn the informal style from a few examples? (shaded = gap)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{R}/figures/learning_curve.png", dpi=200); plt.close(fig)
if CORR:
    fig, axs = plt.subplots(1, len(CORR), figsize=(2.6 * len(CORR) + 0.6, 2.9), squeeze=False)
    for ax, (m, C) in zip(axs[0], CORR.items()):
        ax.imshow(C.values, cmap="Purples", vmin=0, vmax=1)
        ax.set_xticks(range(len(C))); ax.set_xticklabels([data.short(t) for t in C.columns], rotation=90, fontsize=6)
        ax.set_yticks(range(len(C))); ax.set_yticklabels([data.short(t) for t in C.index], fontsize=6)
        for i in range(len(C)):
            for j in range(len(C)):
                ax.text(j, i, f"{C.values[i, j]:.1f}", ha="center", va="center", fontsize=5,
                        color="white" if C.values[i, j] > 0.6 else "black")
        ax.set_title(m, fontsize=8)
    fig.suptitle("Do the same items break? (correlation of confidence loss)", fontsize=9)
    fig.tight_layout(); fig.savefig(f"{R}/figures/same_items_break.png", dpi=200); plt.close(fig)

# plain-English summary: one paragraph per model, readable without any statistics background
P = out["pdr_mcnemar"]
plain = ["# DRIFT results in plain English\n",
         f"Each model read the same {p[p.condition == c0].base_id.nunique()} test conversations, once in the original wording and once in "
         "each informal rewrite, and had to say whether the reply meant Yes or No. Same meaning, different style.\n"]
for m in models:
    a = A[(A.model == m) & (A.condition == c0)].set_index("transformation")
    pr = P[(P.model == m) & (P.condition == c0)].set_index("transformation")
    if "orig" not in a.index or TOP not in pr.index:
        continue
    worst = pr.drop_points.idxmax()
    cf = out["confidence"]; cf = cf[(cf.model == m) & (cf.condition == c0)].set_index("transformation")
    s = (f"**{m}** got {a.acc['orig']:.0%} right on the original replies and {a.acc[TOP]:.0%} on the most informal "
         f"version (L3), {'a loss' if pr.drop_points[TOP] >= 0 else 'a gain'} of {abs(pr.drop_points[TOP]):.1f} points -> {pr.verdict[TOP]}. "
         f"Its biggest single hit was {LABEL[worst]} ({pr.drop_points[worst]:.1f} points).")
    if a.acc["orig"] >= 0.97 and TOP in cf.index:
        s += (f" It is near 100% on originals, so accuracy cannot fall much further; instead its confidence in the right answer fell by "
              f"{cf.confidence_drop[TOP]:.2f} (probability) on L3 items it still answered correctly.")
    if "auc" in a and not np.isnan(a.auc["orig"]):
        s += (f" Bias-free skill (AUC, 0.5 = guessing, 1 = perfect): {a.auc['orig']:.2f} on originals vs {a.auc[TOP]:.2f} on "
              f"{data.short(TOP)}" + (f"; it said Yes {a.pred_yes_rate['orig']:.0%} of the time, so accuracy alone hides its skill."
                                      if a.pred_yes_rate["orig"] > 0.8 or a.pred_yes_rate["orig"] < 0.2 else "."))
    plain.append(s + "\n")
if "compounding" in out:
    cp = out["compounding"]; cp = cp[(cp.condition == c0) & (cp.measure == "accuracy")]
    plain.append("Do the changes pile up? (each piece's drop added together vs the real drop of the combination)\n")
    for r in cp.itertuples():
        plain.append(f"- {r.model}, {r.test}: the pieces predict a {r.expected_if_independent:.1f}-point drop; "
                     f"together it was {r.observed:.1f} -> **{r.verdict}**.")
    plain.append("")
if "learning_test" in out:
    plain.append("Can models learn the informal style from examples in the prompt?\n")
    for r in out["learning_test"].itertuples():
        g0 = out["learning_curve"].query("model == @r.model and examples == 0").gap_points.iloc[0]
        plain.append(f"- {r.model}: gap between clean and {data.short(TOP)} was {g0:.1f} points with no examples and "
                     f"{g0 - r.gap_shrink_points:.1f} with {r.examples}; accuracy on {data.short(TOP)} changed by {r.top_gain_points:+.1f} points "
                     f"-> **{r.verdict}**.")
    plain.append("")
if "prompt_sensitivity_drop" in out:
    plain.append("Does the wording of OUR question matter? (same test, 3 different phrasings)\n")
    for r in out["prompt_sensitivity_drop"].itertuples():
        l0 = out["prompt_sensitivity"].query("model == @r.model and transformation == 'orig'").iloc[0]
        plain.append(f"- {r.model}: accuracy on originals ranged {l0.low:.0%}-{l0.high:.0%} across wordings; the drop to "
                     f"{data.short(TOP)} ranged {r.drop_min:.1f} to {r.drop_max:.1f} points -> **{r.verdict}**.")
    plain.append("")
if "difficulty_ranking" in out:
    dr = out["difficulty_ranking"]
    plain.append(f"Hardest to easiest (all sizes): {', '.join(LABEL[t] for t in dr.transformation)}. "
                 f"Kendall's W = {dr.kendalls_W_all_models.iloc[0]:.2f} (1 = every model size finds the same things hard, 0 = no agreement).\n")
if "memorization" in out:
    for r in out["memorization"].itertuples():
        familiar = r.p_wilcoxon_min_k < 0.05 and r.min_k_public > r.min_k_control
        plain.append(f"- {r.model}: completes public originals word-for-word {r.exact_public:.0%} of the time vs {r.exact_control:.0%} "
                     f"for reworded copies -> {'no verbatim memorization' if r.exact_public <= r.exact_control else 'some verbatim recall'}. "
                     f"Predictability (min-k score) {r.min_k_public:.2f} on originals vs {r.min_k_control:.2f} on reworded copies"
                     + (f" (p = {r.p_wilcoxon_min_k:.3f}): originals are more predictable, which can mean familiarity "
                        "OR simply that original sentences read more naturally than rewrites; not proof of memorization."
                        if familiar else " -> no sign of familiarity."))
open(f"{R}/plain_summary.md", "w").write("\n".join(plain))

HELP = {
    "accuracy": "Share of replies read correctly, per version, with 95% ranges. auc = bias-free skill (0.5 guessing, 1 perfect).",
    "pdr_mcnemar": "How much accuracy each rewrite costs vs the original (same items, paired). verdict: hurt / unaffected / unclear.",
    "consistency": "Does the model give the same answer to all versions of one item? robust_accuracy = right on every version.",
    "auc_drop": "Bias-free drop: AUC on originals minus AUC on the rewrite, same items, 95% range. 'hurt' = the whole range is above 0.",
    "flips": "Item by item: conditional retention (still right after rewrite), correct->wrong, wrong->correct, net change.",
    "confidence": "On items still answered correctly, how much the model's certainty dropped - damage hidden by accuracy.",
    "by_type": "Which kinds of indirect answer (excuse, habit, figurative...) suffer most at L3.",
    "normalization": "If the model first rewrites the reply formally, how much of the lost accuracy comes back.",
    "memorization": "Does the model know the public originals by heart? Compared with reworded copies it cannot have seen.",
    "compounding": "Are two informal changes worse together than the sum of each alone? compounds / adds up / overlaps.",
    "same_items_break": "Correlation of per-item confidence loss between rewrites: high = the same items are fragile everywhere.",
    "difficulty_ranking": "Rewrites from hardest to easiest; Kendall's W says whether all model sizes agree on that order.",
    "meaning_loss_check": "Does the damage follow how much the rewrite changed? 'no link' means the model reacts to style, not lost meaning.",
    "prompt_sensitivity": "Accuracy under 3 wordings of the question: the natural fluctuation of the results.",
    "prompt_sensitivity_drop": "Does the drop to the most informal version hold whatever wording we use?",
    "learning_curve": "Accuracy on clean vs most-informal answers after 0, 1, 3, 5 examples in the same style: does the gap close?",
    "learning_test": "Did the clean-vs-informal gap shrink from 0 examples to the most examples? (paired, 95% range)",
    "bias_calibration": "Does informal text push the model toward Yes or No, and is it confidently wrong (calibration error)?",
}
for name, df in out.items():
    md.append(f"## {name}\n\n_{HELP.get(name, '')}_\n\n" + df.round(3).to_markdown(index=False) + "\n")
open(f"{R}/summary.md", "w").write("\n".join(md))
print(f"wrote {len(out)} tables to {R}/tables, figures to {R}/figures, summary to {R}/summary.md")
