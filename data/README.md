# Data

`items.csv` has one row per question: its id, source, gold label and type of implied meaning.
`variants.csv` has one row per wording: its id, level, transformation, length and word overlap.

**The text is not included.** The rewrites belong to the whole team, so they are left out. Predictions join to these files by `variant_id` and `base_id`.

To run the models yourself you need a CSV with one row per question and these columns:

`base_id, source, question, gold_label, implicature_type, L0 original, L1 slang, L1 frag, L1 reframe, L1 depunct, L2 slang+reframe, L3 slang+reframe+frag`

```bash
python prepare_data.py your_ladder.csv --out my_data
```

Then point `originals` and `versions` in `config.yaml` at `my_data/originals.csv` and `my_data/versions.csv`.

Sources: Circa by Annie Louis, Dan Roth and Filip Radlinski (Google), and LUDWIG by Laura Ruis and co-authors. Both are released under Creative Commons Attribution 4.0.
