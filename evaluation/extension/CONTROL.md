# What does a JOIN-only curriculum teach?

I continued training the same DataLens checkpoint twice, once with ordinary single-table SQL and once with multi-table SQL. Both continuations became highly specialized. I kept the original final checkpoint for the general-purpose demo.

## What changed on new schema names?

| System | Match | Anti-join | Keep zero | Exclude NULL | Multi-table total | Single-table controls |
|---|---:|---:|---:|---:|---:|---:|
| Final checkpoint | 2 | 0 | 0 | 0 | 2 / 64 | 20 / 32 |
| + ordinary SQL | 0 | 0 | 0 | 0 | 0 / 64 | **32 / 32** |
| + JOIN-aware SQL | 16 | 16 | 14 | 16 | **62 / 64** | 2 / 32 |

Every task family has 16 examples, one per test schema. The two control families are filtering and counting non-null values. Each answer must match the reference rows on **three** fixtures, including duplicate rows. The JOIN arm gained 60 multi-table answers over the original checkpoint without losing one in those families. On the single-table controls it lost 18 net correct answers.

## A regression you can inspect

The question asks for batch entry IDs where cost is at least five. The final model and ordinary continuation both wrote a valid query.

```sql
SELECT entry_id FROM batch WHERE cost >= 5;
```

The JOIN-aware continuation switched to the parent table and used an alias absent from the query.

```sql
SELECT p.name FROM bakery p WHERE c.cost >= 5;
```

Compare `bakery-filter` in the [original predictions](join/final.jsonl), [ordinary continuation](join/ordinary.jsonl) and [JOIN continuation](join/join.jsonl).

## Controls and limits

- **Training.** Forty synthetic table pairs × four examples per curriculum, 160 examples per arm. Both use the same 40 schemas and step order. Ordinary SQL covers filters, counts, groups and distinct values. The JOIN arm covers paired projections, nonexistence, retaining groups with zero matches, and NULL filtering. Answer lengths differ. Matching the number of examples and updates does not equalize supervised tokens.
- **Adaptation.** Both start from the verified two-stage checkpoint. A rank-8 LoRA update with scale 16/8 targets q, v and fused qkv projections. Each arm starts from identical adapter parameters. Seed 35, AdamW at 0.00015, two examples per microbatch, four accumulation steps, 20 updates per epoch and two epochs. Only SQL response tokens and EOS contribute to the loss.
- **Selection.** Eight separate development schemas supply 48 cases. I selected the lower mean per-example response loss within each arm. Both chose epoch 2. This loss criterion weights four multi-table and two single-table families. [Frozen design](join/design.json) · [Selection record](join/selection.json)
- **Test.** Sixteen further table pairs supply 96 prompts. I locked both selections before generating any test answers. All three arms use the same eight-prompt batches and 128-token greedy generation. The fixtures include unmatched keys, duplicate values, NULLs and unassigned rows. The original 480 business items and Spider dev questions are excluded from this continuation experiment.
- **Interpretation.** Table names change across splits, while task wording, column conventions and example structure repeat. One seed and one synthetic test do not establish transfer to real business databases. These results should not be pooled with Spider scores or used to claim that the original JOIN regression is solved.

## Reproduce

From the project root, run `python evaluation/extension/check_join.py`. The checker regenerates every schema, verifies input digests and development selection, and executes all 288 saved answers. It needs only Python 3.11 or later. No model or external service is required.

To refit both adapters, use the same Qwen directory and final weights as the [budget comparison](README.md). The experiment ran on a 6 GB laptop GPU. Keep a fresh work directory for each run.

```sh
python evaluation/extension/join_data.py
python evaluation/extension/join_study.py --base "$BASE_DIR" --final "$LORA_PT" --work work/join
python evaluation/extension/check_join.py work/join
```

[Data and reference calculations](join_data.py) · [Training and inference](join_study.py) · [Replay](check_join.py)
