# Can mixed training retain single-table skills?

I selected **25% JOIN** using the development set. On the held-out synthetic tasks its multi-table change was **+44.68 percentage points (95% interval +36.81 to +51.39)**. Its single-table change was **+37.50 percentage points (95% interval +32.41 to +42.59)**. The gain narrowed on less familiar questions. In a [separate single-seed check](#did-the-selection-transfer-to-the-earlier-benchmarks), the model recovered many business JOIN answers but lost more answers elsewhere. I kept the existing demo checkpoint.

![Execution accuracy by curriculum. The development winner is highlighted.](mixed/tradeoff.svg)

## Test results

Each cell reports the mean percentage across seeds and, after ±, the sample standard deviation in points. The frozen baseline has one deterministic run. Correctness requires matching every row, including duplicates, on all three fixtures. Validity requires a query to execute on all three.

| JOIN share of supervised tokens | Single table | Multi-table | Valid SQL |
|---|---:|---:|---:|
| Original final | 42.36% | 9.72% | 55.21% |
| Ordinary | 82.18% ± 0.80 | 0.46% ± 0.40 | 62.96% |
| 25% JOIN | 79.86% ± 0.69 | 54.40% ± 2.81 | 87.38% |
| 50% JOIN | 78.70% ± 0.80 | 47.22% ± 1.20 | 87.85% |
| 75% JOIN | 78.94% ± 1.75 | 45.83% ± 2.50 | 87.85% |
| JOIN only | 0.46% ± 0.80 | 52.55% ± 8.02 | 56.71% |
| 25% then 75% | 76.39% ± 1.39 | 51.16% ± 2.81 | 86.69% |

## What transferred?

Each column covers 96 test questions, half single-table and half multi-table. The first slice changes table names. The second rewrites familiar requests. The third combines SQL operations in ways absent from the small continuation pool. These are distinct question families, so differences between columns do not isolate wording alone.

| Training | New schema names | Rewritten requests | New combinations |
|---|---:|---:|---:|
| Original final | 29.17% | 32.29% | 16.67% |
| Ordinary | 50.00% ± 0.00 | 48.26% ± 1.20 | 25.69% ± 0.60 |
| 25% JOIN | 97.92% ± 0.00 | 59.72% ± 0.60 | 43.75% ± 2.76 |
| 50% JOIN | 97.57% ± 0.60 | 60.42% ± 2.76 | 30.90% ± 3.94 |
| 75% JOIN | 97.57% ± 0.60 | 59.38% ± 2.08 | 30.21% ± 1.04 |
| JOIN only | 48.61% ± 1.20 | 19.79% ± 6.83 | 11.11% ± 6.28 |
| 25% then 75% | 97.57% ± 0.60 | 54.86% ± 3.35 | 38.89% ± 4.21 |

## What changed in training?

In the [previous experiment](CONTROL.md), matching 160 examples per arm still left 2,016 ordinary versus 4,396 JOIN target tokens per epoch. Here all six continuations start from the same verified final weights, with 40 updates and 10,240 supervised tokens (SQL and EOS only). The percentages refer to target tokens. The ramp uses 25% for 20 steps and 75% for the next 20. It uses exactly the same multiset of examples as the fixed 50% run for each seed. I normalize each update by its number of supervised tokens.

The example count, number of repeats and input tokens vary. These controls equalize the response budget and update count, with no claim of equal computation.

| Training | Examples per run | Unique examples | Input tokens |
|---|---:|---:|---:|
| Ordinary | 810–812 | 160 | 93,883–94,084 |
| 25% JOIN | 700–704 | 235–239 | 81,649–82,144 |
| 50% JOIN | 589–593 | 304–305 | 69,253–69,722 |
| 75% JOIN | 483–486 | 293–297 | 57,510–57,850 |
| JOIN only | 371–372 | 160 | 45,080–45,202 |
| 25% then 75% | 589–593 | 304–305 | 69,253–69,722 |

I used LoRA rank 8, alpha 16, AdamW at 0.00015 and seeds 35, 137, 811. I trained on 40 synthetic schema pairs. There are 12 new development pairs (144 questions) and 24 further test pairs (288 questions). No original business, Spider or prior 96-item test cases are used to select the winner. This protocol excludes prior benchmarks from the new scores.

## Development decision

A candidate qualifies if single-table accuracy is within five percentage points of the baseline or better. I then maximize multi-table accuracy, break ties on single-table accuracy and finally use the order shown below. If no arm qualifies, I retain the baseline. The selection file is written before test generation.

| Training | Single table | Multi-table |
|---|---:|---:|
| Original final | 30/72 | 8/72 |
| Ordinary | 180/216 | 0/216 |
| 25% JOIN | 173/216 | 120/216 |
| 50% JOIN | 171/216 | 106/216 |
| 75% JOIN | 175/216 | 105/216 |
| JOIN only | 1/216 | 116/216 |
| 25% then 75% | 171/216 | 111/216 |

I report paired percentile intervals from 10,000 draws of 24 test databases with replacement (seed 35), averaging the three training runs for each question before sampling. The intervals condition on the task generator and training runs. Underlying schema shapes repeat and several queries use deliberately simple synthetic values.

### Recovered query · beekeeper-match

Write a single SQLite SELECT query. Schema: beekeeper(id INTEGER PRIMARY KEY, name TEXT); hive(entry_id INTEGER, beekeeper_ref INTEGER, cost INTEGER). Give the beekeeper name and hive cost for every matching hive row, retaining repeated rows. The declared relationship is hive.beekeeper_ref to beekeeper.id.

Original final checkpoint

```sql
SELECT name, cost FROM hive WHERE beekeeper_ref=beekeeper.id;
```

Selected continuation, seed 35

```sql
SELECT p.name, c.cost FROM beekeeper p JOIN hive c ON p.id = c.beekeeper_ref;
```

### Regression · beekeeper-nonnull

Write a single SQLite SELECT query. Schema: beekeeper(id INTEGER PRIMARY KEY, name TEXT); hive(entry_id INTEGER, beekeeper_ref INTEGER, cost INTEGER). Return pairs of beekeeper name and hive cost for linked records. Omit missing cost values only. The declared relationship is hive.beekeeper_ref to beekeeper.id.

Original final checkpoint

```sql
SELECT p.name, c.cost FROM beekeeper p JOIN hive c ON c.beekeeper_ref=p.id WHERE c.cost IS NOT NULL;
```

Selected continuation, seed 35

```sql
SELECT p.name, c.cost FROM beekeeper p JOIN hive c ON p.id = c.beekeeper_ref;
```

## Did the selection transfer to the earlier benchmarks?

After freezing the choice on the new development set, I ran a separate regression check with **seed 35**. This seed was fixed before collecting regression answers. The two historical suites use the same 128-token cap and batches of 16 as the matched final baseline. The older synthetic comparison uses batches of eight. The selected adapter was applied in floating point to the original projections. This diagnostic does not determine selection.

| Earlier evaluation | Questions | Original final | Selected continuation |
|---|---:|---:|---:|
| Prior synthetic tasks | 96 | 22 | 94 |
| Business SQL | 480 | 85 | 79 |
| Spider dev | 1,034 | 208 | 186 |

The new adapter fixed 48 business answers and broke 54. On Spider it fixed 56 and broke 78. Breaking down the six business tasks explains why a large gain in the JOIN row did not raise the overall score. The largest losses came from filtering rows and applying date conditions.

| Business task (80 questions each) | Original final | Selected continuation | Newly correct | Newly wrong |
|---|---:|---:|---:|---:|
| Filter rows | 44 | 23 | 5 | 26 |
| Count distinct values | 6 | 1 | 0 | 5 |
| Aggregate | 3 | 0 | 0 | 3 |
| JOIN | 6 | 33 | 29 | 2 |
| Date conditions | 26 | 14 | 6 | 18 |
| Include groups with zero matches | 0 | 8 | 8 | 0 |

The nearly perfect result on the older synthetic tasks is consistent with reuse of familiar query patterns. The broader tests show the risk of selecting a general assistant on synthetic questions alone. To evaluate a replacement I would include varied filtering and date tasks in a fresh development set and reserve unseen databases for confirmation.

[Paired outcomes](mixed/regression.tsv) · [Model and script digests](mixed/regression.json)

These scores condition on one training seed and previously inspected benchmarks. The released flags allow a paired recount. The original synthetic baseline is executable, and the business and Spider baseline columns are checked against the matched study. Regenerating private prediction files requires local weights. The one-seed diagnostic is separate from the primary three-seed test.

## Reproduce

[Inputs and software](mixed/design.json) · [Selection](mixed/selection.json) · [All per-seed counts and intervals](mixed/summary.json) · [Recorded answers and training schedules](mixed/)

Use Python 3.11 with the [replay requirements](../../requirements-replay.txt) to recompute development selection and all test results. The script checks training budgets, input digests, output IDs, reference SQL and the paired intervals.

```sh
python evaluation/extension/review_mix.py
python evaluation/extension/check_regression.py
```

For training, install the [GPU dependencies](requirements-gpu.txt), use the local tokenizer and verified final checkpoint described in the [model card](../../MODEL_CARD.md), and supply a **new** work directory. The commands below run each continuation once per seed. After an interruption, reuse the same directory only with unchanged code and inputs.

```sh
python evaluation/extension/mix_data.py
python evaluation/extension/mixed.py --base "$BASE_DIR" --final "$LORA_PT" --work runs/mixed
python evaluation/extension/review_mix.py runs/mixed --export
```

To repeat the regression diagnostic, set SOURCE to the original inputs used for the [matched study](README.md#full-model-run). Use the same working directory for generation and scoring. The scoring command invokes the pinned Spider evaluator and the three-fixture business evaluator.

```sh
python evaluation/extension/regression.py --base "$BASE_DIR" --final "$LORA_PT" --source "$SOURCE" --mixed runs/mixed --out runs/regression
python evaluation/extension/regression.py --base "$BASE_DIR" --final "$LORA_PT" --source "$SOURCE" --mixed runs/mixed --out runs/regression --score-only
```
