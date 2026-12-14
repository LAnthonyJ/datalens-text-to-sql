# What changes when an answer can be longer?

On 480 business questions, relaxing the cap to 512 tokens let raw Qwen solve **6 more** questions. The final model scored **85** at both caps. The two models still differed by 47 correct answers at 512 tokens. Shorter replies account for part of the observed gap. The original two training stages remain bundled in this comparison.

[Inspect the 17 changed JOIN outcomes](JOIN.md) · [Check the targeted training experiment](CONTROL.md) · [Compare six training schedules and check transfer](MIXED.md) · [Replay the mill example](example.py)

## Matched batches

Every row below uses batches of 16 with identical item order. For each task and checkpoint I generated a new answer at each cap. Same tokenizer, system message, examples, greedy decoding, repetition penalty of 1.08, five-gram repetition limit and 4,096-token input limit. All examples remain in the denominator.

| Suite | Token cap | Model | Execution pass | Hit cap | Invalid | Mean output tokens |
|---|---:|---|---:|---:|---:|---:|
| Business SQL | 128 | Raw | 32/480 (6.67%) | 100.0% | 85.4% | 128.0 |
| Business SQL | 128 | Final | 85/480 (17.71%) | 0.0% | 56.7% | 29.0 |
| Business SQL | 512 | Raw | 38/480 (7.92%) | 20.0% | 65.4% | 389.6 |
| Business SQL | 512 | Final | 85/480 (17.71%) | 0.0% | 56.7% | 29.0 |
| Spider dev | 128 | Raw | 51/1034 (4.93%) | 99.8% | 84.5% | 127.9 |
| Spider dev | 128 | Final | 208/1034 (20.12%) | 0.1% | 54.3% | 22.3 |
| Spider dev | 512 | Raw | 66/1034 (6.38%) | 11.6% | 72.1% | 333.2 |
| Spider dev | 512 | Final | 208/1034 (20.12%) | 0.1% | 54.3% | 22.7 |

I compared each short decoded answer against the beginning of its long counterpart. All **3,028 pairs** matched at the prefix. For the final model, 480/480 business answers and 1,033/1,034 Spider answers were identical in full. The [manifests](manifests.json) record prefix counts and an ordered digest of the saved answer files.

A capped response can include complete SQL followed by truncated prose. A syntactically valid query can target the wrong field. These rates overlap.

- **Business SQL** uses 80 databases with six questions each. Pass requires the same result as the reference query on three fixtures, preserving repeated rows. Invalid means there is no SELECT/WITH statement or the sandboxed query fails on a fixture, including the execution limit.
- **Spider dev** uses 1,034 questions over 20 databases and the pinned official test-suite evaluator. Invalid means no extracted SELECT/WITH or failure to compile the statement with SQLite's EXPLAIN QUERY PLAN on the original database. This diagnostic is separate from execution accuracy. A reusable Python event loop avoids repeatedly allocating Windows event loops. The upstream comparison logic and fixtures are unchanged.
- **Multi-table regression** persists. At 128 tokens the raw and final models pass 15 and 6 of the 80 business JOIN items. At 512 the counts are 18 and 6. The [case review](JOIN.md) documents the original comparison.

## Paired differences

Percentage points with descriptive 95% percentile intervals. I sampled whole databases 10,000 times with replacement using seed 35 and retained paired questions. These intervals condition on fixed weights, these tasks and one decoding run. Spider has only 20 clusters. The study was designed after observing earlier errors.

| Comparison | Business SQL | Spider dev |
|---|---:|---:|
| Raw · 512 minus 128 | +1.25 [-0.21, +2.92] | +1.45 [+0.74, +2.25] |
| Final · 512 minus 128 | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| Final minus raw · 128 | +11.04 [+8.12, +13.96] | +15.18 [+11.57, +19.24] |
| Final minus raw · 512 | +9.79 [+6.67, +12.92] | +13.73 [+10.02, +17.94] |

## Where the earlier numbers come from

The [original comparison](../domain/RESULTS.md) used batches of four and a 128-token cap. I replayed those saved answers against all fixtures and verified every pass flag. This recovered **29 → 88** on Business SQL and **53 → 208** on Spider dev. The 512-token run uses batches of 16. I therefore reran both models at 128 tokens with the same batch size as the long run. Some greedy outputs changed. The table above uses the matched runs for the length comparison.

[Original replay and long run](budgets.tsv) · [Fresh matched runs](matched.tsv) · [Run manifests](manifests.json) · [Original weight provenance](../domain/CHECKPOINTS.md)

## Verify the results

Run from the repository root with Python 3.11+. The first four commands use the standard library. The last needs NumPy. The TSV checks verify pairing and arithmetic. The JOIN and mill replays independently execute recorded queries.

```sh
python evaluation/extension/check.py
python evaluation/extension/example.py
python evaluation/extension/check_join.py
python -m unittest discover -s tests -p test_study.py
python evaluation/extension/paired.py
```

### Full model run

Follow [the original input preparation guide](../domain/README.md) to obtain the amended Business SQL inputs, Spider fixtures, official evaluator and original 128-token answer directories. Use the verified raw Qwen3.5-0.8B directory and final merged model.pt. Neither weight file is included here. The run used CUDA, PyTorch 2.7.1, Transformers 5.9.0 and bfloat16. The official evaluator requires sqlparse 0.5.3 and tqdm.

Use absolute paths for all environment variables. Set OUT to a new work directory and SOURCE to the prepared directory containing confirm-b.jsonl, spider.jsonl, the original answer folders and evaluator assets. Set BASE_DIR and LORA_PT as in the original guide. Use the recorded batch size for a direct comparison. Each inference receipt is resumable.

```sh
cd evaluation/extension
for pass in "" "--matched-short"; do
  python budgets.py --base "$BASE_DIR" --final "$LORA_PT" --source "$SOURCE" --work "$OUT" $pass
  python budgets.py --base "$BASE_DIR" --final "$LORA_PT" --source "$SOURCE" --work "$OUT" $pass --score-only
done
python receipt.py --source "$SOURCE" --work "$OUT" --out "$OUT/original.tsv"
python receipt.py --source "$SOURCE" --work "$OUT" --matched-short --out "$OUT/matched.tsv"
```

Do not mix output folders from different runs. Generated text and model artifacts stay local. The compact release provides each question ID, group, length, validity, cap flag and execution result. A new independent execution of every fresh answer requires regenerating it. The control-study predictions are included separately.
