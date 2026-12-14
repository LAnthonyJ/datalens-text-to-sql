# DataLens Text-to-SQL

I built a bilingual assistant for small teams that need help with data analysis. The execution study asks a narrower question. Can a person describe a task in English and get the right rows from SQLite?

## Model and data

I ranked 11,707 conversations, selected 2,000 training examples and 500 validation cases, and built a Gradio demo. The English SQL evaluation uses a later Qwen3.5-0.8B checkpoint that combines English adaptation with a 600-example training stage. The observed differences cover both stages. See the [weight record](evaluation/domain/CHECKPOINTS.md).

| Evidence | What it measures |
|---|---|
| [Original benchmark](evaluation/domain/RESULTS.md) | Batch size four, including a separate 100-question length diagnostic |
| [Matched length study](evaluation/extension/README.md) | 480 business and 1,034 Spider questions with two output caps and both checkpoints, batch size 16 |
| [Changed JOIN answers](evaluation/extension/JOIN.md) | All 13 losses and four gains on the original business test |
| [Targeted adaptation](evaluation/extension/CONTROL.md) | Single-table costs of a highly specialized adapter on repeated templates |
| [Mixed training and transfer](evaluation/extension/MIXED.md) | Six schedules across three seeds on 288 new synthetic questions, with a separate single-seed check on 1,610 older questions |

## Use and limitations

At 512 tokens the final checkpoint returned correct results for 85/480 business queries and 208/1,034 Spider development queries. It frequently omitted columns or used the wrong join. A valid query may silently return wrong rows. Inspect all generated SQL and test on a disposable copy with read-only permissions before relying on any result.

The [four recorded examples](https://lanthonyj.github.io/datalens.html) show synthetic databases, including one failure. They use the original 128-token run. The demo with local weights supports [SHA-256 verification](README.md#run-the-demo-on-windows). The public repository omits private weights.

## Reproduce

Use Python 3.11 at the repository root. These commands check archived metrics, recompute a database-level paired bootstrap and execute saved examples. They require no GPU, API key or model download.

```sh
python -m pip install -r requirements-replay.txt
python evaluation/extension/check.py
python evaluation/extension/paired.py
python evaluation/extension/check_join.py
python evaluation/extension/review_mix.py
python evaluation/extension/check_regression.py
python evaluation/extension/replay_examples.py
python -m unittest discover -s tests -p "test_study*.py"
```

[Full generation instructions](evaluation/extension/README.md#full-model-run) cover the gated inputs, original evaluation scripts and exact decoding settings. The public table can verify aggregate counts. A complete new inference run requires the separate checkpoint files.


## Research environments

Use the [CUDA training and generation dependencies](evaluation/extension/requirements-gpu.txt) with Python 3.13. The [demo requirements](requirements-demo.txt) target a different runtime.
