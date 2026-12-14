# DataLens Text-to-SQL

[![Reproduce results](https://github.com/LAnthonyJ/datalens-text-to-sql/actions/workflows/replay.yml/badge.svg?branch=main)](https://github.com/LAnthonyJ/datalens-text-to-sql/actions/workflows/replay.yml)

DataLens helps people who do not write SQL ask questions in English. I fine-tuned Qwen3.5-0.8B to generate SQLite queries and tested the returned rows against reference answers. A query can run successfully and still answer the wrong question.

[Try the interactive replay](https://lanthonyj.github.io/datalens.html) · [Model card](MODEL_CARD.md) · [Run one example](#a-question-a-query-and-a-result) · [Compare checkpoints](#checkpoint-comparison) · [Compare six training schedules](evaluation/extension/MIXED.md) · [Run the app](#run-the-demo-on-windows)

<picture><source media="(prefers-reduced-motion: reduce)" srcset="docs/media/datalens-still.svg"><img src="docs/media/datalens.svg" width="100%" alt="An English question becomes a SQLite count of mills built in 2024. The first fixture has two matches."></picture>

## A question, a query and a result

[Switch between four recorded answers and three datasets](https://lanthonyj.github.io/datalens.html), including a query that references a missing table. The page shows the original 128-token benchmark. [Recompute the examples in SQLite](evaluation/extension/replay_examples.py).

**How many mills were built in 2024?** The question uses the `built_year` integer field in the `mill` table. The original answer changed 2024 to 2025. The final checkpoint preserved the year.

```sql
SELECT COUNT(*) FROM mill WHERE built_year=2024;
```

| Synthetic data | First fixture | Add one matching record | Add another match |
|---|---:|---:|---:|
| Count | 2 | 3 | 4 |

Run `python evaluation/extension/example.py` to execute the saved model answer on all three SQLite fixtures, with no model downloads. [Full prompt and recorded answers](evaluation/domain/results/confirm-b-answers.jsonl#L17) · [Replay code](evaluation/extension/example.py)

## My contributions

I built the data selection and training pipeline, a local Gradio demo and an execution-based comparison. To understand why some multi-table results got worse, I audited all 17 changed JOIN outcomes. After testing two initial adapters, I compared six training schedules across three seeds, holding supervised tokens and update counts fixed.

[Watch the walkthrough (8:53)](12311701_张航源.mp4) · [Read the experiment report](12311701_张航源.pdf) · [Open the training notebook](raytrain.ipynb) · [Run the demo](#run-the-demo-on-windows)

## Checkpoint comparison

**Matched length study.** At 512 tokens the final checkpoint passed **85/480** business questions versus 38 for raw Qwen. On Spider dev, it passed **208/1,034** versus 66. These are the original checkpoints before the JOIN experiments. [Full study and reproducible tables](evaluation/extension/README.md)

**Can we recover JOIN accuracy without losing other skills?** I allocated 25% of supervised answer tokens to JOIN examples in the schedule selected on development data. On 288 new synthetic questions, multi-table accuracy rose from 9.72% to 54.40% and single-table accuracy from 42.36% to 79.86% across three seeds.

In a separate 128-token check with one seed, the selected adapter solved **33/80 business JOIN questions, up from 6**. Losses on other tasks outweighed that gain. Overall business scores fell from 85 to 79 out of 480, and Spider scores from 208 to 186 out of 1,034. I kept the existing demo model. [Inspect the evidence and replay the comparison](evaluation/extension/MIXED.md)

### Original benchmark · batches of four

**With the same 128-token answer budget, DataLens returned the correct result on 88 of 480 business SQL questions. Raw Qwen answered 29 correctly.** Each generated query had to return the expected rows on three different SQLite fixtures. The same two checkpoints also ran on the full Spider 1.0 development set.

| English text-to-SQL benchmark | Raw Qwen3.5-0.8B | DataLens (final LoRA) | Gain in percentage points (97.5% CI) |
| --- | ---: | ---: | ---: |
| Business SQL · 80 databases | 29/480 (6.0%) | **88/480 (18.3%)** | +12.29 [8.75, 16.04] |
| Spider dev · official execution tests | 53/1,034 (5.1%) | **208/1,034 (20.1%)** | +14.99 [10.73, 20.03] |

### Where tuning helped most

Filtering rows and applying date conditions showed the largest gains among the six business SQL task families. Each family had one question per database.

![Correct queries out of 80 per task. On row filters, raw Qwen passed 8 and DataLens passed 44. On date conditions, raw Qwen passed 0 and DataLens passed 27.](docs/media/sql-task-gains.png)

### Where tuning hurt

On the original 80 JOIN questions, raw Qwen passed **15** and the final checkpoint **6**. Twelve of the 13 regressions returned one field when two were requested. I tested whether a JOIN-focused continuation could help, using independent synthetic databases. The first JOIN-only adapter improved multi-table results and sharply reduced single-table performance. That trade-off motivated the [mixed training experiment](evaluation/extension/MIXED.md).

[Review all changed queries](evaluation/extension/JOIN.md) · [Full 128 vs 512 token study](evaluation/extension/README.md) · [Controlled LoRA continuation](evaluation/extension/CONTROL.md)

The checkpoint comparison measures two English training stages together. The Gradio recording used the original demo checkpoint. [All original results](evaluation/domain/RESULTS.md) · [Reproduce the scores](evaluation/domain/README.md) · [Weight provenance](evaluation/domain/CHECKPOINTS.md)

## Inside the demo

![A user asks what COUNT(*) tells them about a table. DataLens shows a SQL query and explains how counting rows differs from counting distinct values.](docs/media/gradio-session.png)

The assistant explains row counts with a SQL example. In SQLite, a column containing `10, 10, 20, NULL` gives **4** for `COUNT(*)` and **2** for `COUNT(DISTINCT value)`.

## Run the demo on Windows

> [!IMPORTANT]
> The public repository contains the code, notebook, report and recorded demo. To run inference, supply a local Qwen3.5-0.8B directory containing `config.json` and a compatible DataLens checkpoint containing `model.pt`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja`. To explore the project without weights, start with the [walkthrough](12311701_张航源.mp4).

From the repository root, install the CPU environment with **uv** and **64-bit Python 3.11**. Allow about 4 GiB of free disk space for the first launch to build the CPU weight cache.

```powershell
uv venv --python 3.11 .venv-lowmem
uv pip install --python .venv-lowmem/Scripts/python.exe "https://download.pytorch.org/whl/cpu/torch-2.7.1%2Bcpu-cp311-cp311-win_amd64.whl" -r requirements-demo.txt
```

Replace the two example paths below. The first command using `--check` loads the checkpoint and generates a response. Once it succeeds, start the chat and open the local address printed by Gradio (default `http://127.0.0.1:7860`).

```powershell
$model = 'D:\models\Qwen3.5-0.8B'
$checkpoint = 'D:\models\datalens-checkpoint'
.\run-demo.cmd --model-dir $model --checkpoint-dir $checkpoint --check
.\run-demo.cmd --model-dir $model --checkpoint-dir $checkpoint
```

### Use the final evaluated checkpoint

If you have the merged final checkpoint, set `$checkpoint` to its directory and add `--verified-final` to both commands. This mode checks SHA-256 digests for the model, tokenizer, template and configuration before loading the benchmark prompt. The header distinguishes the verified model from base, custom and original demo runs. CPU precision, interactive history and context limits can change individual outputs.

```powershell
.\run-demo.cmd --model-dir $model --checkpoint-dir $checkpoint --verified-final --check
.\run-demo.cmd --model-dir $model --checkpoint-dir $checkpoint --verified-final
```

The CPU launcher reuses the weight cache on later starts. Pass `--port 7861` if the default port is occupied. For a GPU environment with CUDA-enabled PyTorch and the [demo dependencies](requirements-demo.txt), invoke `demo.py` with `--device cuda` and the same model paths.

## How the training data was built

| Stage | What happens |
| --- | --- |
| [Select conversations](data_selection.py) | Score 11,707 conversations for quality and complexity. Use TF-IDF similarity to limit repetition when selecting 2,000 training conversations. Reserve 500 separate examples for validation. |
| [Prepare the splits](prepare_qwen_data.py) | Convert message lists into chat trajectories and save both splits as an Arrow dataset. |
| [Train and validate](train.py) | Apply the Qwen chat template and use token offsets to supervise assistant replies. Drop examples that have no prediction targets after truncation. Save the weights and tokenizer together. |

To reproduce the pipeline, supply `datamind_12k.json` in the repository root and a local **base model with weights and tokenizer**. Use a separate training environment with PyTorch, Transformers 5.9.0, Datasets, NumPy, scikit-learn and `ray[train]==2.55.1`.

```powershell
python data_selection.py
python prepare_qwen_data.py
python train.py --model-dir $model --smoke
```

The smoke run trains a small two-layer model on CPU and reloads its checkpoint. To fine-tune the full base model on a suitable GPU, run `python train.py --model-dir $model`. Training runs write to `runs/training/`. See the [Ray Train notebook](raytrain.ipynb) for the original experiment.

## Project materials

- **Demo verification** · The [offline startup check](tests/verify_start.py) exercises generation and recovery. The [service checks](verify_demo.py) test the running Gradio app through its API and optionally Microsoft Edge.
- **Product proposal** · DataLens AI explores how the local prototype could serve business teams. The [architecture](Q2_architecture.md), [business plan](Q2_business_plan.md) and [pitch deck](12311701_张航源DataLens%20AI%20路演PPT.pptx) describe the proposed service.
