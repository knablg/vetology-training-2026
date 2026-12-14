# Vetology report scoring

> LLM condition labeling and evaluation for vetology radiology reports.

`app.py` reads a workbook of veterinary radiology reports, has an LLM label every case against a fixed set of conditions, stores each raw reply, and writes a confusion matrix per comparison:

- **Matrix 2** — human labels vs. the model's reading of the radiologist report.
- **Matrix 1** — the model's reading of the radiologist report vs. its reading of the AI report.

## Requirements

| Item        | Value                                                                                                                          |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------ |
| Python      | 3.11, then `pip install -r requirements.txt`                                                                                 |
| Environment | A `.env` file in the working directory holding `PLAN_URL` (OpenAI-compatible base URL) and `API_KEY`, loaded at startup. |

## Quick start

```bash
pip install -r requirements.txt
python app.py \
  -i canine_thorax_GOLD.xlsx \
  -p prompt/canine_thorax_prompt.txt \
  --limit 100 \
  --type "canine thorax" \
  -o out_canine
```

| Flag&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Required | Meaning                                                   |
| ---------------------------------------------------------------------------------------------------------------- | -------- | --------------------------------------------------------- |
| `-i`, `--input`                                                                                              | yes      | Input workbook.                                           |
| `-p`, `--prompt`                                                                                             | yes      | Template with the four placeholders (see Constants).      |
| `--limit`                                                                                                      | yes      | Label the top N cases.                                    |
| `--type`                                                                                                       | yes      | Species + region, e.g. `"feline thorax"`.               |
| `-o`, `--outdir`                                                                                             | no       | Output dir; defaults to the input's dir. Holds the cache. |
| `--dry-run`                                                                                                    | no       | Print the first prompt and exit.                          |
| `--sources`                                                                                                    | no       | `human`, `ai`, or both. `human` alone saves tokens. |

### Constants

Settings that do not change between runs live at the top of `app.py`:

| Constant                    | Value                                            |
| --------------------------- | ------------------------------------------------ |
| `MODEL`                   | `qwen3.8-flash`                                |
| `TEMPERATURE`             | `0`                                            |
| `SOURCES`                 | `human` → cols 1–3, `ai` → cols 5–7      |
| `CONDITIONS_START`        | `8`                                            |
| `PLACEHOLDERS`            | `CaseID`, `report`, `conditions`, `type` |
| `POSITIVE` / `NEGATIVE` | word sets                                        |

`BASE_URL` and `API_KEY` are constants too, filled from the environment at startup.

## Input workbook

Columns are read by position, not by name:

| Position | Content                                                                |
| -------- | ---------------------------------------------------------------------- |
| 0        | `CaseID`                                                             |
| 1–3     | Human report: Findings, Conclusions, Recommendations                   |
| 4        | Radiologist name (unused)                                              |
| 5–7     | AI report: Findings, Conclusions, Recommendations                      |
| 8+       | Condition columns — the label set sent in `{conditions}` and scored |

## Outputs

All files land in `--outdir`:

| File                        | Content                                                                   | Written when |
| --------------------------- | ------------------------------------------------------------------------- | ------------ |
| `label_cache.jsonl`       | One record per model call: key, model, source, CaseID, raw reply, labels. | always       |
| `human_report_res.xlsx`   | Labels for the human report, CaseID-indexed, one column per condition.    | `human`    |
| `ai_report_res.xlsx`      | Labels for the AI report, same shape.                                     | `ai`       |
| `confusion_matrix_1.xlsx` | AI report against human report (model vs. model).                         | `human,ai` |
| `confusion_matrix_2.xlsx` | Human report against the gold columns (model vs. human labels).           | `human`    |

Matrix 1 pairs human (truth) with AI (prediction), so it exists only when both reports were labeled.

## How it works

Plain Python over the **OpenAI Python SDK**: one `chat.completions.create` per case with `temperature=0`, JSON response format, and thinking disabled.

| Function                           | Job                                                                           |
| ---------------------------------- | ----------------------------------------------------------------------------- |
| `parse_args()`                   | CLI surface and validation.                                                   |
| `load(path, limit)`              | First `limit` rows; conditions are every column from index 8.               |
| `build_report(row, source)`      | Join one source's three text columns into a report, skipping empty cells.     |
| `check_template(template)`       | Exit at startup if a placeholder is missing.                                  |
| `generate_prompt(...)`           | Fill the placeholders; exit if a `{name}` shape survives.                   |
| `chat(client, prompt)`           | One request; returns the content, `""` when empty.                          |
| `parse_reply(text, conditions)`  | Full condition dict from messy replies; unreadable entries stay `None`.     |
| `make_key(prompt, model)`        | Cache key: `sha256` of model + rendered prompt, 32 hex chars.               |
| `Cache`                          | Append-only JSONL store, lookup by key.                                       |
| `label(data, source, ...)`       | Per case: render → cache → call → parse → record. Returns a CaseID frame. |
| `make_gold(df, conditions)`      | Gold frame normalized to `positive`, `negative`, or `None`.             |
| `score(truth, pred, conditions)` | TP/FP/TN/FN, sensitivity, specificity, `Check`, `Dropped` per condition.  |

## Design notes

- **The cache is the cost model.** A record keys on the model name and the rendered prompt, so it misses only when something that changes the answer changes (model, template, `--type`). Re-running the same command issues no requests.
- **To re-run a case, delete its cache entry first.** A recorded case is never requested again, so nothing is re-labeled unless its record is gone: remove the single line matching `"case_id": "C123"` (and `"source": "human"` to keep the AI entry) to redo one case, or delete `label_cache.jsonl` to redo everything. The output directory is not part of the key, so re-running into a new folder still hits the old cache.
- **Every call leaves evidence.** The raw reply sits beside its parsed labels, so a parser fix is a free re-read rather than a paid re-run. Parsing never raises: unreadable entries become `None` and are counted as `Dropped`, not guessed as negative.
- **One run, one model, one case set.** Both sources share one template and one `--limit`, so a full run cannot drift into two models or two subsets of cases.

## Notes

- Only the top `--limit` rows are labeled: a prefix of the sheet, not a random sample.
- Unreadable cells are reported as `Dropped`, per condition, alongside the four confusion-matrix cells.
- A rate with no ground truth in its denominator (no positives, or no negatives) is written as `NaN`, not `0`.
- Cached cases are skipped, not re-labeled; see the cache note under Design notes to force a re-run.
