# Vetology report scoring

> LLM condition labeling and evaluation for vetology radiology reports.

`app.py` reads a workbook of veterinary radiology reports, asks an LLM to label every case with a fixed set of conditions, stores each raw reply, and writes a confusion matrix per comparison. 

- Confusion Matrix Two compares human's golden standard with LLM's labeling generated from the human radiologist report.
- Confusion Matrix One compares LLM's labeling generated from human radiologist report and the labeling generated from AI report.

## Requirements

| Item        | Value                                                                                                                                                      |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Python      | 3.11, then `pip install -r requirements.txt`                                                                                                             |
| Environment | A `.env` file in the working directory, holding `ALIYUN_URL` (OpenAI-compatible base URL) and `DASHSCOPE_API_KEY`. Loaded automatically at startup. |

## Quick start

```bash
pip install -r requirements.txt
python app.py \
  -i canine_thorax_GOLD.xlsx \
  -p prompt_5_spec_add.txt \
  --limit 100 \
  --type "canine thorax" \
  -o out_canine
```

To save some tokens when testing and iterating on the prompt without labeling the AI report, add `--sources human`; the run then scores only the radiologist report and writes `confusion_matrix_2.xlsx`:

```bash
python app.py -i canine_thorax_final_ningxin.xlsx -p prompt_1116.txt \
  --limit 100 --type "canine thorax" --sources human -o out_canine
```

| Flag                 | Required | Meaning                                                                                                                                              |
| -------------------- | -------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-i`, `--input`  | yes      | Input workbook.                                                                                                                                      |
| `-p`, `--prompt` | yes      | Prompt template; must contain `{CaseID}`, `{report}`, `{conditions}`, `{type}`.                                                              |
| `--limit`          | yes      | Number of cases to label, taken from the top of the sheet.                                                                                           |
| `--type`           | yes      | Species and region phrase substituted into `{type}`, e.g. `"feline thorax"`.                                                                     |
| `-o`, `--outdir` | no       | Output directory. Defaults to the input file's directory; created if missing.<br />建议用model+prompt名字来命名，因为cache会生成到outdir里           |
| `--dry-run`        | no       | Render and print the first prompt, then exit. No API call, no key required.                                                                          |
| `--sources`        | no       | Which reports to label: a comma-separated subset of `human`, `ai`. Default `human,ai`. Also decides which matrices are written — see Outputs. |

### Constants

Settings that are assumed not to change between runs live at the top of `app.py` rather than on the command line:

| Constant                    | Value                                            | Why it is fixed                                |
| --------------------------- | ------------------------------------------------ | ---------------------------------------------- |
| `MODEL`                   | `qwen3.8-max-0902`                             | the model is not expected to change per run    |
| `TEMPERATURE`             | `0`                                            | the cache assumes one answer per prompt        |
| `SOURCES`                 | `human` → cols 1–3, `ai` → cols 5–7      | report columns of the input workbook           |
| `CONDITIONS_START`        | `8`                                            | first condition column                         |
| `PLACEHOLDERS`            | `CaseID`, `report`, `conditions`, `type` | template placeholders checked at startup       |
| `POSITIVE` / `NEGATIVE` | word sets                                        | spellings accepted when normalizing gold cells |

`BASE_URL` and `API_KEY` are constants too, but filled from the environment at startup.

## Input workbook

Columns are read by position, not by name. The structure of the input file should be expected to be like:

| Position | Content                                                                              |
| -------- | ------------------------------------------------------------------------------------ |
| 0        | `CaseID`                                                                           |
| 1–3     | Human report: Findings, Conclusions, Recommendations                                 |
| 4        | Radiologist name (unused)                                                            |
| 5–7     | AI report: Findings, Conclusions, Recommendations                                    |
| 8+       | Condition columns — the label set sent in `{conditions}` and scored in the output |

## Outputs

All files land in `--outdir`:

| File                        | Content                                                                                       |
| --------------------------- | --------------------------------------------------------------------------------------------- |
| `label_cache.jsonl`       | One record per model call: key, model, source, CaseID, raw reply, parsed labels. Append-only. |
| `human_report_res.xlsx`   | Labels for the human report, CaseID-indexed, one column per condition.                        |
| `ai_report_res.xlsx`      | Labels for the AI report, same shape.                                                         |
| `confusion_matrix_1.xlsx` | AI report against human report (model vs model).                                              |
| `confusion_matrix_2.xlsx` | Human report against the gold columns (model vs human labels).                                |

`label_cache.jsonl` is always written. The report tables and the matrices follow `--sources`:

| `--sources`          | Files written                                          |
| ---------------------- | ------------------------------------------------------ |
| `human`              | `human_report_res.xlsx`, `confusion_matrix_2.xlsx` |
| `ai`                 | `ai_report_res.xlsx`                                 |
| `human,ai` (default) | all four tables                                        |

Matrix 2 needs the human labels only; matrix 1 pairs the human report (truth) with the AI report
(prediction), so it exists only when both sources were labeled.

## How it works

The pipeline is plain Python over the **OpenAI Python SDK**, pointed at any OpenAI-compatible
endpoint via `base_url`: one `chat.completions.create` per case with `temperature=0`,
`response_format={"type": "json_object"}`, and thinking disabled. The client is constructed once
in `main()` with a timeout and retry budget, and passed down as an argument. There is no chain
abstraction between the call and the reply — the reply and its parse are both visible and both
stored.

```
parse args → validate --sources → create outdir + cache
     ↓
load workbook → cases + condition names
     ↓
read template → check every placeholder is present
     ↓
--dry-run: print the first rendered prompt, exit
     ↓
for source in --sources → label(source) → <source>_report_res.xlsx
     ↓
score(gold,  human) → confusion_matrix_2.xlsx   if human was labeled
score(human, ai)    → confusion_matrix_1.xlsx   if both were labeled
```

| Function                           | Job                                                                                                                                                                     |
| ---------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `parse_args()`                   | Command-line surface, including `--sources` validation.                                                                                                               |
| `load(path, limit)`              | Read the first `limit` rows; condition names are every column from index 8 onward.                                                                                    |
| `build_report(row, source)`      | Join the three text columns of one source into a single report, each under the heading in its column name. Empty cells are skipped.                                     |
| `check_template(template)`       | Exit at startup if any placeholder is missing.                                                                                                                          |
| `generate_prompt(...)`           | Substitute `{type}`, `{CaseID}`, `{report}`, `{conditions}`; exit if a `{name}` shape survives.                                                               |
| `chat(client, prompt)`           | One request; returns the message content, `""` when empty.                                                                                                            |
| `parse_reply(text, conditions)`  | Always returns a full condition dict. Absorbs code fences, text around the JSON, invalid JSON, renamed keys, and mixed value spellings; unusable entries stay `None`. |
| `make_key(prompt, model)`        | Cache key over the model name and the rendered prompt (`sha256`, 32 hex chars).                                                                                       |
| `Cache`                          | Append-only JSONL store: raw reply, parsed labels, lookup by key.                                                                                                       |
| `label(data, source, ...)`       | Per case: render → cache lookup → call on a miss → parse → record. Returns a CaseID-indexed DataFrame in condition order, with a progress line per case.            |
| `make_gold(df, conditions)`      | Gold frame from the workbook's own condition columns, normalized to `positive`, `negative`, or `None`.                                                            |
| `score(truth, pred, conditions)` | Aligns prediction to truth by CaseID, counts TP/FP/TN/FN, computes sensitivity and specificity, reports `Check` and `Dropped` per condition.                        |

## Design notes

- **The cache is the cost model.** A record is keyed on the model name and the rendered prompt, so
  the cache misses only when something that changes the answer changes — the model, the template,
  or `--type`. CaseID and report text already live inside the prompt. Re-running the same command
  reads the cache and issues no requests, and the output directory is not part of the key.
- **Every call leaves evidence.** The raw reply is stored beside its parsed labels, so a parser
  fix is a free re-read rather than a paid re-run. Parsing never raises: anything unreadable
  becomes `None` and is counted in `Dropped` for that condition instead of being guessed as
  negative.
- **One command, one model, one case set.** Matrix 1 asks how close the AI report is to the
  radiologist; matrix 2 asks how close the model's reading of the radiologist report is to the
  gold labels. Both sources run through one linear `main()` with one template and one `--limit`,
  so a full run cannot drift into two models or two subsets of cases. `--sources` only removes
  work from the run — it never changes what the remaining source does.

## Notes

- Only the top `--limit` rows are labeled: a prefix of the sheet, not a random sample.
- Cells left unreadable by the model are reported as `Dropped`, per condition, alongside the
  four confusion-matrix cells.
- A rate with no ground truth in its denominator (no positives, or no negatives) is written as
  `NaN`, not `0`.
