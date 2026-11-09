#!/usr/bin/env python3
"""Label veterinary radiology reports with an OpenAI-compatible LLM.

Each case is sent to the LLM once per report source (human-written B-D columns,
AI-generated F-H columns) and every condition from column I onwards is marked
positive/negative. Two confusion matrices are written next to the input file:

    confusion_matrix_1_<input>.xlsx   y_true = human report labels
                                      y_pred = AI report labels
    confusion_matrix_2_<input>.xlsx   y_true = gold labels from the workbook
                                      y_pred = human report labels
    labels_<source>_<input>.xlsx      per-case labels (raw replies stay in the cache)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from openai import OpenAI
from tqdm import tqdm

# Input workbook layout, as 0-based column positions.
CASE_ID_COL = 0                              # A
REPORT_SOURCES = {"human": (1, 2, 3),        # B-D  Findings/Conclusions/Recommendations
                  "ai": (5, 6, 7)}           # F-H  same three sections, AI generated
CONDITIONS_START = 8                         # I..  condition name = gold label column

POSITIVE = "positive"
NEGATIVE = "negative"
POSITIVE_WORDS = {POSITIVE, "pos", "yes", "y", "true", "1", "present"}
NEGATIVE_WORDS = {NEGATIVE, "neg", "no", "n", "false", "0", "absent"}

MATRIX_COLUMNS = ["condition", "True Positive", "False Negative", "True Negative",
                  "False Positive", "Sensitivity", "Specificity", "Check",
                  "Positive Ground", "Negative Ground", "Ground Truth"]


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
def load_cases(path: str | Path, sheet: str | int = 0) -> tuple[pd.DataFrame, list[str]]:
    """Read the workbook as strings and return (cases, condition names)."""
    df = pd.read_excel(path, sheet_name=sheet, dtype=str)
    if df.shape[1] <= CONDITIONS_START:
        sys.exit(f"error: {path} has {df.shape[1]} columns, expected the conditions "
                 f"to start at column {CONDITIONS_START + 1} (I)")
    df = df.dropna(how="all")
    df = df[df.iloc[:, CASE_ID_COL].notna()].reset_index(drop=True)
    conditions = [str(c).strip() for c in df.columns[CONDITIONS_START:]]
    return df, conditions


def case_ids(cases: pd.DataFrame) -> list[str]:
    return [str(v).strip() for v in cases.iloc[:, CASE_ID_COL]]


def build_report(row: pd.Series, columns: list[str], positions: tuple[int, ...]) -> str:
    """Join the non-empty report sections of one case, each under its column header."""
    parts = []
    for pos in positions:
        value = row.iloc[pos]
        if value is None or pd.isna(value) or not str(value).strip():
            continue
        heading = str(columns[pos]).split(" (")[0].strip()
        parts.append(f"{heading}:\n{str(value).strip()}")
    return "\n\n".join(parts)


def gold_labels(cases: pd.DataFrame, conditions: list[str]) -> pd.DataFrame:
    """Normalize the workbook's gold label columns, indexed by CaseID."""
    data = {name: [normalize_label(v) for v in cases.iloc[:, CONDITIONS_START + i]]
            for i, name in enumerate(conditions)}
    return pd.DataFrame(data, index=pd.Index(case_ids(cases), name="CaseID"))


# --------------------------------------------------------------------------- #
# Prompting and response parsing
# --------------------------------------------------------------------------- #
def render_prompt(template: str, case_id: str, report: str, conditions: list[str]) -> str:
    """Fill {CaseID}, {report} and {conditions} into the prompt template."""
    fields = {"CaseID": case_id, "report": report, "conditions": "\n".join(conditions)}
    try:
        return template.format(**fields)
    except (KeyError, IndexError, ValueError):
        # Template holds unescaped braces: substitute by hand, then undo {{ }} escapes.
        for name, value in fields.items():
            template = template.replace("{" + name + "}", value)
        return template.replace("{{", "{").replace("}}", "}")


def normalize_label(value) -> str | None:
    """Map a workbook cell or an LLM value onto positive/negative, else None."""
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().lower()
    if text in POSITIVE_WORDS:
        return POSITIVE
    if text in NEGATIVE_WORDS:
        return NEGATIVE
    return None


def parse_response(text: str, conditions: list[str]) -> dict[str, str | None]:
    """Extract {condition: positive/negative} from a reply, tolerating code fences."""
    labels: dict[str, str | None] = dict.fromkeys(conditions)
    if not text:
        return labels
    payload = re.sub(r"```[a-zA-Z]*|```", "", text).strip()
    start, end = payload.find("{"), payload.rfind("}")
    if start < 0 or end <= start:
        return labels
    try:
        data = json.loads(payload[start:end + 1])
    except json.JSONDecodeError:
        return labels
    if not isinstance(data, dict):
        return labels
    # Keys are matched after dropping case, spaces and punctuation, so a reply that
    # writes "Peri-hilar infiltrate" still lands on perihilar_infiltrate.
    lookup = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in conditions}
    for key, value in data.items():
        condition = lookup.get(re.sub(r"[^a-z0-9]+", "", str(key).lower()))
        if condition is not None:
            labels[condition] = normalize_label(value)
    return labels


# --------------------------------------------------------------------------- #
# LLM access
# --------------------------------------------------------------------------- #
def chat(client: OpenAI, args: argparse.Namespace, prompt: str) -> str:
    """One chat completion; the SDK handles retries and backoff."""
    extra = {"response_format": {"type": "json_object"}} if args.json_mode else {}
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": prompt}],
        temperature=args.temperature,
        **extra,
    )
    return response.choices[0].message.content or ""


class LabelCache:
    """Append-only JSONL cache of replies, keyed by model + source + prompt.

    Reruns with an unchanged prompt cost nothing; the file doubles as a log of
    the raw LLM output for every case.
    """

    def __init__(self, path: str | Path, enabled: bool = True):
        self.path = Path(path)
        self.enabled = enabled
        self._entries: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.enabled and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._entries[record["key"]] = record

    @staticmethod
    def key(model: str, source: str, case_id: str, prompt: str) -> str:
        payload = f"{model}\n{source}\n{case_id}\n{prompt}".encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:32]

    def get(self, key: str) -> dict | None:
        return self._entries.get(key) if self.enabled else None

    def put(self, record: dict) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._entries[record["key"]] = record
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def label_source(source: str, cases: pd.DataFrame, conditions: list[str], template: str,
                 client, args: argparse.Namespace, cache: LabelCache) -> pd.DataFrame:
    """Label every case from one report source; returns a CaseID-indexed frame."""
    columns = list(cases.columns)
    results: dict[str, dict[str, str | None]] = {}
    pending: list[tuple[str, str, str]] = []

    for case_id, (_, row) in zip(case_ids(cases), cases.iterrows()):
        report = build_report(row, columns, REPORT_SOURCES[source])
        if not report:
            results[case_id] = dict.fromkeys(conditions)   # empty report: nothing to ask
            continue
        prompt = render_prompt(template, case_id, report, conditions)
        key = cache.key(args.model, source, case_id, prompt)
        cached = cache.get(key)
        if cached is not None:
            results[case_id] = {c: cached["labels"].get(c) for c in conditions}
        else:
            pending.append((case_id, key, prompt))

    def work(task: tuple[str, str, str]):
        case_id, key, prompt = task
        try:
            text = chat(client, args, prompt)
        except Exception as exc:   # a single failing case must not abort the whole run
            print(f"warning: [{source}] case {case_id}: {exc}", file=sys.stderr)
            return case_id, dict.fromkeys(conditions)
        labels = parse_response(text, conditions)
        cache.put({"key": key, "model": args.model, "source": source,
                   "case_id": case_id, "labels": labels, "raw": text})
        return case_id, labels

    if pending:
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            for case_id, labels in tqdm(pool.map(work, pending), total=len(pending),
                                        desc=f"labeling/{source}", unit="case"):
                results[case_id] = labels

    frame = pd.DataFrame.from_dict(results, orient="index").reindex(columns=conditions)
    return frame.reindex(pd.Index(case_ids(cases), name="CaseID"))


# --------------------------------------------------------------------------- #
# Confusion matrices
# --------------------------------------------------------------------------- #
def confusion_matrix(conditions: list[str], y_true: pd.DataFrame,
                     y_pred: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Per-condition counts and rates; returns (matrix, dropped cell count).

    A case contributes only when both sides carry a label, so a missing LLM
    answer shrinks Check/Ground Truth instead of being counted as negative.
    """
    y_pred = y_pred.reindex(y_true.index)
    rows, dropped = [], 0
    for condition in conditions:
        truth, prediction = y_true[condition], y_pred[condition]
        usable = truth.notna() & prediction.notna()
        dropped += int((~usable).sum())
        truth, prediction = truth[usable], prediction[usable]
        tp = int(((truth == POSITIVE) & (prediction == POSITIVE)).sum())
        fn = int(((truth == POSITIVE) & (prediction == NEGATIVE)).sum())
        tn = int(((truth == NEGATIVE) & (prediction == NEGATIVE)).sum())
        fp = int(((truth == NEGATIVE) & (prediction == POSITIVE)).sum())
        rows.append({
            "condition": condition,
            "True Positive": tp,
            "False Negative": fn,
            "True Negative": tn,
            "False Positive": fp,
            "Sensitivity": tp / (tp + fn) if tp + fn else 0.0,
            "Specificity": tn / (tn + fp) if tn + fp else 0.0,
            "Check": tp + fn + tn + fp,
            "Positive Ground": tp + fn,
            "Negative Ground": tn + fp,
            "Ground Truth": tp + fn + tn + fp,
        })
    return pd.DataFrame(rows, columns=MATRIX_COLUMNS), dropped


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def write_table(frame: pd.DataFrame, path: Path) -> None:
    frame.to_excel(path, index=False, sheet_name="Sheet1")
    print(f"wrote {path}")


def write_labels(labels: pd.DataFrame, path: Path) -> None:
    """Persist labels with the Positive/Negative spelling used by the workbook."""
    pretty = labels.map(lambda v: v.capitalize() if isinstance(v, str) else None)
    write_table(pretty.reset_index(), path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Label radiology reports with an LLM and build confusion matrices.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", required=True, help="input workbook (.xlsx)")
    parser.add_argument("-p", "--prompt", default="prompt.txt",
                        help="prompt template with {CaseID}, {report}, {conditions}")
    parser.add_argument("-m", "--model", required=True, help="LLM model name")
    parser.add_argument("--base-url", default=None,
                        help="OpenAI-compatible endpoint (default: $OPENAI_BASE_URL)")
    parser.add_argument("--api-key", default=None, help="API key (default: read from env)")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY",
                        help="environment variable holding the API key")
    parser.add_argument("--env-file", default=None,
                        help=".env file to load (default: search upwards for .env)")
    parser.add_argument("-o", "--outdir", default=None,
                        help="output directory (default: the input file's directory)")
    parser.add_argument("--sheet", default=0, help="sheet name or index to read")
    parser.add_argument("--sources", default="human,ai",
                        help="comma separated report sources: human, ai")
    parser.add_argument("-c", "--concurrency", type=int, default=4, help="parallel requests")
    parser.add_argument("--limit", type=int, default=0, help="only label the first N cases")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=180.0, help="per-request seconds")
    parser.add_argument("--max-retries", type=int, default=3, help="SDK retries per request")
    parser.add_argument("--json-mode", action="store_true",
                        help="request response_format=json_object (not supported everywhere)")
    parser.add_argument("--no-cache", action="store_true", help="ignore and skip the JSONL cache")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the first rendered prompt and exit without calling the LLM")
    args = parser.parse_args(argv)

    args.sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    unknown = [s for s in args.sources if s not in REPORT_SOURCES]
    if unknown:
        parser.error(f"unknown source(s) {unknown}; choose from {sorted(REPORT_SOURCES)}")
    try:
        args.sheet = int(args.sheet)
    except ValueError:
        pass
    return args


def load_env_file(path: str | None) -> None:
    """Load KEY=VALUE pairs from a .env file when python-dotenv is available."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(path) if path else load_dotenv()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_env_file(args.env_file)

    cases, conditions = load_cases(args.input, args.sheet)
    if args.limit > 0:
        cases = cases.head(args.limit)
    template = Path(args.prompt).read_text(encoding="utf-8")
    print(f"{len(cases)} cases, {len(conditions)} conditions, sources: {', '.join(args.sources)}")

    if args.dry_run:
        row = cases.iloc[0]
        print(render_prompt(template, case_ids(cases)[0],
                            build_report(row, list(cases.columns),
                                         REPORT_SOURCES[args.sources[0]]), conditions))
        return 0

    api_key = args.api_key or os.environ.get(args.api_key_env)
    if not api_key:
        sys.exit(f"error: no API key; set ${args.api_key_env} or pass --api-key")
    client = OpenAI(api_key=api_key,
                    base_url=args.base_url or os.environ.get("OPENAI_BASE_URL") or None,
                    timeout=args.timeout, max_retries=args.max_retries)

    outdir = Path(args.outdir) if args.outdir else Path(args.input).parent
    outdir.mkdir(parents=True, exist_ok=True)
    cache = LabelCache(outdir / "label_cache.jsonl", enabled=not args.no_cache)
    stem = Path(args.input).stem

    labels: dict[str, pd.DataFrame] = {}
    for source in args.sources:
        frame = label_source(source, cases, conditions, template, client, args, cache)
        labels[source] = frame
        missing = int(frame.isna().any(axis=1).sum())
        print(f"[{source}] labeled {len(frame)} cases"
              + (f", {missing} with at least one missing label" if missing else ""))
        write_labels(frame, outdir / f"labels_{source}_{stem}.xlsx")

    if "human" in labels and "ai" in labels:
        matrix, dropped = confusion_matrix(conditions, labels["human"], labels["ai"])
        print(f"confusion matrix 1 (AI report vs. human report): dropped {dropped} cells")
        write_table(matrix, outdir / f"confusion_matrix_1_{stem}.xlsx")
    if "human" in labels:
        matrix, dropped = confusion_matrix(conditions, gold_labels(cases, conditions),
                                           labels["human"])
        print(f"confusion matrix 2 (human report vs. gold labels): dropped {dropped} cells")
        write_table(matrix, outdir / f"confusion_matrix_2_{stem}.xlsx")
    if "human" not in labels:
        print("note: both matrices need the human source; nothing to compare", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
