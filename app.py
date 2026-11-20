import argparse
import pandas as pd
from dotenv import load_dotenv
import openai
import re
import os
import json
from pathlib import Path
import hashlib

load_dotenv()


# Constants #
BASE_URL = os.environ.get('ALIYUN_URL')
API_KEY = os.environ.get('DASHSCOPE_API_KEY')
MODEL = "qwen3.8-max-0902"
TEMPERATURE = 0

SOURCES = {"human": (1, 2, 3), "ai": (5, 6, 7)}  
CONDITIONS_START = 8
PLACEHOLDERS = ("CaseID", "report", "conditions", "type")
POSITIVE = {"positive", "pos", "yes", "y", "true", "1", "present"}
NEGATIVE = {"negative", "neg", "no", "n", "false", "0", "absent"}


# CLI #
def parse_sources(text):
    """turn --sources into a validated list of source names"""
    names = [s.strip().lower() for s in text.split(",") if s.strip()]
    unknown = [s for s in names if s not in SOURCES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown source(s) {unknown}, choose from {list(SOURCES)}")
    return list(dict.fromkeys(names))


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="vetology LLM scoring script")
    parser.add_argument("-i", "--input", required=True, help="Input File Path")
    parser.add_argument("-p", "--prompt", required=True,
                        help="prompt template used for this call")
    parser.add_argument("-o", "--outdir", default=None,
                        help="output directory (default: the input file's directory)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the first rendered prompt and exit without calling the LLM")
    parser.add_argument("--limit", required=True, type=int, help="only label the first N cases")
    parser.add_argument("--type", type=str, required=True, help="species and region")
    parser.add_argument("--sources", type=parse_sources, default="human,ai",
                        help="comma separated report sources: human, ai")
    return parser.parse_args()


# Functions #
def load(path, limit):
    """Read the input file, extract condition columns"""
    data = pd.read_excel(path).head(limit)
    conditions = data.columns[CONDITIONS_START:].tolist()
    return data, conditions


def build_report(row, source):
    """
    extract relevant info columns, build a report
    row means each case, one row of df, source means ai or human report.
    """
    parts = []
    for pos in SOURCES[source]:
        value = row.iloc[pos]
        if value is None or pd.isna(value) or not str(value).strip():
            continue
        heading = str(row.index[pos]).split("(")[0]  # 去掉 "(AI generated)" 之类
        parts.append(f"{heading}:\n{str(value).strip()}")
    return "\n\n".join(parts)


def check_template(template):
    """check whether the prompt template has expected placeholders"""
    for name in PLACEHOLDERS:
        if "{" + name + "}" not in template:
            raise SystemExit(f"The template lacks placeholder: {{{name}}}")


def generate_prompt(template, case_id, report, conditions, type):
    """
    generate prompt for each case, replace the placeholders.
    type means species and region.
    """
    text = template
    for name, value in [("type", type),
                        ("CaseID", str(case_id)),
                        ("report", report),
                        ("conditions", "\n".join(conditions))]:
        text = text.replace("{" + name + "}", value)

    left = re.findall(r"\{[A-Za-z_][A-Za-z0-9_]*\}", text)
    if left:
        raise SystemExit(f"There is unreplaced placeholder in the template: {sorted(set(left))}")
    return text


def chat(client, prompt):
    """send requests to LLM"""
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        response_format={"type": "json_object"},
        extra_body={"enable_thinking": False},    # default: thinking mode closed
    )

    return resp.choices[0].message.content or ""


def parse_reply(text, conditions):
    """
    parse LLM's reply, into a dictionary.
    capable of handling a series of irregular responses.
    """
    labels = dict.fromkeys(conditions) # a dictionary with all values None

    # 1. empty response
    if not text:          
        return labels

    # 2. Exclude anything left outside the {}
    payload = re.sub(r"```[a-zA-Z]*", "", text).replace("```", "").strip()
    start, end = payload.find("{"), payload.rfind("}")   
    if start < 0 or end <= start:
        return labels

    # 3. Invalid JSON, array or string
    try:
        data = json.loads(payload[start:end + 1])  # load the response
    except json.JSONDecodeError:
        return labels
    if not isinstance(data, dict):
        return labels

    # 4. Modify inconsistent condition names, or annotation results
    lookup = {re.sub(r"[^a-z0-9]+", "", c.lower()): c for c in conditions}
    for key, value in data.items():
        name = lookup.get(re.sub(r"[^a-z0-9]+", "", str(key).lower()))
        if name is None:
            continue
        v = str(value).strip().lower()
        if v in POSITIVE:
            labels[name] = "positive"
        elif v in NEGATIVE:
            labels[name] = "negative"

    return labels


def make_key(prompt, model):
    return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()[:32]


class Cache:
    """Cache stores every LLM's response, each with a key that encoded prompt & model"""
    def __init__(self, path):
        self.path = path
        self.records = {}
        if path.exists():
            for line in path.read_text(encoding='utf-8').splitlines():
                r = json.loads(line)
                self.records[r['key']] = r

    # search a record
    def get(self, key):
        r = self.records.get(key)
        return r["raw"] if r else None

    def labels(self, key):
        return self.records[key]["labels"]

    # save records
    def put(self, key, **fields):
        rec = {"key": key, **fields}
        self.records[key] = rec
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def label(data, source, template, conditions, client, args, cache):
    """collect LLM's responses into a integrated table, using a loop"""
    print(f"💡Proceeding with {source} report LLM results, {len(data)} in total.")
    n_cache = 0
    n_new = 0
    rows = {}

    for case_id, (_, row) in zip(data.iloc[:, 0], data.iterrows()): # Get CaseID and row contents at the same time
        case_id = str(case_id).strip()
        report = build_report(row, source)
        prompt = generate_prompt(template, case_id, report, 
                                 conditions, args.type)

        key = make_key(MODEL, prompt)
        resp = cache.get(key)
        if resp is None:
            n_new += 1
            resp = chat(client, prompt)
            labels = parse_reply(resp, conditions)
            cache.put(key, model=MODEL, source=source, case_id=case_id, 
                      raw=resp, labels=labels)
            print(f"Case {case_id} Succeeds:{n_cache + n_new} / {len(data)}")
        else:
            n_cache += 1
            labels = cache.labels(key)
            print(f"Case {case_id} Succeeds:{n_cache + n_new} / {len(data)}")

        rows[case_id] = labels

    frame = pd.DataFrame.from_dict(rows, orient="index")
    print(f"{n_cache+n_new} results collected: {n_cache} cases in cache, {n_new} cases newly added")
    if n_cache + n_new != len(data):
        print(f"⚠️{len(data) - n_cache - n_new} cases failed to get answers.")
    return frame.reindex(columns=conditions)


def make_gold(df, conditions):
    """
    convert some dataframe into y_truth
    caseID is index
    """
    def normalize(v):
        """normalize inconsistent values"""
        if v is None or pd.isna(v):
            return None
        v = str(v).strip().lower()
        return "positive" if v in POSITIVE else "negative" if v in NEGATIVE else None
    
    index = pd.Index(df.iloc[:, 0].astype(str).str.strip(), name="CaseID")
    data = {c: [normalize(v) for v in df.iloc[:, CONDITIONS_START + i]]
            for i, c in enumerate(conditions)}
    return pd.DataFrame(data, index=index)


def score(truth, pred, conditions):
    """
    given two tables, compute confusion matrix
    instead of using sklearn, manually calculate tp/fp/tn/fn
    """
    pred = pred.reindex(truth.index)
    rows = []
    n_drop = 0

    for c in conditions:
        t, p = truth[c], pred[c]
        ground = int(len(t))
        p_ground = int((t == "positive").sum())
        n_ground = int((t == "negative").sum())
        usable = t.notna() & p.notna()
        t, p = t[usable], p[usable]

        tp = int(((t == "positive") & (p == "positive")).sum())
        fn = int(((t == "positive") & (p == "negative")).sum())
        tn = int(((t == "negative") & (p == "negative")).sum())
        fp = int(((t == "negative") & (p == "positive")).sum())

        rows.append({
            "condition": c,
            "True Positive": tp,
            "False Positive": fp,
            "True Negative": tn,
            "False Negative": fn,
            "Sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "Specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "Check": tp + fn + tn + fp,
            "Positive Ground": p_ground,
            "Negative Ground": n_ground,
            "Ground Truth": ground,
            "Dropped": int((~usable).sum()),
        })
        n_drop += int((~usable).sum())

    cm = pd.DataFrame(rows)
    return cm, n_drop


def print_args(args):
    print(f"For this run, [{MODEL}] is viewing the {args.limit} lines of [{args.input}], using [{args.prompt}]")
    print(f"Results will be stored in: {args.outdir}")


def main():
    args = parse_args()
    outdir = Path(args.outdir) if args.outdir else Path(args.input).parent
    outdir.mkdir(parents=True, exist_ok=True)
    cache = Cache(outdir / "label_cache.jsonl")
    print_args(args)

    sources = args.sources
    print(f"Sources for this run: {sources}")

    data, conditions = load(args.input, args.limit)
    print(f"🔢Total {len(data)} cases, {len(conditions)} conditions")

    with open(args.prompt, encoding='utf-8', mode="r") as f:
        template = f.read()
    check_template(template)

    if args.dry_run:
        row = data.iloc[0]
        print(generate_prompt(template, data.iloc[0, 0],
                              build_report(row, "human"),
                              conditions, args.type))
        return

    client = openai.OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        timeout=180,
        max_retries=3,
    )

    results = {}
    for source in sources:
        results[source] = label(data, source, template,
                                conditions, client, args, cache)
        results[source].to_excel(outdir / f"{source}_report_res.xlsx", index=False)
    print("✅LLM responses are successfully saved")

    human = results.get("human")
    ai = results.get("ai")

    if human is not None:
        cm2, n_drop_2 = score(make_gold(data, conditions), human, conditions)
        cm2.to_excel(outdir / "confusion_matrix_2.xlsx", index=True)
        print(f"✅cm2 saved, {n_drop_2} cases dropped")

    if human is not None and ai is not None:
        cm1, n_drop_1 = score(human, ai, conditions)
        cm1.to_excel(outdir / "confusion_matrix_1.xlsx", index=True)
        print(f"✅cm1 saved, {n_drop_1} cases dropped")


if __name__ == '__main__':
    main()
