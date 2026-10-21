import argparse
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from sklearn.metrics import confusion_matrix
import os
from datetime import datetime

# Known issues (10.21):
# - TODO: output format is only enforced by the prompt (no Pydantic schema);
#   may become unstable at scale.
# - TODO: allow the user to specify species (canine/feline) and region
#   (thorax/abdomen) as arguments and inject them into the prompt.
# - Consider data cleaning: reports contain noise (irrelevant info).
# - TODO: better exception handling.


load_dotenv()

BASE_URL = os.environ.get('ALIYUN_URL')
API_KEY = os.environ.get('DASHSCOPE_API_KEY')
MODEL = "qwen3.7-flash-2026-07-15"
PROMPTPATH = 'prompt.txt'


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="vetology LLM scoring")
    parser.add_argument("--input", default="canine_thorax_final_ningxin.xlsx",
                        help="Input File Path")
    parser.add_argument("--output", default="cm_pilot.xlsx",
                        help="Output File Path")
    return parser.parse_args()


def read_input_file(input_path):
    """Load the input Excel file and split columns into condition labels
    (to be annotated by the LLM) and report info columns (LLM input)."""
    data = pd.read_excel(input_path)
    conditions = data.columns[8:].tolist()  # condition columns for LLM labeling
    info_cols = data.columns[1:4].tolist()  # report info used as LLM input
    return data, conditions, info_cols


def load_prompt(promptpath):
    """Read the prompt template from a text file."""
    with open(promptpath, encoding='utf-8', mode="r") as f:
        prompt_text = f.read()
    return prompt_text


def build_chain(prompt_text):
    """Build the LangChain pipeline: prompt -> LLM -> JSON parser."""
    prompt = ChatPromptTemplate.from_template(prompt_text)
    llm = ChatOpenAI(
        model=MODEL,
        api_key=API_KEY,
        base_url=BASE_URL
    )
    parser = JsonOutputParser()
    chain = prompt | llm | parser
    return chain


def get_report(df, caseid, info_cols, caseid_col="CaseID"):
    """Concatenate the info columns of one case into a single report string."""
    row = df.loc[df[caseid_col] == caseid, info_cols].iloc[0]
    return "\n\n".join(f"{col}:\n{row[col]}" for col in info_cols)


def predict_one(chain, df, caseid, info_cols, conditions, caseid_col="CaseID"):
    """Run the chain on a single case and return the parsed JSON result."""
    response = chain.invoke({
        "CaseID": caseid,
        "report": get_report(df, caseid, info_cols, caseid_col),
        "conditions": "\n".join(map(str, conditions))
    })
    return response


def predict_all(chain, df, info_cols, conditions, caseid_col="CaseID"):
    """Run prediction for every case; failed cases are filled with None
    placeholders to keep rows aligned."""
    results = []
    for caseid in df[caseid_col]:
        try:
            results.append(
                predict_one(chain, df, caseid, info_cols, conditions, caseid_col)
            )
            print(f'✅ CaseID {caseid} succeeded')
        except Exception as e:
            print(f"❌ CaseID {caseid} failed: {e}")
            results.append({cond: None for cond in conditions})  # placeholder to keep rows aligned
    return pd.DataFrame(results)


def save_llm_results(y_pred, output_dir='output'):
    """Save raw LLM predictions to a timestamped Excel file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_name = os.path.join(output_dir, f"llm_res_{timestamp}.xlsx")
    os.makedirs(output_dir, exist_ok=True)
    y_pred.to_excel(output_name, index=False)
    return output_name


def compute_metrics(y_true, y_pred, conditions):
    """Compute a per-condition confusion matrix plus sensitivity/specificity."""
    records = []
    for cond in conditions:
        y_t = y_true[cond]
        y_p = y_pred[cond]     
        tn, fp, fn, tp = confusion_matrix(
            y_t, y_p, labels=["negative", "positive"]
        ).ravel()
        records.append({
            "condition": cond,
            "True Positive": tp,
            "False Negative": fn,
            "True Negative": tn,
            "False Positive": fp,
            "Sensitivity": tp / (tp + fn) if (tp + fn) else 0,
            "Specificity": tn / (tn + fp) if (tn + fp) else 0,
            "Check": len(y_t),
            "Positive Ground": tp + fn,
            "Negative Ground": tn + fp,
            "Ground Truth": len(y_t)
        })

    return pd.DataFrame(records)


def main():
    args = parse_args()

    data, conditions, info_cols = read_input_file(args.input)

    sample = data.head(20)  # pilot run on a small sample

    chain = build_chain(
        load_prompt(PROMPTPATH)
    )

    y_pred = predict_all(chain, sample, info_cols, conditions)

    try:
        llm_res = save_llm_results(y_pred)
        print(f"LLM results saved to: {llm_res}")
    except Exception as e:
        print(f'Failed to save LLM results: {e}')

    # Assumes labels are encoded as "negative"/"positive"
    y_true = sample[conditions].apply(lambda x: x.str.lower())

    try:
        result = compute_metrics(y_true, y_pred, conditions)
        print('✅Confusion Matrix computed')
    except Exception as e:
        print(f'Fail to compute matrix: {e}')

    try:
        cm_path = os.path.join("output", args.output)
        result.to_excel(cm_path, index=False)
        print('Matrix successfully downloaded!')
    except Exception as e:
        print(f'Fail to download matrix:{e}')


if __name__ == '__main__':
    main()
