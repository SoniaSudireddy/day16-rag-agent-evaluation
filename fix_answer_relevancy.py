
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import ResponseRelevancy
from ragas.run_config import RunConfig

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise SystemExit("Groq API key is missing.")

# Use an alternative model from your available model list
model = "qwen/qwen3.8-27b"

llm = LangchainLLMWrapper(
    ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0,
        max_retries=1,
        timeout=90
    )
)

embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
)

results_file = OUTPUT_DIR / "ragas_evaluation_results.csv"

df = pd.read_csv(results_file)

samples = [
    {
        "user_input": row["user_input"],
        "response": row["response"]
    }
    for _, row in df.iterrows()
]

dataset = EvaluationDataset.from_list(samples)

print("=" * 70)
print("DAY 16 - ANSWER RELEVANCY RETEST")
print("=" * 70)

print("Evaluation model:", model)
print("Total samples:", len(samples))

metric = ResponseRelevancy(strictness=1)

results = evaluate(
    dataset=dataset,
    metrics=[metric],
    llm=llm,
    embeddings=embeddings,
    run_config=RunConfig(
        timeout=180,
        max_retries=1,
        max_workers=1
    ),
    raise_exceptions=True
)

retest_df = results.to_pandas()

scores = retest_df[metric.name]

print("\nANSWER RELEVANCY RESULTS")
print("-" * 70)

for index, score in enumerate(scores, start=1):
    print(f"Sample {index}: {score:.4f}")

print(f"\nAverage answer relevancy: {scores.mean():.4f}")

if scores.isna().any():
    raise SystemExit(
        "Retest returned missing scores. Original report preserved."
    )

# Preserve original results before updating
df.to_csv(
    OUTPUT_DIR / "ragas_original_results.csv",
    index=False
)

df["answer_relevancy"] = scores.to_numpy()

df.to_csv(
    OUTPUT_DIR / "ragas_evaluation_results.csv",
    index=False
)

metric_columns = [
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall"
]

averages = df[metric_columns].mean()

averages.rename("Average Score").to_csv(
    OUTPUT_DIR / "ragas_metric_summary.csv",
    header=True
)

print("\nUPDATED METRIC SUMMARY")
print("-" * 70)
print(averages.round(4).to_string())

print("\nEVALUATION STATUS")
print("-" * 70)

valid = int(df[metric_columns].notna().sum().sum())
expected = len(df) * len(metric_columns)

print("Expected metric scores:", expected)
print("Valid metric scores:", valid)
print("Missing metric scores:", expected - valid)

print("\nOriginal results preserved.")
print("Updated results saved successfully.")

if valid == expected:
    print("RAGAS EVALUATION COMPLETED SUCCESSFULLY.")
else:
    print("RAGAS EVALUATION PARTIALLY COMPLETED.")

print("=" * 70)
