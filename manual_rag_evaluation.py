import pandas as pd
from pathlib import Path

results = [
    {
        "Sample": "Sample 1",
        "Context Precision": "High",
        "Context Recall": "High",
        "Faithfulness": "High",
        "Answer Relevancy": "High",
        "Failure Source": "None"
    },
    {
        "Sample": "Sample 2",
        "Context Precision": "High",
        "Context Recall": "Low",
        "Faithfulness": "High",
        "Answer Relevancy": "Low",
        "Failure Source": "Retriever"
    },
    {
        "Sample": "Sample 3",
        "Context Precision": "High",
        "Context Recall": "High",
        "Faithfulness": "Low",
        "Answer Relevancy": "High",
        "Failure Source": "Generator"
    }
]

df = pd.DataFrame(results)

print("=" * 75)
print("DAY 16 - MANUAL RAG EVALUATION")
print("=" * 75)

print(df.to_string(index=False))

print("\nFAILURE ANALYSIS")
print("-" * 75)
print("Sample 1: Correct retrieval and generation.")
print("Sample 2: Retriever missed required information.")
print("Sample 3: Generator produced an unsupported answer.")

print("\nRECOMMENDATIONS")
print("-" * 75)
print("1. Improve document retrieval and context coverage.")
print("2. Ensure answers are grounded in retrieved context.")
print("3. Evaluate retrieval and generation independently.")

Path("outputs").mkdir(exist_ok=True)

df.to_csv(
    "outputs/manual_rag_evaluation.csv",
    index=False
)

print("\nResults saved successfully.")
print("File: outputs/manual_rag_evaluation.csv")
print("=" * 75)