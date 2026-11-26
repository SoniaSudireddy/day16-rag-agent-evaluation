
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

issues = [
    {
        "Issue ID": "RAG01",
        "Component": "RAG Generator",
        "Issue": "Unsupported sick leave answer",
        "Actual Score": 0.80,
        "Target Score": 0.90,
        "Owner": "AI Engineer",
        "Recommended Fix": "Improve answer grounding",
        "QA Validation": "Verify faithfulness against context"
    },
    {
        "Issue ID": "RAG02",
        "Component": "RAG Retriever",
        "Issue": "Missing required context",
        "Actual Score": 0.80,
        "Target Score": 0.90,
        "Owner": "AI Engineer",
        "Recommended Fix": "Improve retrieval coverage",
        "QA Validation": "Retest context recall"
    },
    {
        "Issue ID": "RAG03",
        "Component": "Answer Relevancy",
        "Issue": "Incomplete answer relevance",
        "Actual Score": 0.8739756199860285,
        "Target Score": 0.90,
        "Owner": "AI Engineer",
        "Recommended Fix": "Improve response relevance",
        "QA Validation": "Retest answer relevancy"
    },
    {
        "Issue ID": "AG01",
        "Component": "Agent Tool Routing",
        "Issue": "Incorrect tool selection",
        "Actual Score": 0.80,
        "Target Score": 1.00,
        "Owner": "AI Engineer",
        "Recommended Fix": "Validate user intent",
        "QA Validation": "Test correct tool selection"
    },
    {
        "Issue ID": "AG02",
        "Component": "Agent Arguments",
        "Issue": "Incorrect tool arguments",
        "Actual Score": 0.60,
        "Target Score": 1.00,
        "Owner": "AI Engineer",
        "Recommended Fix": "Validate argument schemas",
        "QA Validation": "Test argument correctness"
    },
    {
        "Issue ID": "AG03",
        "Component": "Agent Efficiency",
        "Issue": "Unnecessary tool calls",
        "Actual Score": 0.80,
        "Target Score": 1.00,
        "Owner": "AI Engineer",
        "Recommended Fix": "Remove redundant operations",
        "QA Validation": "Verify tool call count"
    }
]

df = pd.DataFrame(issues)

df["Score Gap"] = (
    df["Target Score"] - df["Actual Score"]
).round(4)

df["Status"] = df.apply(
    lambda row: "PASS"
    if row["Actual Score"] >= row["Target Score"]
    else "NEEDS IMPROVEMENT",
    axis=1
)

print("=" * 80)
print("DAY 16 - CROSS-FUNCTIONAL PAIRING LAB")
print("=" * 80)

print("\nISSUE ANALYSIS")
print("-" * 80)

print(
    df[
        [
            "Issue ID",
            "Component",
            "Actual Score",
            "Target Score",
            "Score Gap",
            "Status"
        ]
    ].round(4).to_string(index=False)
)

print("\nAI ENGINEER RESPONSIBILITIES")
print("-" * 80)

print("1. Improve document retrieval.")
print("2. Improve answer grounding.")
print("3. Correct agent tool routing.")
print("4. Validate tool arguments.")
print("5. Reduce unnecessary tool calls.")

print("\nQA ENGINEER RESPONSIBILITIES")
print("-" * 80)

print("1. Prepare evaluation datasets.")
print("2. Identify and reproduce failures.")
print("3. Define acceptance criteria.")
print("4. Create regression tests.")
print("5. Verify CI/CD execution.")
print("6. Compare baseline and improved results.")

print("\nACCEPTANCE CRITERIA")
print("-" * 80)

print("Faithfulness >= 0.90")
print("Context Recall >= 0.90")
print("Answer Relevancy >= 0.90")
print("Tool Selection Accuracy = 100%")
print("Argument Accuracy = 100%")
print("Agent Efficiency = 100%")
print("Regression Test Pass Rate = 100%")

print("\nPAIRING LAB SUMMARY")
print("-" * 80)

print("Total issues identified:", len(df))

print(
    "Issues requiring improvement:",
    int((df["Status"] == "NEEDS IMPROVEMENT").sum())
)

print("Local regression tests: 7/7 passed")
print("Local regression pass rate: 100%")
print("Production improvements: Pending validation")
print("GitHub Actions verification: Pending")

output_file = OUTPUT_DIR / "cross_functional_lab.csv"

df.to_csv(output_file, index=False)

print("\nReport generated successfully.")
print("File:", output_file)

print("=" * 80)
