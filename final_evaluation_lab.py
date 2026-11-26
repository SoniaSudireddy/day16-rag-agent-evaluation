
from pathlib import Path
import xml.etree.ElementTree as ET
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
REPORT_DIR = BASE_DIR / "reports"

OUTPUT_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

required_files = [
    OUTPUT_DIR / "ragas_metric_summary.csv",
    OUTPUT_DIR / "agent_behavior_results.csv",
    OUTPUT_DIR / "agent_trajectory_results.csv",
    OUTPUT_DIR / "cross_functional_lab.csv",
    REPORT_DIR / "agent_regression.xml"
]

for file in required_files:
    if not file.exists():
        raise SystemExit(f"Missing required file: {file}")

# Load actual evaluation evidence
rag = pd.read_csv(
    OUTPUT_DIR / "ragas_metric_summary.csv",
    index_col=0
).iloc[:, 0]

agent = pd.read_csv(
    OUTPUT_DIR / "agent_behavior_results.csv"
)

trajectory = pd.read_csv(
    OUTPUT_DIR / "agent_trajectory_results.csv"
)

pairing = pd.read_csv(
    OUTPUT_DIR / "cross_functional_lab.csv"
)

# Read actual regression XML results
root = ET.parse(
    REPORT_DIR / "agent_regression.xml"
).getroot()

test_cases = list(root.iter("testcase"))

total_tests = len(test_cases)

failed_tests = sum(
    case.find("failure") is not None
    or case.find("error") is not None
    for case in test_cases
)

skipped_tests = sum(
    case.find("skipped") is not None
    for case in test_cases
)

passed_tests = (
    total_tests - failed_tests - skipped_tests
)

regression_rate = (
    passed_tests / total_tests
    if total_tests else 0
)


def boolean_rate(series):
    return (
        series.astype(str)
        .str.lower()
        .eq("true")
        .mean()
    )


# Consolidated evaluation metrics
metrics = [
    ("RAG", "Faithfulness",
     rag["faithfulness"], 0.90),

    ("RAG", "Answer Relevancy",
     rag["answer_relevancy"], 0.90),

    ("RAG", "Context Precision",
     rag["llm_context_precision_with_reference"], 0.90),

    ("RAG", "Context Recall",
     rag["context_recall"], 0.90),

    ("Agent", "Tool Selection",
     boolean_rate(agent["Tool Correct"]), 1.00),

    ("Agent", "Argument Accuracy",
     boolean_rate(agent["Arguments Correct"]), 1.00),

    ("Agent", "Efficiency",
     boolean_rate(agent["Efficient"]), 1.00),

    ("Agent", "Answer Correctness",
     boolean_rate(agent["Answer Correct"]), 1.00),

    ("Agent", "Task Success",
     boolean_rate(agent["Task Success"]), 1.00),

    ("Agent", "Overall Pass Rate",
     agent["Result"].eq("PASS").mean(), 1.00),

    ("Trajectory", "Strict Matching",
     boolean_rate(trajectory["Strict Match"]), 1.00),

    ("Trajectory", "Unordered Matching",
     boolean_rate(trajectory["Unordered Match"]), 1.00),

    ("Regression", "Test Pass Rate",
     regression_rate, 1.00)
]

df = pd.DataFrame(
    metrics,
    columns=[
        "Category",
        "Metric",
        "Actual Score",
        "Target Score"
    ]
)

df["Status"] = df.apply(
    lambda row: "PASS"
    if pd.notna(row["Actual Score"])
    and row["Actual Score"] + 1e-8 >= row["Target Score"]
    else "FAIL",
    axis=1
)

df["Score Gap"] = (
    df["Target Score"] - df["Actual Score"]
).clip(lower=0).round(4)

print("=" * 85)
print("DAY 16 - FINAL RAG AND AGENT EVALUATION LAB")
print("=" * 85)

print("\nCONSOLIDATED EVALUATION RESULTS")
print("-" * 85)

print(df.round(4).to_string(index=False))

total_metrics = len(df)
passed_metrics = int(df["Status"].eq("PASS").sum())
failed_metrics = total_metrics - passed_metrics

print("\nFINAL EVALUATION SUMMARY")
print("-" * 85)

print("Total metrics:", total_metrics)
print("Metrics meeting targets:", passed_metrics)
print("Metrics below targets:", failed_metrics)

print(
    f"Acceptance rate: "
    f"{passed_metrics / total_metrics * 100:.2f}%"
)

print("\nREGRESSION TEST SUMMARY")
print("-" * 85)

print("Total tests:", total_tests)
print("Passed:", passed_tests)
print("Failed:", failed_tests)
print("Skipped:", skipped_tests)

print(
    f"Regression pass rate: "
    f"{regression_rate * 100:.2f}%"
)

print("\nCROSS-FUNCTIONAL ISSUE SUMMARY")
print("-" * 85)

print("Total issues:", len(pairing))

print(
    "Issues requiring improvement:",
    int(
        pairing["Status"]
        .eq("NEEDS IMPROVEMENT")
        .sum()
    )
)

print("\nTRAJECTORY EVALUATION LIMITATION")
print("-" * 85)

print(
    "Both strict and unordered matching passed "
    "in the original evaluation."
)

print(
    "Reordered calls were grouped in a single "
    "assistant message."
)

print(
    "Sequential order sensitivity requires "
    "additional validation."
)

print("\nRELEASE READINESS")
print("-" * 85)

release_status = "NOT READY"

print("Release status:", release_status)
print("Local regression tests: Verified")
print("GitHub Actions execution: Pending")
print("Production validation: Pending")

print("\nRECOMMENDATIONS")
print("-" * 85)

recommendations = [
    "Improve RAG answer grounding.",
    "Improve retrieval coverage.",
    "Improve answer relevancy.",
    "Correct agent tool routing.",
    "Validate agent arguments.",
    "Remove unnecessary tool calls.",
    "Verify sequential trajectory matching.",
    "Execute GitHub Actions CI pipeline.",
    "Retest against acceptance criteria."
]

for index, recommendation in enumerate(
    recommendations, start=1
):
    print(f"{index}. {recommendation}")

# Save consolidated CSV
csv_file = OUTPUT_DIR / "final_evaluation_results.csv"

df.to_csv(csv_file, index=False)

# Save final text report
report_file = REPORT_DIR / "final_evaluation_report.txt"

report = f"""
DAY 16 - FINAL EVALUATION REPORT

CONSOLIDATED METRICS

{df.round(4).to_string(index=False)}

SUMMARY

Total metrics: {total_metrics}
Metrics meeting targets: {passed_metrics}
Metrics below targets: {failed_metrics}

Regression tests: {passed_tests}/{total_tests} passed
Regression pass rate: {regression_rate * 100:.2f}%

Release status: {release_status}

LIMITATIONS

Agent behavior and regression tests use simulated agents.
Answer relevancy uses a different evaluation model.
Sequential trajectory matching requires further validation.
GitHub Actions execution is pending.
Production improvements have not been verified.

RECOMMENDATIONS

"""

report += "\n".join(
    f"{i}. {item}"
    for i, item in enumerate(recommendations, 1)
)

report_file.write_text(
    report,
    encoding="utf-8"
)

print("\nGENERATED FILES")
print("-" * 85)

print("outputs/final_evaluation_results.csv")
print("reports/final_evaluation_report.txt")

print("\nFINAL EVALUATION LAB COMPLETED.")
print("=" * 85)
