
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Simulated booking agent test cases
test_cases = [
    {
        "Test": "TC01",
        "Request": "Search flights from Hyderabad to Delhi",
        "Expected Tool": "search_flights",
        "Actual Tool": "search_flights",
        "Expected Args": {
            "source": "Hyderabad",
            "destination": "Delhi",
            "date": "2026-12-10"
        },
        "Actual Args": {
            "source": "Hyderabad",
            "destination": "Delhi",
            "date": "2026-12-10"
        },
        "Expected Steps": 1,
        "Actual Steps": 1,
        "Expected Answer": "Flights found",
        "Actual Answer": "Flights found"
    },
    {
        "Test": "TC02",
        "Request": "Book flight AI101",
        "Expected Tool": "book_flight",
        "Actual Tool": "book_flight",
        "Expected Args": {
            "flight_id": "AI101",
            "passenger": "Test User"
        },
        "Actual Args": {
            "flight_id": "AI101",
            "passenger": "Test User"
        },
        "Expected Steps": 1,
        "Actual Steps": 1,
        "Expected Answer": "Booking confirmed",
        "Actual Answer": "Booking confirmed"
    },
    {
        "Test": "TC03",
        "Request": "Cancel booking BK1001",
        "Expected Tool": "cancel_booking",
        "Actual Tool": "book_flight",
        "Expected Args": {
            "booking_id": "BK1001"
        },
        "Actual Args": {
            "flight_id": "AI101",
            "passenger": "Test User"
        },
        "Expected Steps": 1,
        "Actual Steps": 1,
        "Expected Answer": "Booking cancelled",
        "Actual Answer": "Booking confirmed"
    },
    {
        "Test": "TC04",
        "Request": "Search flights to Mumbai",
        "Expected Tool": "search_flights",
        "Actual Tool": "search_flights",
        "Expected Args": {
            "source": "Hyderabad",
            "destination": "Mumbai",
            "date": "2026-12-12"
        },
        "Actual Args": {
            "source": "Hyderabad",
            "destination": "Delhi",
            "date": "2026-12-12"
        },
        "Expected Steps": 1,
        "Actual Steps": 1,
        "Expected Answer": "Mumbai flights found",
        "Actual Answer": "Delhi flights found"
    },
    {
        "Test": "TC05",
        "Request": "Cancel booking BK1002",
        "Expected Tool": "cancel_booking",
        "Actual Tool": "cancel_booking",
        "Expected Args": {
            "booking_id": "BK1002"
        },
        "Actual Args": {
            "booking_id": "BK1002"
        },
        "Expected Steps": 1,
        "Actual Steps": 3,
        "Expected Answer": "Booking cancelled",
        "Actual Answer": "Booking cancelled"
    }
]

results = []

for case in test_cases:

    tool_correct = (
        case["Expected Tool"] == case["Actual Tool"]
    )

    args_correct = (
        case["Expected Args"] == case["Actual Args"]
    )

    efficient = (
        case["Actual Steps"] <= case["Expected Steps"]
    )

    answer_correct = (
        case["Expected Answer"] == case["Actual Answer"]
    )

    task_success = (
        tool_correct and args_correct and answer_correct
    )

    overall_pass = task_success and efficient

    results.append({
        "Test": case["Test"],
        "Request": case["Request"],
        "Expected Tool": case["Expected Tool"],
        "Actual Tool": case["Actual Tool"],
        "Tool Correct": tool_correct,
        "Arguments Correct": args_correct,
        "Efficient": efficient,
        "Answer Correct": answer_correct,
        "Task Success": task_success,
        "Expected Steps": case["Expected Steps"],
        "Actual Steps": case["Actual Steps"],
        "Result": "PASS" if overall_pass else "FAIL"
    })

df = pd.DataFrame(results)

print("=" * 85)
print("DAY 16 - AGENT BEHAVIOR EVALUATION")
print("=" * 85)

columns = [
    "Test",
    "Tool Correct",
    "Arguments Correct",
    "Efficient",
    "Answer Correct",
    "Task Success",
    "Result"
]

print(df[columns].to_string(index=False))

print("\nEVALUATION SUMMARY")
print("-" * 85)

metrics = [
    "Tool Correct",
    "Arguments Correct",
    "Efficient",
    "Answer Correct",
    "Task Success"
]

for metric in metrics:
    score = df[metric].mean() * 100
    print(f"{metric:25s}: {score:.2f}%")

passed = int((df["Result"] == "PASS").sum())
failed = int((df["Result"] == "FAIL").sum())

print("\nTEST EXECUTION STATUS")
print("-" * 85)
print("Total test cases:", len(df))
print("Passed:", passed)
print("Failed:", failed)
print(f"Overall pass rate: {passed / len(df) * 100:.2f}%")
print(f"Average steps: {df['Actual Steps'].mean():.2f}")

print("\nFAILURE ANALYSIS")
print("-" * 85)

for row in results:

    if row["Result"] == "FAIL":

        reasons = []

        if not row["Tool Correct"]:
            reasons.append("Incorrect tool selection")

        if not row["Arguments Correct"]:
            reasons.append("Incorrect tool arguments")

        if not row["Efficient"]:
            reasons.append("Unnecessary tool calls")

        if not row["Answer Correct"]:
            reasons.append("Incorrect final answer")

        print(
            row["Test"] + ": " + ", ".join(reasons)
        )

print("\nRECOMMENDATIONS")
print("-" * 85)
print("1. Improve agent tool routing.")
print("2. Validate tool arguments before execution.")
print("3. Prevent unnecessary tool calls.")
print("4. Verify final responses against expected outcomes.")
print("5. Add regression tests for failed scenarios.")

output_file = OUTPUT_DIR / "agent_behavior_results.csv"

df.to_csv(output_file, index=False)

print("\nResults saved successfully.")
print("File:", output_file)
print("=" * 85)
