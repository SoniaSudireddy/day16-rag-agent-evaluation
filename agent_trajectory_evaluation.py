
import json
from pathlib import Path

import pandas as pd

from agentevals.trajectory.match import (
    create_trajectory_match_evaluator
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def tool_call(name, args, call_id):
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args)
        }
    }


def create_trace(request, calls):
    return [
        {
            "role": "user",
            "content": request
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": calls
        }
    ]


# Create trajectory evaluators
strict_evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="strict"
)

unordered_evaluator = create_trajectory_match_evaluator(
    trajectory_match_mode="unordered"
)


# Booking request 1
request1 = (
    "Search flights from Hyderabad to Delhi "
    "and book flight AI101."
)

search_delhi = tool_call(
    "search_flights",
    {
        "source": "Hyderabad",
        "destination": "Delhi",
        "date": "2026-12-10"
    },
    "call_1"
)

book_flight = tool_call(
    "book_flight",
    {
        "flight_id": "AI101",
        "passenger": "Test User"
    },
    "call_2"
)


# Booking request 2
request2 = (
    "Search flights from Hyderabad to Delhi "
    "and Mumbai."
)

search_mumbai = tool_call(
    "search_flights",
    {
        "source": "Hyderabad",
        "destination": "Mumbai",
        "date": "2026-12-10"
    },
    "call_3"
)


# Simulated expected and actual trajectories
test_cases = [
    {
        "Test": "TR01",
        "Request": request1,
        "Expected": [search_delhi, book_flight],
        "Actual": [search_delhi, book_flight]
    },
    {
        "Test": "TR02",
        "Request": request2,
        "Expected": [search_delhi, search_mumbai],
        "Actual": [search_mumbai, search_delhi]
    }
]

results = []

print("=" * 75)
print("DAY 16 - AGENT TRAJECTORY EVALUATION")
print("=" * 75)

for case in test_cases:

    expected_trace = create_trace(
        case["Request"],
        case["Expected"]
    )

    actual_trace = create_trace(
        case["Request"],
        case["Actual"]
    )

    strict_result = strict_evaluator(
        outputs=actual_trace,
        reference_outputs=expected_trace
    )

    unordered_result = unordered_evaluator(
        outputs=actual_trace,
        reference_outputs=expected_trace
    )

    strict_pass = bool(strict_result["score"])
    unordered_pass = bool(unordered_result["score"])

    expected_tools = [
        call["function"]["name"]
        for call in case["Expected"]
    ]

    actual_tools = [
        call["function"]["name"]
        for call in case["Actual"]
    ]

    print("\nTEST:", case["Test"])
    print("-" * 75)

    print("Request:", case["Request"])

    print("\nExpected trajectory:")
    for call in case["Expected"]:
        print(
            call["function"]["name"],
            call["function"]["arguments"]
        )

    print("\nActual trajectory:")
    for call in case["Actual"]:
        print(
            call["function"]["name"],
            call["function"]["arguments"]
        )

    print(
        "\nStrict matching:",
        "PASS" if strict_pass else "FAIL"
    )

    print(
        "Unordered matching:",
        "PASS" if unordered_pass else "FAIL"
    )

    results.append({
        "Test": case["Test"],
        "Request": case["Request"],
        "Expected Trajectory": json.dumps(case["Expected"]),
        "Actual Trajectory": json.dumps(case["Actual"]),
        "Strict Match": strict_pass,
        "Unordered Match": unordered_pass,
        "Expected Steps": len(expected_tools),
        "Actual Steps": len(actual_tools)
    })


df = pd.DataFrame(results)

print("\n" + "=" * 75)
print("TRAJECTORY EVALUATION SUMMARY")
print("=" * 75)

print(
    df[
        [
            "Test",
            "Strict Match",
            "Unordered Match",
            "Expected Steps",
            "Actual Steps"
        ]
    ].to_string(index=False)
)

strict_rate = df["Strict Match"].mean() * 100
unordered_rate = df["Unordered Match"].mean() * 100

print(f"\nStrict match rate: {strict_rate:.2f}%")
print(f"Unordered match rate: {unordered_rate:.2f}%")

print("\nFAILURE ANALYSIS")
print("-" * 75)

print("TR01: Expected and actual trajectories match.")
print("TR02: Independent search calls are reordered.")
print("Strict matching detects the order difference.")
print("Unordered matching permits independent reordering.")

print("\nRECOMMENDATIONS")
print("-" * 75)

print("1. Use strict matching for dependent operations.")
print("2. Use unordered matching for independent operations.")
print("3. Validate tool names and arguments.")
print("4. Prevent missing or unnecessary tool calls.")

output_file = (
    OUTPUT_DIR / "agent_trajectory_results.csv"
)

df.to_csv(output_file, index=False)

trace_file = (
    OUTPUT_DIR / "agent_trajectory_traces.json"
)

trace_file.write_text(
    json.dumps(test_cases, indent=4),
    encoding="utf-8"
)

print("\nResults saved successfully.")
print("File:", output_file)
print("Trace file:", trace_file)

print("=" * 75)
