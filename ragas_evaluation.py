
import os
import warnings
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from ragas import EvaluationDataset, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.run_config import RunConfig

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

# Suppress non-blocking deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Project paths
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# Load environment variables
load_dotenv(BASE_DIR / ".env", override=True)

api_key = os.getenv("GROQ_API_KEY", "").strip()
model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip()

if not api_key or not api_key.startswith("gsk_"):
    raise SystemExit("ERROR: Valid Groq API key is required.")

print("=" * 75)
print("DAY 16 - AUTOMATED RAGAS EVALUATION")
print("=" * 75)

print("Evaluation model:", model)

# Verify Groq API connection
try:
    client = Groq(
        api_key=api_key,
        timeout=30,
        max_retries=0
    )

    available_models = [
        item.id for item in client.models.list().data
    ]

    if model not in available_models:
        raise ValueError(
            f"Selected model is unavailable: {model}"
        )

    connection_test = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Reply only with SUCCESS"
            }
        ]
    )

    print("Groq API connection successful!")
    print(
        "API response:",
        connection_test.choices[0].message.content
    )

except Exception as error:
    print("Groq API connection failed.")
    print("Error:", error)
    raise SystemExit(1)

# Configure Groq LLM
llm = LangchainLLMWrapper(
    ChatGroq(
        model=model,
        api_key=api_key,
        temperature=0,
        max_retries=1,
        timeout=90
    )
)

# Configure local Hugging Face embeddings
print("\nLoading embedding model...")

embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
)

print("Embedding model loaded successfully.")

# Create five evaluation samples
samples = [
    {
        "user_input":
            "How many annual leave days are provided?",

        "retrieved_contexts": [
            "Employees receive 20 annual leave days per year."
        ],

        "response":
            "Employees receive 20 annual leave days.",

        "reference":
            "Employees receive 20 annual leave days."
    },
    {
        "user_input":
            "How many sick leave days are provided?",

        "retrieved_contexts": [
            "Employees receive 10 sick leave days per year."
        ],

        "response":
            "Employees receive 15 sick leave days.",

        "reference":
            "Employees receive 10 sick leave days."
    },
    {
        "user_input":
            "How many annual and sick leave days are provided?",

        "retrieved_contexts": [
            "Employees receive 20 annual leave days."
        ],

        "response":
            "Employees receive 20 annual leave days.",

        "reference":
            "Employees receive 20 annual leave days "
            "and 10 sick leave days."
    },
    {
        "user_input":
            "What is the probation period?",

        "retrieved_contexts": [
            "The company cafeteria opens at 9 AM.",
            "The employee probation period is 6 months."
        ],

        "response":
            "The probation period is 6 months.",

        "reference":
            "The probation period is 6 months."
    },
    {
        "user_input":
            "What is the work-from-home policy?",

        "retrieved_contexts": [
            "Employees may work from home twice per week."
        ],

        "response":
            "Employees may work from home twice per week.",

        "reference":
            "Employees may work from home twice per week."
    }
]

# Create RAGAS evaluation dataset
dataset = EvaluationDataset.from_list(samples)

# Define evaluation metrics
metrics = [
    Faithfulness(),
    ResponseRelevancy(),
    LLMContextPrecisionWithReference(),
    LLMContextRecall()
]

print("\nDATASET INFORMATION")
print("-" * 75)
print("Total evaluation samples:", len(samples))
print("Total evaluation metrics:", len(metrics))
print("Total evaluation jobs:", len(samples) * len(metrics))

print("\nMETRICS")
print("-" * 75)
print("1. Faithfulness")
print("2. Answer Relevancy")
print("3. Context Precision")
print("4. Context Recall")

# Configure evaluation
run_config = RunConfig(
    timeout=180,
    max_retries=2,
    max_wait=30,
    max_workers=1
)

# Run automated evaluation
print("\nRunning RAGAS evaluation...\n")

try:
    results = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
        raise_exceptions=False
    )

except Exception as error:
    print("\nRAGAS evaluation failed.")
    print("Error:", error)
    raise SystemExit(1)

# Convert results to DataFrame
df = results.to_pandas()

# Identify metric columns
metric_columns = [metric.name for metric in metrics]

available_columns = [
    column for column in metric_columns
    if column in df.columns
]

# Display individual results
print("\n" + "=" * 75)
print("RAGAS EVALUATION RESULTS")
print("=" * 75)

display_columns = [
    column for column in
    ["user_input"] + available_columns
    if column in df.columns
]

print(
    df[display_columns]
    .round(4)
    .to_string(index=False)
)

# Save individual evaluation results
results_file = OUTPUT_DIR / "ragas_evaluation_results.csv"

df.to_csv(results_file, index=False)

# Calculate average metric scores
print("\nAVERAGE METRIC SCORES")
print("-" * 75)

if not available_columns:
    print("ERROR: No metric columns were returned.")
    raise SystemExit(1)

averages = df[available_columns].mean()

for metric_name, score in averages.items():
    print(f"{metric_name:40s}: {score:.4f}")

# Save summary
summary_file = OUTPUT_DIR / "ragas_metric_summary.csv"

averages.rename("Average Score").to_csv(
    summary_file,
    header=True
)

# Check missing or failed scores
failed_scores = int(
    df[available_columns].isna().sum().sum()
)

expected_scores = len(samples) * len(metrics)

valid_scores = int(
    df[available_columns].notna().sum().sum()
)

print("\nEVALUATION STATUS")
print("-" * 75)
print("Expected metric scores:", expected_scores)
print("Valid metric scores:", valid_scores)
print("Failed or missing scores:", failed_scores)

# Identify lowest-scoring metric
valid_averages = averages.dropna()

print("\nLOWEST SCORING METRIC")
print("-" * 75)

if not valid_averages.empty:
    lowest_metric = valid_averages.idxmin()
    lowest_score = valid_averages.min()

    print("Metric:", lowest_metric)
    print(f"Score: {lowest_score:.4f}")

    explanations = {
        "faithfulness":
            "Some generated answers are not supported "
            "by the retrieved context.",

        "answer_relevancy":
            "Some responses do not fully address "
            "the user question.",

        "llm_context_precision_with_reference":
            "Retrieved context contains irrelevant "
            "or poorly ranked information.",

        "context_recall":
            "The retriever missed information required "
            "to answer the question."
    }

    print(
        "Possible explanation:",
        explanations.get(
            lowest_metric,
            "Review the individual evaluation results."
        )
    )

else:
    print("No valid metric scores were returned.")

# Expected failure analysis for designed samples
print("\nDESIGNED SAMPLE FAILURE ANALYSIS")
print("-" * 75)

print("Sample 1: Correct retrieval and generation.")
print("Sample 2: Generator produced an incorrect answer.")
print("Sample 3: Retriever missed sick leave information.")
print("Sample 4: Irrelevant context was ranked first.")
print("Sample 5: Correct retrieval and generation.")

# Recommendations
print("\nRECOMMENDATIONS")
print("-" * 75)

print("1. Improve retrieval coverage and ranking.")
print("2. Remove irrelevant retrieved context.")
print("3. Ground generated answers in retrieved documents.")
print("4. Investigate low-scoring evaluation samples.")
print("5. Retest after applying improvements.")

# Output files
print("\nGENERATED FILES")
print("-" * 75)

print("outputs/ragas_evaluation_results.csv")
print("outputs/ragas_metric_summary.csv")

print("\n" + "=" * 75)

if valid_scores == expected_scores:
    print("RAGAS EVALUATION COMPLETED SUCCESSFULLY.")

elif valid_scores > 0:
    print("RAGAS EVALUATION PARTIALLY COMPLETED.")
    print("Some metric scores require retesting.")

else:
    print("RAGAS EVALUATION FAILED.")
    print("No valid metric scores were generated.")

print("=" * 75)

if valid_scores != expected_scores:
    raise SystemExit(1)
