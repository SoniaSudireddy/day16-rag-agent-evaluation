import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(env_path, override=True)

api_key = os.getenv("GROQ_API_KEY")
model = os.getenv("GROQ_MODEL")

if not api_key:
    raise ValueError("Groq API key is missing.")

client = Groq(api_key=api_key)

try:
    print("AVAILABLE GROQ MODELS")
    print("-" * 60)

    models = client.models.list()
    available = [m.id for m in models.data]

    for name in available:
        print(name)

    print("-" * 60)
    print("Selected model:", model)

    if model not in available:
        print("Selected model is unavailable.")
        raise SystemExit(1)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Reply only with SUCCESS"
            }
        ]
    )

    print("API connection successful!")
    print("Response:", response.choices[0].message.content)

except Exception as e:
    print("API connection failed.")
    print("Error:", e)