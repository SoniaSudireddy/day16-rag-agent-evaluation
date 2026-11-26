import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

models = client.models.list()

print("=" * 60)
print("AVAILABLE GROQ MODELS")
print("=" * 60)

for model in models.data:
    print(model.id)

print("=" * 60)