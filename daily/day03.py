import os
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = (
    "What is generative AI? Answer in one line.",
    "Explain an AI agent in simple language with one example.",
    "Write a short Python function to check if a number is even.",
)


def required_setting(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise ValueError(f"{name} is missing from the project .env file.")
    return value


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")

    groq_api_key = required_setting("GROQ_API_KEY")
    large_model = required_setting("GROQ_LARGE_MODEL")
    small_model = required_setting("GROQ_SMALL_MODEL")
    ollama_model = os.getenv("OLLAMA_MODEL", "llama3.2")

    models = (
        (
            f"Groq large ({large_model})",
            ChatGroq(model=large_model, groq_api_key=groq_api_key, temperature=0),
        ),
        (
            f"Groq small ({small_model})",
            ChatGroq(model=small_model, groq_api_key=groq_api_key, temperature=0),
        ),
        (
            f"Ollama local ({ollama_model})",
            ChatOllama(model=ollama_model, temperature=0),
        ),
    )

    for model_name, model in models:
        print(f"\n{'=' * 72}\n{model_name}\n{'=' * 72}")
        for prompt in PROMPTS:
            start_time = time.perf_counter()
            response = model.invoke(prompt)
            elapsed_seconds = time.perf_counter() - start_time

            print(f"\nPrompt: {prompt}")
            print(f"Response time: {elapsed_seconds:.2f} seconds")
            print(f"Answer:\n{response.content}")


if __name__ == "__main__":
    main()
