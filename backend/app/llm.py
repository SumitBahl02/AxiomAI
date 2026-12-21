import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"
load_dotenv(_ENV_PATH)


def get_llm(json_mode: bool = False):
    """
    Return the configured chat LLM (Gemini when LLM_PROVIDER=gemini or
    GEMINI_API_KEY is set without explicit ollama, otherwise Ollama).
    """
    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    gemini_api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    temperature = float(os.getenv("TEMPERATURE", "0"))

    if gemini_api_key and provider != "ollama":
        kwargs = {
            "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            "google_api_key": gemini_api_key,
            "temperature": temperature,
        }
        if json_mode:
            kwargs["response_mime_type"] = "application/json"
        return ChatGoogleGenerativeAI(**kwargs)

    kwargs = {
        "model": os.getenv("OLLAMA_MODEL", "llama3.2:latest"),
        "temperature": temperature,
    }
    if json_mode:
        kwargs["format"] = "json"
    return ChatOllama(**kwargs)
