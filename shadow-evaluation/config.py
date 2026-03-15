"""
Configuration and Azure OpenAI client setup.

Set environment variables or create a .env file with your Azure OpenAI credentials.
"""

import os

from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv()

# --- Azure OpenAI Configuration ---
AZURE_ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]
AZURE_API_KEY = os.environ["AZURE_OPENAI_API_KEY"]
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

# --- Model Configuration ---
MODEL_BASELINE = os.getenv("MODEL_BASELINE", "gpt-4.1")
MODEL_CANDIDATE = os.getenv("MODEL_CANDIDATE", "gpt-5.1")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# --- Eval Configuration ---
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.92"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))

# --- System Prompt ---
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    (
        "You are the virtual assistant for Acme Corp. "
        "Respond in English, in a professional and concise manner. "
        "If you don't have a piece of information, say so clearly without making things up."
    ),
)

# --- Client ---
client = AzureOpenAI(
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
    api_version=AZURE_API_VERSION,
)
