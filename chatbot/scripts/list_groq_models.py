"""List the chat models your Groq API key can use right now (Groq retires models often).

Usage: .venv\\Scripts\\python.exe scripts\\list_groq_models.py
"""
import os
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
client = Groq(api_key=os.environ["GROQ_API_KEY"])
for m in sorted(client.models.list().data, key=lambda m: m.id):
    ctx = getattr(m, "context_window", "?")
    print(f"{m.id:55} owner={m.owned_by:15} context={ctx}")
