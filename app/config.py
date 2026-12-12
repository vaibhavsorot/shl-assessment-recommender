"""Runtime configuration, read from environment variables only."""
import os
from pathlib import Path


def _first_env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return default


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CATALOG_PATH = DATA_DIR / "shl_product_catalog.json"

# The contract allows only OPENAI_API_KEY, OPENAI_BASE_URL and PORT at runtime.
LLM_API_KEY = _first_env("OPENAI_API_KEY")
LLM_BASE_URL = _first_env("OPENAI_BASE_URL", default="https://api.openai.com/v1")
LLM_MODEL = "claude-haiku-5.5"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536

# Time budget. The evaluator times out each call at 30 s; we aim to answer well inside that.
REQUEST_BUDGET_S = 24.0
LLM_CALL_TIMEOUT_S = 13.0

MAX_RECOMMENDATIONS = 10
