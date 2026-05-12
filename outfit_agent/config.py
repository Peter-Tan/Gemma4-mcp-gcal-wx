import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GEMMA_MODEL_PATH = os.environ.get(
    "GEMMA_MODEL_PATH",
    r"C:\vscode\nlp\Gemma4\gemma4_e4b_model",
)

OPENWEATHERMAP_API_KEY = os.environ.get("OPENWEATHERMAP_API_KEY", "")
GCP_OAUTH_CREDENTIALS = os.environ.get(
    "GOOGLE_OAUTH_CREDENTIALS",
    str(PROJECT_ROOT / "credentials" / "gcp_oauth.json"),
)

SQLITE_DB_PATH = PROJECT_ROOT / "data" / "outfit_log.sqlite"
LOG_DIR = PROJECT_ROOT / "logs"

TIMEZONE = "Asia/Taipei"
MAX_TOOL_ROUNDS = 10
MAX_TOAST_CHARS = 350
MAX_RETRY_ATTEMPTS = 5
RETRY_BASE_DELAY = 30.0
