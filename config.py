import os
from pathlib import Path

from dotenv import load_dotenv

APP = Path(__file__).resolve().parent
ROOT = APP.parent
load_dotenv(APP / ".env")

DB_PATH = APP / "data" / "fraud.db"
CHROMA_DIR = APP / "data" / "chroma"
PLAYBOOK = APP / "playbook.md"

ALARMS_CSV = ROOT / "All_Pred_fraud_with_reason_code.csv"
FEATURE_CSV = ROOT / "Feature Explanation.csv"
INFERENCE_PY = ROOT / "bell_inference_v7.1 1_actual_latest 1.py"
FALSE_ALARM_CSV = ROOT / "Support_All_transactions_Extract_FP_false_alarms.csv"

# Order history used for link analysis and precedent cases
ORDER_FILES = [
    ROOT / "merged_orders_2025.csv",
    ROOT / "sub_frd_ato_frd_records.csv",
    FALSE_ALARM_CSV,
    *sorted((ROOT / "POC Sample Files").glob("*.csv")),
]

LLM_BASE_URL = os.getenv("LLM_BASE_URL") or None
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
MAX_FRAUD_CASES = int(os.getenv("MAX_FRAUD_CASES", "5000"))
