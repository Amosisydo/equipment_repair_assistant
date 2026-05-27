import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
DB_DIR = BASE_DIR / "db"
KNOWLEDGE_FILE = KNOWLEDGE_DIR / "equipment_fault.txt"
DB_PATH = DB_DIR / "repair_log.db"

# Flask
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "true").lower() == "true"

# ChromaDB
CHROMA_PERSIST_DIR = str(BASE_DIR / ".chroma_db")
COLLECTION_NAME = "equipment_faults"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# LLM — supports OpenAI API and Ollama
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")  # or "ollama"
LLM_API_KEY = os.getenv("LLM_API_KEY", "sk-placeholder")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))

# RAG
RAG_TOP_K = 3
RAG_SCORE_THRESHOLD = 0.4

# Dialogue
MAX_HISTORY_TURNS = 10
REQUIRED_FAULT_FIELDS = [
    "equipment_name",
    "fault_description",
    "location",
    "reporter",
]
OPTIONAL_FAULT_FIELDS = ["contact", "equipment_number", "fault_level"]

INTENT_LABELS = {
    "report_fault": "报修故障",
    "query_status": "查询进度",
    "ask_knowledge": "设备咨询",
    "greeting": "问候",
    "other": "其他",
}
