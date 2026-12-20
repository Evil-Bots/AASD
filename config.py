import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv(override=True)


@dataclass(frozen=True)
class SystemConfig:
    # Local SPADE
    ORCHESTRATOR_JID: str = "orchestrator@localhost"
    EXTRACTOR_JID: str = "extractor@localhost"
    ANALYST_JID: str = "analyst@localhost"
    QUESTION_CREATOR_JID: str = "question_creator@localhost"
    AGENT_PASSWORD: str = "evilbots123"

    # LLM
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")  # Options: "ollama", "gemini"
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
    OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


config = SystemConfig()
