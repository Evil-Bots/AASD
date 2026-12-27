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
    DEDUPLICATOR_JID: str = "deduplicator@localhost"
    VERIFIER_JID: str = "verifier@localhost"
    AGENT_PASSWORD: str = "evilbots123"

    # DEDUPLICATOR: threshold θ - sameMeaning(q1, q2) <=> cos(emb(q1), emb(q2)) >= θ
    # Calibrated with gemini-embedding-001: different questions reached 0.951, rephrased duplicates 0.955-1.0.
    # 0.96 keeps different questions apart; a few loose paraphrases stay as separate questions (safe for F9).
    DEDUP_SIMILARITY_THRESHOLD: float = float(os.getenv("DEDUP_SIMILARITY_THRESHOLD", "0.96"))
    # VERIFIER: minimal similarity for a trustedSources fragment to count as "Trusted source found"
    TRUSTED_SOURCE_MIN_SIMILARITY: float = float(os.getenv("TRUSTED_SOURCE_MIN_SIMILARITY", "0.65"))

    # LLM
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "gemini")  # Options: "ollama", "gemini"
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5vl:7b")
    OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

    # Embeddings (DEDUPLICATOR: FindSemanticDuplicates, VERIFIER: trusted source lookup)
    GEMINI_EMBEDDING_MODEL: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    OLLAMA_EMBEDDING_MODEL: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "bge-m3")


config = SystemConfig()
