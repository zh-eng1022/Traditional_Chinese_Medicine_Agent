import os
from dotenv import load_dotenv

#读取.env
load_dotenv()


def _csv_env(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


def _bool_env(name: str, default: bool = False) -> bool:
    fallback = "true" if default else "false"
    return os.getenv(name, fallback).strip().lower() in {"1", "true", "yes", "on"}

class Settings:
    def __init__(self):
        self.DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./tcm_agent.db")
        self.FRONTEND_DEV_URL: str = os.getenv("FRONTEND_DEV_URL", "http://127.0.0.1:3000")
        self.CORS_ORIGINS: list[str] = _csv_env(
            "CORS_ORIGINS",
            f"{self.FRONTEND_DEV_URL},http://localhost:3000",
        )
        self.LOCAL_MODEL_BASE_URL: str = os.getenv("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:8001")
        self.LOCAL_MODEL_NAME: str = os.getenv("LOCAL_MODEL_NAME", "lmms-lab/LLaVA-Video-7B-Qwen2")
        self.LOCAL_MODEL_TIMEOUT: float = float(os.getenv("LOCAL_MODEL_TIMEOUT", "180"))
        self.RAG_MODEL_NAME: str = os.getenv("RAG_MODEL_NAME", "BAAI/bge-small-zh-v1.5")
        self.RAG_DEVICE: str = os.getenv("RAG_DEVICE", "cpu")
        self.RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "3"))
        self.RAG_RETRIEVAL_K: int = int(os.getenv("RAG_RETRIEVAL_K", "20"))
        self.RAG_FINAL_K: int = int(os.getenv("RAG_FINAL_K", str(self.RAG_TOP_K)))
        self.RAG_RRF_K: int = int(os.getenv("RAG_RRF_K", "60"))
        self.RAG_MAX_DISTANCE: float = float(os.getenv("RAG_MAX_DISTANCE", "1.5"))
        self.RAG_ENABLE_RERANKER: bool = _bool_env("RAG_ENABLE_RERANKER", False)
        self.RAG_RERANKER_MODEL: str = os.getenv(
            "RAG_RERANKER_MODEL",
            "BAAI/bge-reranker-base",
        )
        self.RAG_RERANKER_DEVICE: str = os.getenv("RAG_RERANKER_DEVICE", "cpu")
        self.MAX_HISTORY_MESSAGES: int = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
        self.MAX_IMAGE_BYTES: int = int(os.getenv("MAX_IMAGE_BYTES", str(10 * 1024 * 1024)))
        self.MAX_IMAGE_PIXELS: int = int(os.getenv("MAX_IMAGE_PIXELS", "20000000"))
        self.RISK_NOTICE: str = os.getenv(
            "RISK_NOTICE",
            "本系统仅提供健康信息参考，不能替代执业医师的诊断与治疗。",
        )



#instance化
settings = Settings()
