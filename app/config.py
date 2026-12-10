"""
Loads FaqRoute settings from .env (API key, models, FAQ paths, Chroma).
Java analogue: @ConfigurationProperties.
HR and Tech each have a FAQ file and a Chroma collection (not a .npz file).
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    OPENAI_API_KEY: str
    OPENAI_BASE_URL: str = "https://api.groq.com/openai/v1"
    OPENAI_MODEL: str = "qwen/qwen3.8-27b"

    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    TOP_K: int = 3

    INPUT_COST_PER_1M: float = 0.0
    OUTPUT_COST_PER_1M: float = 0.0

    HR_FAQ_PATH: str = str(BASE_DIR / "data" / "hr_faqs.txt")
    TECH_FAQ_PATH: str = str(BASE_DIR / "data" / "tech_faqs.txt")
    CHROMA_PATH: str = str(BASE_DIR / "data" / "chroma")
    HR_COLLECTION: str = "hr_faqs"
    TECH_COLLECTION: str = "tech_faqs"
    METRICS_PATH: str = str(BASE_DIR / "metrics" / "metrics.csv")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
