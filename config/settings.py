import logging
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # API Keys
    GEMINI_API_KEY: str
    COHERE_API_KEY: str

    # Model Configuration
    EMBEDDING_MODEL: str = "models/text-embedding-004"
    GENERATION_MODEL: str = "gemini-1.5-flash"
    RERANK_MODEL: str = "rerank-english-v3.0"
    
    # Pipeline Settings
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 100
    MAX_RETRIES: int = 3

    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    RAW_DATA_PATH: Path = DATA_DIR / "raw" / "transcripts.csv"
    PROCESSED_DATA_PATH: Path = DATA_DIR / "processed" / "contextualized_chunks.parquet"
    VECTOR_DB_PATH: Path = DATA_DIR / "vector_db"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

settings = Settings()

# Ensure directories exist
settings.DATA_DIR.mkdir(exist_ok=True)
settings.RAW_DATA_PATH.parent.mkdir(exist_ok=True, parents=True)
settings.PROCESSED_DATA_PATH.parent.mkdir(exist_ok=True, parents=True)
settings.VECTOR_DB_PATH.mkdir(exist_ok=True, parents=True)

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)