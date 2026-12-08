import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

@dataclass(frozen=True)
class Settings:
    model: str = os.getenv('LLM_MODEL', 'openai/gpt-oss-20b')
    embed_model: str = os.getenv('EMBED_MODEL', 'BAAI/bge-small-en-v1.5')
    data_dir: Path = Path(os.getenv('DATA_DIR', 'data'))
    top_k: int = int(os.getenv('TOP_K', '6'))
    min_score: float = float(os.getenv('MIN_SCORE', '0.30'))
    chunk_words: int = int(os.getenv('CHUNK_WORDS', '220'))
    overlap: int = int(os.getenv('CHUNK_OVERLAP', '40'))
    retrieval_mode: str = os.getenv('RETRIEVAL_MODE', 'vector')
    max_bytes: int = 25 * 1024 * 1024
    max_pages: int = 200

settings = Settings()
