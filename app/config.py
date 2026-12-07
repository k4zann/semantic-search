"""Service settings (environment / .env) and the selection file the eval writes for the service."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.bm25 import Variant
from app.dense import ModelName
from app.paths import INDEX_DIR, PREPARED_DIR, SELECTION_PATH


class Settings(BaseSettings):
    """Read from environment variables or `.env`: the field name in upper case, e.g. INDEX_DIR."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    dense_backend: Literal["numpy", "pgvector"] = "pgvector"
    """pgvector: search the database tables (docker compose up -d). numpy: the saved embeddings
    searched in memory, no database needed."""
    database_url: str = "postgresql://search:search@localhost:5432/semantic_search"
    """The same defaults as docker-compose.yml, so neither needs a .env."""
    selection_path: Path = SELECTION_PATH
    index_dir: Path = INDEX_DIR
    prepared_dir: Path = PREPARED_DIR


class Selection(BaseModel):
    """What the eval picked for the service: the best BM25 variant and dense model by MRR@10."""

    bm25_variant: Variant
    dense_model: ModelName

    def save(self, path: Path = SELECTION_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path = SELECTION_PATH) -> "Selection":
        if not path.exists():
            raise RuntimeError(
                f"{path} not found. Run `uv run python -m evals.run_eval` first: "
                "it picks the BM25 variant and the dense model the service uses."
            )
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
