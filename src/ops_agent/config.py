"""Settings, read once from environment variables.

Everything the app can be tuned with lives here, so there is one place to look.
"""

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The demo data is generated relative to a fixed date, so answers and evals are
# reproducible. In a real system this would be "today".
DATA_AS_OF = date(2026, 11, 30)


@dataclass(frozen=True)
class Settings:
    openai_model: str
    embedding_model: str
    db_path: Path
    docs_dir: Path
    index_dir: Path
    max_tool_calls: int
    max_model_calls: int
    rate_limit_per_hour: int
    daily_question_limit: int


def get_settings() -> Settings:
    return Settings(
        # Check the current model IDs on https://developers.openai.com/api/docs/models
        openai_model=os.getenv("OPENAI_MODEL", "gpt-5.4-mini"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        db_path=Path(os.getenv("OPS_DB_PATH", PROJECT_ROOT / "data" / "ops.db")),
        docs_dir=Path(os.getenv("OPS_DOCS_DIR", PROJECT_ROOT / "docs" / "internal")),
        index_dir=Path(os.getenv("OPS_INDEX_DIR", PROJECT_ROOT / "storage" / "docs_index")),
        max_tool_calls=int(os.getenv("OPS_MAX_TOOL_CALLS", "8")),
        max_model_calls=int(os.getenv("OPS_MAX_MODEL_CALLS", "10")),
        # Public demo protection; 0 disables a limit.
        rate_limit_per_hour=int(os.getenv("OPS_RATE_LIMIT_PER_HOUR", "10")),
        daily_question_limit=int(os.getenv("OPS_DAILY_QUESTION_LIMIT", "200")),
    )
