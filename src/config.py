import os
import yaml
from dataclasses import dataclass
from typing import Any, Dict

@dataclass
class Secrets:
    api_key: str | None
    api_secret: str | None

def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def load_secrets() -> Secrets:
    return Secrets(
        api_key=os.getenv("BOT_API_KEY"),
        api_secret=os.getenv("BOT_API_SECRET"),
    )
