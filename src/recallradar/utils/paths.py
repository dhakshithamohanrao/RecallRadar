"""Project root and path helpers, so every script works from any folder."""
from pathlib import Path


def get_project_root() -> Path:
    """The repository root: the folder that holds config/config.yaml."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "config" / "config.yaml").exists():
            return parent
    raise FileNotFoundError("config/config.yaml not found above this file")


def resolve(relative: str) -> Path:
    """An absolute path for a path written relative to the project root."""
    return get_project_root() / relative
