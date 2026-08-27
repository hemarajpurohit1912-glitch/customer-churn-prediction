"""General project utilities."""
from pathlib import Path


def ensure_directories(*directories):
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
