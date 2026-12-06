"""Repository-local locations for inputs and generated results."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPLAY = DATA / "replay"
PUBLISHED = DATA / "published_results"
OUTPUTS = ROOT / "outputs"
