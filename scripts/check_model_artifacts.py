"""Validate that production ModernBERT artifacts are present.

The large model files are stored with Git LFS. CI/CD should run this before
building the Docker image so a build never silently bakes LFS pointer files into
the container.
"""

from __future__ import annotations

from pathlib import Path


import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Config  # noqa: E402

_FILES = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
REQUIRED_FILES = [
    Path(model_dir) / name
    for model_dir in (Config.COMPONENT_MODEL_DIR, Config.RELATION_MODEL_DIR)
    for name in _FILES
]

MIN_MODEL_BYTES = 100 * 1024 * 1024


def is_lfs_pointer(path: Path) -> bool:
    """Return True when a file is a Git LFS pointer instead of real content."""
    try:
        head = path.read_bytes()[:128]
    except OSError:
        return False
    return head.startswith(b"version https://git-lfs.github.com/spec/v1")


def main() -> None:
    """Fail with a clear message if model files are missing or unresolved."""
    failures: list[str] = []
    for path in REQUIRED_FILES:
        if not path.exists():
            failures.append(f"missing: {path}")
            continue
        if is_lfs_pointer(path):
            failures.append(f"unresolved Git LFS pointer: {path}")
            continue
        if path.name == "model.safetensors" and path.stat().st_size < MIN_MODEL_BYTES:
            failures.append(f"model file is unexpectedly small: {path}")

    if failures:
        details = "\n".join(f"- {failure}" for failure in failures)
        raise SystemExit(
            "ModernBERT model artifacts are not ready for Docker build.\n"
            "Clone the research repo next to this one or set MODEL_BASE_DIR / MODEL_GCS_BUCKET.\n"
            f"{details}"
        )

    print("ModernBERT model artifacts are present.")


if __name__ == "__main__":
    main()
