"""small utilities used across modules."""
import os
import logging
import yaml


def load_config(path="configs/default.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(level="INFO"):
    # don't double-add handlers if called twice in the same process
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def ensure_dir(path):
    if not os.path.isdir(path):
        os.makedirs(path)
    return path
