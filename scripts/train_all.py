"""train models for every ticker in the config."""
from src.train import run
from src.utils import load_config, setup_logging


if __name__ == "__main__":
    setup_logging()
    cfg = load_config()
    for t in cfg["data"]["tickers"]:
        print("=" * 40)
        print("training", t)
        print("=" * 40)
        run(t, cfg)
