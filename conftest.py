"""pytest conftest -- silence tensorflow info-level junk during tests."""
import os

# muffle TF logs to errors only -- this needs to happen before tf import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
