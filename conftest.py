"""pytest conftest.

Kept from the TensorFlow era: this env var is harmless with the current
PyTorch model and silences TF logs if TF ever gets installed alongside.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
