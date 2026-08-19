.PHONY: smoke test

# Offline end-to-end smoke: synthetic data, tiny torch LSTM, no network.
smoke:
	python scripts/smoke.py

test:
	pytest -q
