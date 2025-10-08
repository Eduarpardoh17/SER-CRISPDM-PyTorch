
.PHONY: train eval quality notebooks

train:
	python -m src.train --config src/configs/cnn_lstm.yaml

eval:
	python -m src.evaluate --config src/configs/cnn_lstm.yaml

quality:
	ruff check . && black --check . && pytest -q

notebooks:
	python tools/generate_notebooks.py
