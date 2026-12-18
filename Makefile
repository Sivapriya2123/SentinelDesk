# make setup, then make all (about 15 minutes on a laptop), then make app or make api
.PHONY: setup data train index tune evaluate test app api all

setup:
	pip install -r requirements.txt

data:
	python -m sentineldesk.data

train:
	python scripts/train_baseline.py
	python scripts/calibrate.py

index:
	python scripts/build_index.py --split train
	python scripts/build_index.py --split kb

tune:
	python scripts/tune_voting.py
	python scripts/tune_gate.py

evaluate:
	python scripts/evaluate.py

test:
	pytest

app:
	streamlit run app.py

api:
	uvicorn api:app --port 8000

all: data train index tune evaluate test
