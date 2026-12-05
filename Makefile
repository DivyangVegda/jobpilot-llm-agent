.PHONY: install seed test eval serve chat
install:
	pip install -r requirements.txt
seed:
	python -m jobpilot.cli seed --n 600
test:
	python -m pytest -q
eval:
	python -m evals.run_eval
serve:
	uvicorn jobpilot.api:app --reload
chat:
	python -m jobpilot.cli chat
