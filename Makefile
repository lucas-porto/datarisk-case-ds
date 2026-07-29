.PHONY: install test train sync validate rebundle

install:
	uv sync

test:
	uv run pytest -q

train:
	uv run python -m credit_risk.cli train

sync:
	uv run python -m credit_risk.cli sync

rebundle:
	uv run python -m credit_risk.cli rebundle

validate:
	uv run python -c "from credit_risk.modeling.pipeline import sync_canonical_artifacts; from credit_risk.modeling.persistence import load_model; sync_canonical_artifacts(); m=load_model(); print('validate OK', type(m).__name__)"
