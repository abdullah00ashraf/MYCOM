.PHONY: install dev test unit integration bench rollback-eval train export-onnx web-install web-dev web-build docker-up docker-down lint

PYTHON ?= python
NPM ?= npm

install:
	$(PYTHON) -m pip install -e ".[dev]"

dev:
	$(PYTHON) -m uvicorn services.agent_core.main:app --host 0.0.0.0 --port 8080 --reload

test:
	$(PYTHON) -m pytest -v

unit:
	$(PYTHON) -m pytest tests/unit -v

integration:
	$(PYTHON) -m pytest tests/integration -v

bench:
	$(PYTHON) -m benchmarks.full_duplex_bench_runner

rollback-eval:
	$(PYTHON) -m benchmarks.rollback_accuracy_eval

train:
	$(PYTHON) -m training.preprocess_multimodal
	$(PYTHON) -m training.train_backchannel_classifier

export-onnx:
	$(PYTHON) -m training.export_onnx

web-install:
	$(NPM) --prefix web_client install

web-dev:
	$(NPM) --prefix web_client run dev

web-build:
	$(NPM) --prefix web_client run build

docker-up:
	docker compose -f infra/docker-compose.yml up --build -d

docker-down:
	docker compose -f infra/docker-compose.yml down

lint:
	$(PYTHON) -m compileall -q services training benchmarks tests
