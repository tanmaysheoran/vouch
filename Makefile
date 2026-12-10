.PHONY: up down build logs ps test rust-test python-test test-build test-down eval eval-real health clean-volumes

# Isolated, mock-only stack (stacks/test.yml): own project, volumes and internal network.
TEST_COMPOSE = docker compose -p vouch_test -f stacks/test.yml

up:
	docker compose up --build -d

down:
	docker compose down

build:
	docker compose build

logs:
	docker compose logs -f --tail=100

ps:
	docker compose ps

test-build:
	$(TEST_COMPOSE) build rust-ingestor api python-test

rust-test:
	$(TEST_COMPOSE) build rust-test
	$(TEST_COMPOSE) run --rm rust-test

# Fresh database on every run; the stack is removed afterwards even if tests fail.
python-test: test-build
	$(TEST_COMPOSE) down -v --remove-orphans
	$(TEST_COMPOSE) run --rm python-test; status=$$?; \
		$(TEST_COMPOSE) down -v --remove-orphans; exit $$status

test: rust-test python-test

test-down:
	$(TEST_COMPOSE) --profile tools down -v --remove-orphans
	docker compose -p vouch_evalreal down -v --remove-orphans

# Mock-mode evaluation of the synthetic fixtures (free, deterministic). Results in data/eval_runs/.
EVAL_SUITES ?= original new
eval:
	python3 eval/harness.py run --mode mock --suites $(EVAL_SUITES)

# REAL LLM and embedding calls, billed to the key in .env. Requires CONFIRM_REAL_API_SPEND=yes.
#   make eval-real CONFIRM_REAL_API_SPEND=yes EVAL_SUITES="original new" EVAL_ARGS="--runs 3 --record"
eval-real:
	@if [ "$(CONFIRM_REAL_API_SPEND)" != "yes" ]; then \
		echo "eval-real calls paid APIs. Re-run with CONFIRM_REAL_API_SPEND=yes"; exit 2; fi
	python3 eval/harness.py run --mode real --i-understand-this-calls-paid-apis --suites $(EVAL_SUITES) $(EVAL_ARGS)

health:
	curl -sf http://localhost:8000/health | python3 -m json.tool

clean-volumes:
	docker compose down -v
