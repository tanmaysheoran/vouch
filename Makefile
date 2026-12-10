.PHONY: up down build logs ps test rust-test python-test test-build test-down health clean-volumes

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

health:
	curl -sf http://localhost:8000/health | python3 -m json.tool

clean-volumes:
	docker compose down -v
