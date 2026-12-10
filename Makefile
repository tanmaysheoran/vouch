.PHONY: up down build logs ps test rust-test python-test health clean-volumes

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

rust-test:
	docker compose --profile test run --rm rust-test

python-test:
	docker compose --profile test run --rm python-test

test: rust-test python-test

health:
	curl -sf http://localhost:8000/health | python3 -m json.tool

clean-volumes:
	docker compose down -v
