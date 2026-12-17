.PHONY: setup lint typecheck test check build dev train export seed-demo

setup:
	uv sync --locked --all-packages --extra cpu
	pnpm install --frozen-lockfile

lint typecheck test check build dev train export seed-demo:
	uv run python scripts/tasks.py $@
