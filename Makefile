.PHONY: setup lint typecheck test check build dev train export seed-demo smoke

setup:
	uv sync --locked --all-packages --extra cpu
	pnpm install --frozen-lockfile

lint typecheck test check build smoke dev train export seed-demo:
	uv run python scripts/tasks.py $@
