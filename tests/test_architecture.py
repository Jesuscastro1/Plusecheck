"""Enforce dependency and publication boundaries before product code arrives."""

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def imports_under(directory: Path) -> set[str]:
    imports: set[str] = set()
    for path in directory.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
    return imports


def test_backend_never_imports_training() -> None:
    assert not imports_under(ROOT / "backend/app") & {"pulsecheck_ml", "torch", "torchaudio"}


def test_dsp_does_not_import_project_consumers() -> None:
    assert not imports_under(ROOT / "packages/pulsecheck-dsp/src") & {"app", "pulsecheck_ml"}


def test_consumers_depend_on_shared_dsp_package() -> None:
    for member in ("ml", "backend"):
        config = tomllib.loads((ROOT / member / "pyproject.toml").read_text(encoding="utf-8"))
        assert "pulsecheck-dsp" in config["project"]["dependencies"]


def test_workspace_packages_import() -> None:
    import app
    import pulsecheck_dsp
    import pulsecheck_ml

    assert all(module.__doc__ for module in (app, pulsecheck_dsp, pulsecheck_ml))
