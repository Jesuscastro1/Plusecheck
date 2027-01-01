import runpy
import sys
from pathlib import Path

import pytest

TASKS = Path(__file__).resolve().parents[1] / "scripts" / "tasks.py"


@pytest.mark.parametrize("flags,folder", [([], ".cache"), (["--record"], "docs")])
def test_routine_logs_stay_out_of_tracked_docs(tmp_path, monkeypatch, flags, folder):
    module = runpy.run_path(str(TASKS))
    main = module["main"]
    main.__globals__.update(ROOT=tmp_path, run=lambda *_: 0)
    monkeypatch.setattr(sys, "argv", ["tasks.py", "lint", *flags])
    assert main() == 0
    assert [p.name for p in tmp_path.iterdir()] == [folder]
