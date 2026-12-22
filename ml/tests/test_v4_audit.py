from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[2] / "experiments/v4/audit.py"
spec = spec_from_file_location("v4audit", path)
audit = module_from_spec(spec)
spec.loader.exec_module(audit)
audit_split, require_paired, summarize = audit.audit_split, audit.require_paired, audit.summarize


def rows():
    return [
        dict(machine=m, query=f"{m}/{i}", draw=d, label=i % 2, score=(i + m) % 2)
        for m in (1, 2)
        for d in (0, 1)
        for i in range(m * 2)
    ]


def test_clusters():
    result = summarize(rows(), 1)
    assert result["macro"]["auc"] == result["macro"]["sensitivity"] == 0.5
    assert result["worst_auc"] == 0
    assert result["machine_ci95"]["auc"] == [0, 1]
    assert result["draw_auc_range"][2] == [1, 1]
    assert summarize(rows()[:4], 1)["machine_ci95"] is None


def test_pairing():
    require_paired(rows(), reversed(rows()))
    with pytest.raises(ValueError):
        require_paired(rows(), rows()[4:])
    for bad in [rows()[1:], rows() + rows(), [], [dict(r, score=float("nan")) for r in rows()]]:
        with pytest.raises(ValueError):
            summarize(bad, 0.5)


@pytest.mark.parametrize("field", ["recording", "session", "source_sha256"])
def test_enrollment(field):
    pair = [
        dict(machine="a", role=r, session=r, source_sha256=r, recording=r, label=0)
        for r in ("query", "enroll")
    ]
    audit_split(pair, "a", True)
    with pytest.raises(ValueError):
        audit_split(pair, "a", False)
    pair[1][field] = "query"
    with pytest.raises(ValueError):
        audit_split(pair, "a", True)
