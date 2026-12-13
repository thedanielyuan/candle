from pathlib import Path

import pytest

from scripts.stage_state import LOGS, stage


@pytest.fixture
def logs(tmp_path):
    for folder in ("artifacts", "state/artifacts"):
        (tmp_path / folder).mkdir(parents=True)
        for name in LOGS:
            (tmp_path / folder / f"{name}.jsonl").write_bytes(b'{"format":1}\n')
    return tmp_path


def append(root: Path, name: str, data: bytes):
    with (root / "artifacts" / f"{name}.jsonl").open("ab") as file:
        file.write(data)


def test_stage_only_the_three_public_logs(logs):
    append(logs, "shadow", b'{"format":1,"signal":"No clear signal","origin":"2026-12-13T05:00:00Z"}\n')
    append(logs, "ledger", b'{"format":1,"model_versions":{"chronos":"1-amazon--chronos-3-mini-level-ctx512"}}\n')
    (logs / "artifacts" / "other.txt").write_text("ignore")
    stage(logs)
    stage(logs)
    assert sorted(path.stem for path in (logs / "state/artifacts").iterdir()) == sorted(LOGS)
    for name in LOGS:
        path = Path("artifacts") / f"{name}.jsonl"
        assert (logs / "state" / path).read_bytes() == (logs / path).read_bytes()


@pytest.mark.parametrize("new", [
    b"", b'{"format":2}\n', b'{"format":1}\n{"format":1}', b'{"format":1}\nnot JSON\n',
    b'{"format":1}\n{"format":1,"signals":{"email":"person@example.org"}}\n',
    b'{"format":1}\n{"format":1,"note":"https://example.com"}\n',
])
def test_reject_edits_or_unsafe_append_before_any_copy(logs, new):
    append(logs, "ledger", b'{"format":1}\n')
    (logs / "artifacts/intelligence.jsonl").write_bytes(new)
    with pytest.raises(ValueError):
        stage(logs)
    assert (logs / "state/artifacts/ledger.jsonl").read_bytes() == b'{"format":1}\n'
