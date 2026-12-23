"""ops/panel_backup.sh: the local side of the panel backup, against a stand-in for the server (Step 166)."""
import base64
import gzip
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "ops" / "panel_backup.sh"
pytestmark = pytest.mark.skipif(not SCRIPT.exists() or shutil.which("bash") is None,
                                reason="ops/ absent (public or server copy) or no bash")

EXPORT = {"schema": "trbio-annotations/1",
          "tasks": [{"key": "bio", "items": [{"id": "1", "yok_id": "101"}]}],
          "labels": [{"task": "bio", "item": "1", "annotator": "e1", "value": "yes"}],
          "raw": {"annotation_tasks": [], "annotations": []}}


@pytest.fixture
def outside():
    """A destination outside the repository (pytest's basetemp may lie inside it, which the script refuses)."""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d) / "backup"


def _fake_ssh(tmp_path: Path, payload: str, exit_line: str = "SSH_EXIT=0") -> Path:
    (tmp_path / "payload.txt").write_text(payload, encoding="ascii")
    fake = tmp_path / "fake_ssh.sh"
    fake.write_text(f'cat "{(tmp_path / "payload.txt").as_posix()}"\necho\necho {exit_line}\n', encoding="ascii",
                    newline="\n")
    return fake


def _run(fake: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PANEL_BACKUP_SSH=fake.as_posix())
    return subprocess.run(["bash", SCRIPT.as_posix(), *args], cwd=ROOT, env=env, capture_output=True, text=True)


def test_scripts_parse():
    assert subprocess.run(["bash", "-n", SCRIPT.as_posix()]).returncode == 0
    assert subprocess.run(["bash", "-n", (ROOT / "ops" / "server" / "panel_backup.sh").as_posix()]).returncode == 0


def test_labels_are_written_outside_the_repository_with_checksums(tmp_path, outside):
    payload = base64.b64encode(gzip.compress(json.dumps(EXPORT).encode("utf-8"))).decode("ascii")
    dest = outside
    run = _run(_fake_ssh(tmp_path, payload), "labels", "--dest", dest.as_posix())
    assert run.returncode == 0, run.stderr
    (out,) = list((dest / "2026-12-03").iterdir())
    assert out.name.startswith("labels-") and not out.name.endswith(".partial")
    assert json.loads((out / "panel_export.json").read_text(encoding="utf-8")) == EXPORT
    assert "panel_export.json" in (out / "SHA256SUMS").read_text(encoding="utf-8")
    assert "'bio': {'items': 1, 'labels': 1}" in run.stdout


def test_inputs_are_unpacked(tmp_path, outside):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        data = b'{"101": "yes"}'
        info = tarfile.TarInfo("data/validation/2026-12-03/llm_majority.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    dest = outside
    run = _run(_fake_ssh(tmp_path, base64.b64encode(buf.getvalue()).decode("ascii")), "inputs", "--dest",
               dest.as_posix())
    assert run.returncode == 0, run.stderr
    (out,) = list((dest / "2026-12-03").iterdir())
    assert (out / "data/validation/2026-12-03/llm_majority.json").read_bytes() == b'{"101": "yes"}'


def test_a_failed_connection_writes_nothing(tmp_path, outside):
    dest = outside
    run = _run(_fake_ssh(tmp_path, "", "SSH_EXIT=255"), "labels", "--dest", dest.as_posix())
    assert run.returncode == 1 and "nothing was written" in run.stderr
    assert not (dest / "2026-12-03").exists()


def test_a_destination_inside_the_repository_is_refused(tmp_path):
    target = ROOT / ".tmp_panel_backup_refused"
    run = _run(_fake_ssh(tmp_path, "x"), "labels", "--dest", target.as_posix())
    assert run.returncode == 2 and "inside the repository" in run.stderr
    assert not target.exists()


def test_unknown_parts_and_labels_are_refused(tmp_path):
    fake = _fake_ssh(tmp_path, "x")
    assert _run(fake, "everything").returncode == 2
    assert _run(fake, "labels", "--label", "../x").returncode == 2
