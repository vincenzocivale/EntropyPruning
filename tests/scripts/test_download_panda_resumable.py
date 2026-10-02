"""Downloader tests: fully mocked transport, no network (sockets raise), tmp_path only."""
from __future__ import annotations

import csv
import importlib.util
import json
import socket
import struct
import sys
from pathlib import Path

import pytest

from tests.helpers.no_gpu import forbid_gpu

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "data" / "download_panda_resumable.py"
spec = importlib.util.spec_from_file_location("download_panda_resumable", SCRIPT)
dl = importlib.util.module_from_spec(spec)
sys.modules["download_panda_resumable"] = dl
spec.loader.exec_module(dl)  # type: ignore[union-attr]

COLS = ["slide_id", "official_split_role", "isup_grade", "gleason_score", "data_provider", "expected_size_mb",
        "size_estimate_basis", "source_relative_path", "download_source", "sha256_expected"]


@pytest.fixture(autouse=True)
def _guards(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    with forbid_gpu(monkeypatch):
        yield


def make_tiff(w=1000, h=800, pad=2000) -> bytes:
    ifd = struct.pack("<H", 2) + struct.pack("<HHII", 256, 4, 1, w) + struct.pack("<HHII", 257, 4, 1, h) + struct.pack("<I", 0)
    return b"II" + struct.pack("<HI", 42, 8) + ifd + b"\0" * pad


def sid(i):
    return f"{i:032x}"


def make_store(tmp_path, n_test=3, n_train=4, est_mb=0.003, sha=None):
    root = tmp_path / "store"
    (root / dl.RAW_REL).mkdir(parents=True)
    man = root / dl.MANIFEST_REL
    man.parent.mkdir(parents=True)
    rows = []
    for i in range(n_test + n_train):
        role = "test" if i < n_test else "train"
        rows.append({"slide_id": sid(i), "official_split_role": role, "isup_grade": i % 6, "gleason_score": "3+3",
                     "data_provider": "radboud", "expected_size_mb": est_mb, "size_estimate_basis": "ESTIMATE",
                     "source_relative_path": f"{dl.RAW_REL}/{sid(i)}.tiff", "download_source": "kaggle",
                     "sha256_expected": (sha or {}).get(sid(i), "")})
    # deliberately shuffled: train listed first in file
    with open(man, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(reversed(rows))
    return root, rows


class FakeTransport:
    def __init__(self, payload=None, fail_first=0):
        self.calls, self.resumes = [], []
        self.payload, self.fail_first = payload or make_tiff(), fail_first

    def __call__(self, spec, part, resume_from):
        self.calls.append(spec["slide_id"])
        self.resumes.append(resume_from)
        if len(self.calls) <= self.fail_first:
            raise ConnectionError("boom")
        if resume_from:
            with open(part, "ab") as fh:
                fh.write(self.payload[resume_from:])
        else:
            part.write_bytes(self.payload)


def run(root, argv, **kw):
    lines = []
    rc = dl.main(argv, env={"EAF_WSI_ROOT": str(root)}, out=lines.append, sleep=lambda s: None,
                 disk_free=kw.pop("disk_free", lambda p: 10**12), **kw)
    return rc, "\n".join(lines)


def test_dry_run_is_default_and_touches_nothing(tmp_path):
    root, _ = make_store(tmp_path)
    t = FakeTransport()
    before = sorted(p for p in root.rglob("*"))
    rc, out = run(root, [], transport=t)
    assert rc == 0 and t.calls == []
    assert "DRY-RUN" in out and "kaggle competitions download -c prostate-cancer-grade-assessment -f train_images/" in out
    assert "7 still missing" in out and "total" in out
    assert sorted(p for p in root.rglob("*")) == before
    rc2, out2 = run(root, ["--dry-run", "--role", "test"], transport=t)
    assert "3 still missing" in out2 and t.calls == []


def test_refuses_without_root_or_conflicting_flags(tmp_path):
    root, _ = make_store(tmp_path)
    lines = []
    assert dl.main(["--execute"], env={}, out=lines.append) == 2 and "EAF_WSI_ROOT" in lines[0]
    assert run(root, ["--execute", "--dry-run"], transport=FakeTransport())[0] == 2


def test_execute_requires_flag_and_downloads_test_first(tmp_path):
    root, rows = make_store(tmp_path)
    t = FakeTransport()
    assert run(root, ["--role", "all"], transport=t)[0] == 0 and t.calls == []
    rc, out = run(root, ["--execute"], transport=t)
    assert rc == 0
    roles = {r["slide_id"]: r["official_split_role"] for r in rows}
    assert [roles[s] for s in t.calls] == ["test"] * 3 + ["train"] * 4
    for r in rows:
        assert (root / r["source_relative_path"]).is_file()
        assert not (root / (r["source_relative_path"] + ".part")).exists()
    led = [json.loads(x) for x in (root / dl.LEDGER_REL).read_text().splitlines()]
    done = [x for x in led if x["event"] == "done"]
    assert len(done) == 7 and all(len(x["sha256"]) == 64 and x["dims"] == [1000, 800] for x in done)


def test_limit_and_role(tmp_path):
    root, _ = make_store(tmp_path)
    t = FakeTransport()
    assert run(root, ["--execute", "--role", "train", "--limit", "2"], transport=t)[0] == 0
    assert len(t.calls) == 2


def test_skip_existing_never_touches_and_resumes(tmp_path):
    root, rows = make_store(tmp_path)
    existing = root / rows[0]["source_relative_path"]
    existing.write_bytes(b"DO-NOT-TOUCH")
    t = FakeTransport()
    assert run(root, ["--execute"], transport=t)[0] == 0
    assert existing.read_bytes() == b"DO-NOT-TOUCH" and rows[0]["slide_id"] not in t.calls
    n = len(t.calls)
    assert run(root, ["--execute"], transport=t)[0] == 0  # second run: everything exists -> nothing to do
    assert len(t.calls) == n


def test_part_file_resume_and_atomic_rename(tmp_path):
    root, rows = make_store(tmp_path, n_test=1, n_train=0)
    payload = make_tiff(pad=5000)
    dest = root / rows[0]["source_relative_path"]
    part = dest.with_name(dest.name + ".part")
    part.write_bytes(payload[:1234])  # interrupted earlier run
    t = FakeTransport(payload)
    assert run(root, ["--execute"], transport=t)[0] == 0
    assert t.resumes == [1234] and dest.read_bytes() == payload and not part.exists()


def test_retry_with_backoff_then_success_and_failure(tmp_path):
    root, rows = make_store(tmp_path, n_test=1, n_train=0)
    sleeps = []
    t = FakeTransport(fail_first=2)
    rc = dl.main(["--execute", "--backoff", "3"], env={"EAF_WSI_ROOT": str(root)}, out=lambda s: None, sleep=sleeps.append,
                 disk_free=lambda p: 10**12, transport=t)
    assert rc == 0 and sleeps == [3, 6] and len(t.calls) == 3
    root2, _ = make_store(tmp_path / "b", n_test=1, n_train=0)
    t2 = FakeTransport(fail_first=99)
    rc2, out2 = run(root2, ["--execute", "--retries", "2"], transport=t2)
    assert rc2 == 1 and "failed" in out2
    led = [json.loads(x) for x in (root2 / dl.LEDGER_REL).read_text().splitlines()]
    assert led[-1]["event"] == "failed"


def test_integrity_failures_quarantine_not_delete(tmp_path):
    for label, payload, sha in (("not_tiff", b"junk" * 1000, None), ("bad_dims", make_tiff(w=3, h=3), None),
                                ("sha_mismatch", make_tiff(), {sid(0): "0" * 64})):
        root, rows = make_store(tmp_path / label, n_test=1, n_train=0, sha=sha)
        rc, out = run(root, ["--execute"], transport=FakeTransport(payload))
        dest = root / rows[0]["source_relative_path"]
        assert rc == 1 and not dest.exists() and not dest.with_name(dest.name + ".part").exists(), label
        q = list((root / dl.QUARANTINE_REL).glob("*.bad"))
        assert len(q) == 1 and q[0].read_bytes() == payload, label
        led = [json.loads(x) for x in (root / dl.LEDGER_REL).read_text().splitlines()]
        assert led[-1]["event"] == "quarantined", label


def test_sha256_verified_when_checksum_known(tmp_path):
    payload = make_tiff()
    import hashlib
    root, rows = make_store(tmp_path, n_test=1, n_train=0, sha={sid(0): hashlib.sha256(payload).hexdigest()})
    assert run(root, ["--execute"], transport=FakeTransport(payload))[0] == 0
    led = [json.loads(x) for x in (root / dl.LEDGER_REL).read_text().splitlines()]
    assert [x for x in led if x["event"] == "done"][0]["sha256_verified"] is True


def test_size_plausibility_uses_estimate(tmp_path):
    ok, _ = dl.check_size(3000, {"expected_size_mb": 0.003})
    assert ok
    assert not dl.check_size(30, {"expected_size_mb": 30})[0]
    assert dl.check_size(5, {"expected_size_bytes": "5"})[0] and not dl.check_size(6, {"expected_size_bytes": "5"})[0]


def test_disk_space_guard(tmp_path):
    root, _ = make_store(tmp_path, est_mb=1000.0)  # 7 GB estimated
    t = FakeTransport()
    rc, out = run(root, ["--execute"], transport=t, disk_free=lambda p: int(7.5e9))  # < 7 GB * 1.1
    assert rc == 3 and "REFUSING" in out and t.calls == []
    assert run(root, ["--execute", "--limit", "1"], transport=t, disk_free=lambda p: int(1.0e9))[0] == 3  # 1 GB < 1.1 GB
    assert t.calls == []


def test_header_check_bigtiff_and_truncated(tmp_path):
    big = tmp_path / "b.tiff"
    ifd = struct.pack("<Q", 2) + struct.pack("<HHQQ", 256, 16, 1, 5000) + struct.pack("<HHQQ", 257, 16, 1, 4000) + struct.pack("<Q", 0)
    big.write_bytes(b"II" + struct.pack("<HHHQ", 43, 8, 0, 16) + ifd)
    assert dl.check_tiff_header(big) == (True, "ok", (5000, 4000))
    t = tmp_path / "t.tiff"
    t.write_bytes(make_tiff()[:10])
    assert dl.check_tiff_header(t)[0] is False


def test_writes_only_inside_tmp(tmp_path):
    root, rows = make_store(tmp_path)
    assert run(root, ["--execute"], transport=FakeTransport())[0] == 0
    inside = {p for p in root.rglob("*")}
    assert all(str(p).startswith(str(tmp_path)) for p in inside)
    assert not any(p.name.endswith(".part") for p in inside)
