"""Test first-use setup with an in-memory release and no network."""

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from tmap.visualization import _foldseek_binary as fs


def test_prefers_installed_foldseek(monkeypatch):
    monkeypatch.setattr(fs.shutil, "which", lambda name: "/opt/bin/foldseek")
    monkeypatch.setattr(fs, "_variant", lambda: pytest.fail("Unexpected platform check"))
    assert fs.foldseek_binary() == "/opt/bin/foldseek"


@pytest.fixture
def release(tmp_path, monkeypatch):
    monkeypatch.setattr(fs.shutil, "which", lambda name: None)
    monkeypatch.setattr(fs, "_variant", lambda: "linux-avx2")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("TMAP_FOLDSEEK_OFFLINE", raising=False)
    archive = io.BytesIO()
    payload = b"test binary"
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        member = tarfile.TarInfo("foldseek/bin/foldseek")
        member.size = len(payload)
        tar.addfile(member, io.BytesIO(payload))
    data = archive.getvalue()
    monkeypatch.setitem(
        fs._DIGESTS,
        "linux-avx2",
        (hashlib.sha256(data).hexdigest(), hashlib.sha256(payload).hexdigest()),
    )
    monkeypatch.setattr(fs, "urlopen", lambda url, timeout: io.BytesIO(data))
    return payload


def test_cache_and_offline_integrity(release, monkeypatch):
    path = Path(fs.foldseek_binary())
    assert path.read_bytes() == release
    monkeypatch.setattr(fs, "urlopen", lambda *a, **kw: pytest.fail("Unexpected download"))
    assert Path(fs.foldseek_binary()) == path

    monkeypatch.setenv("TMAP_FOLDSEEK_OFFLINE", "1")
    assert Path(fs.foldseek_binary()) == path
    path.write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="OFFLINE"):
        fs.foldseek_binary()


def test_rejects_incomplete_download(release, tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "urlopen", lambda url, timeout: io.BytesIO(b"incomplete"))
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fs.foldseek_binary()
    assert not any(p.is_file() for p in tmp_path.rglob("*"))
