"""Locate Foldseek or cache a verified CPU build from the official release."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import sys
import tarfile
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

_RELEASE = "11-b853a93"
_BASE = f"https://github.com/steineggerlab/foldseek/releases/download/{_RELEASE}"
# SHA-256 of each GitHub release archive, then of its foldseek/bin/foldseek.
# Keeping both lets us check the cache offline without retaining the tarball.
_DIGESTS = {
    "linux-avx2": (
        "322a33e62ac13b63b5f467b825c3c295b129deb4e0f0a445122478fee07859cf",
        "02838cb23c28ba740dcc613e364410092921e6f31135095f0c40050cd6c27fe4",
    ),
    "linux-sse41": (
        "228aeaeb06af06a0c779a9755b0845c960b34b138970a004b64a1a5bb43eb021",
        "3cc0377ce3c15a1de49c2d68f6196ad4a2845170e24064e4d2d53f60883c3728",
    ),
    "linux-arm64": (
        "37fad953c984a384bcbe8039192d589db86ae0317219e8f40f96cd8928d6ac14",
        "364c686e8cb4987fc5d2e437c4b14f85dc6d0fe5030c633bf5435b605336db7c",
    ),
    "osx-universal": (
        "936ba1d7cb8562ddb7f6ff05059a2a9afc68528d910df34ba1e4ef82fbe33c5c",
        "fc133904127179a82548417ce29a86abdbf68a594130b667ec904fa3cc2fdbfd",
    ),
}


def _variant() -> str:
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Darwin" and machine in {"arm64", "x86_64"}:
        return "osx-universal"
    if system == "Linux":
        if machine in {"aarch64", "arm64"}:
            return "linux-arm64"
        if machine in {"x86_64", "amd64"}:
            try:
                flags = set(Path("/proc/cpuinfo").read_text().split())
            except OSError:
                flags = set()
            if "avx2" in flags:
                return "linux-avx2"
            if "sse4_1" in flags:
                return "linux-sse41"
    raise RuntimeError(
        f"No compatible Foldseek download for {system} {machine}. "
        "Install foldseek on PATH or supply embeddings= or distances=."
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download(variant: str, target: Path) -> None:
    url = f"{_BASE}/foldseek-{variant}.tar.gz"
    archive_hash, binary_hash = _DIGESTS[variant]
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Stage on the same filesystem so concurrent readers only see complete files.
    with TemporaryDirectory(dir=target.parent) as temp:
        archive = Path(temp) / "release.tar.gz"
        binary = Path(temp) / "foldseek"
        print(f"Downloading Foldseek {_RELEASE} ({variant}) to {target}", file=sys.stderr)
        with urlopen(url, timeout=60) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        if _sha256(archive) != archive_hash:
            raise RuntimeError(f"Foldseek archive SHA-256 mismatch for {url}. Download discarded.")
        with tarfile.open(archive, "r:gz") as package:
            member = package.getmember("foldseek/bin/foldseek")
            if not member.isfile():
                raise RuntimeError("Expected a regular Foldseek executable in the release.")
            with package.extractfile(member) as src, binary.open("wb") as out:
                shutil.copyfileobj(src, out)
        if _sha256(binary) != binary_hash:
            raise RuntimeError("Foldseek executable SHA-256 mismatch. Download discarded.")
        binary.chmod(0o700)
        binary.replace(target)


def foldseek_binary() -> str:
    """Prefer PATH, then a verified cached release, then a first-use download."""
    installed = shutil.which("foldseek")
    if installed:
        return installed

    variant = _variant()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    target = cache / "tmap2" / "foldseek" / _RELEASE / variant / "foldseek"
    try:
        if target.is_file() and _sha256(target) == _DIGESTS[variant][1]:
            if not os.access(target, os.X_OK):
                raise PermissionError(f"Cannot execute {target}. Check cache permissions.")
            return str(target)
        if os.environ.get("TMAP_FOLDSEEK_OFFLINE") == "1":
            raise RuntimeError(
                f"No verified Foldseek at {target} and TMAP_FOLDSEEK_OFFLINE=1. "
                "Install foldseek on PATH or allow a first download."
            )
        _download(variant, target)
    except (OSError, HTTPException) as exc:
        raise RuntimeError(
            f"Could not prepare Foldseek {_RELEASE} at {target}: {exc}. "
            "Install foldseek on PATH or supply embeddings= or distances=."
        ) from exc
    return str(target)
