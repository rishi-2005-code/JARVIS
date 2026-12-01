"""One-command backup / restore of JARVIS state — memory, patterns, knowledge,
and config — so a device re-flash or migration doesn't lose it.

Everything JARVIS persists lives under the HA config dir. ``create_backup`` tars
it into ``/config/jarvis_backups/`` (download that file before re-flashing);
``restore_backup`` extracts it back into place. Both are plain, off-loop file I/O
so callers run them via ``hass.async_add_executor_job``.
"""
from __future__ import annotations

import glob
import os
import tarfile
import tempfile
import time
from pathlib import Path, PurePosixPath
from uuid import uuid4

# Everything JARVIS persists, relative to the HA config dir (/config).
_STATE_PATHS = [
    "jarvis",              # DBs (knowledge/patterns/conversations/reminders), config.json, docs, json state
    "jarvis.db",           # fts5 keyword-memory fallback
    "jarvis_memory",       # ChromaDB semantic memory
    "jarvis_persona.txt",
    "jarvis_routines.yaml",
]
_BACKUP_SUBDIR = "jarvis_backups"


def _state_member(member: tarfile.TarInfo) -> tarfile.TarInfo:
    """Accept only ordinary files/directories under JARVIS-owned state paths."""
    path = PurePosixPath(member.name)
    if (path.is_absolute() or not path.parts or ".." in path.parts
            or "\\" in member.name or path.parts[0] not in _STATE_PATHS
            or not (member.isfile() or member.isdir())):
        raise ValueError(f"Unsupported JARVIS backup member: {member.name!r}")
    return member


def create_backup(config_dir: str) -> str:
    """Publish a uniquely named archive only after compression succeeds."""
    bdir = os.path.join(config_dir, _BACKUP_SUBDIR)
    os.makedirs(bdir, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(bdir, f"jarvis-state-{stamp}-{uuid4().hex}.tar.gz")
    with tempfile.NamedTemporaryFile(dir=bdir, prefix=".jarvis-", suffix=".tmp",
                                     delete=False) as temp:
        temporary = temp.name
    try:
        with tarfile.open(temporary, "w:gz") as tar:
            for rel in _STATE_PATHS:
                full = os.path.join(config_dir, rel)
                if os.path.lexists(full):
                    tar.add(full, arcname=rel, filter=_state_member)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return path


def restore_backup(config_dir: str, archive: str = "") -> str:
    """Restore validated JARVIS state from a backup (the newest if none named).

    Links and special files are rejected. Invalid archive members are checked
    before extraction; filesystem failures during extraction are not transactional.
    Restart HA afterwards to load restored state.
    """
    bdir = os.path.join(config_dir, _BACKUP_SUBDIR)
    if not archive:
        cands = glob.glob(os.path.join(bdir, "jarvis-state-*.tar.gz"))
        if not cands:
            raise FileNotFoundError(f"no JARVIS backups found in {bdir}")
        archive = max(cands, key=lambda p: (os.stat(p).st_mtime_ns, p))
    elif not os.path.isabs(archive):
        archive = os.path.join(bdir, archive)
    if not os.path.exists(archive):
        raise FileNotFoundError(archive)
    if not hasattr(tarfile, "data_filter"):
        raise RuntimeError("Safe backup restore requires tarfile.data_filter")

    def validated(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo:
        _state_member(member)
        target = Path(destination)
        for part in PurePosixPath(member.name).parts:
            target = target / part
            if target.is_symlink():
                raise ValueError(f"Restore destination contains a symlink: {target}")
        return tarfile.data_filter(member, destination)

    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            validated(member, config_dir)
        tar.extractall(config_dir, members=members, filter=validated)
    return archive
