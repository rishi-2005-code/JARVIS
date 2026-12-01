"""Backup/restore of JARVIS state — archive, wipe, restore round-trip."""
import importlib.util
import io
import os
import tarfile
from pathlib import Path

import pytest

COMP = Path(__file__).resolve().parents[2] / "custom_components" / "jarvis"


def _load_backup():
    spec = importlib.util.spec_from_file_location("jarvis_backup", COMP / "backup.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


backup = _load_backup()


def test_backup_restore_roundtrip(tmp_path):
    cfg = str(tmp_path)
    os.makedirs(os.path.join(cfg, "jarvis"))
    with open(os.path.join(cfg, "jarvis", "knowledge.db"), "w") as file:
        file.write("KNOW")
    with open(os.path.join(cfg, "jarvis.db"), "w") as file:
        file.write("FTS")
    os.makedirs(os.path.join(cfg, "jarvis_memory"))
    with open(os.path.join(cfg, "jarvis_memory", "chroma.sqlite3"), "w") as file:
        file.write("CHROMA")

    arc = backup.create_backup(cfg)
    assert os.path.exists(arc) and arc.endswith(".tar.gz")

    # wipe, then restore the latest backup
    os.remove(os.path.join(cfg, "jarvis", "knowledge.db"))
    os.remove(os.path.join(cfg, "jarvis.db"))
    used = backup.restore_backup(cfg)
    assert used == arc
    with open(os.path.join(cfg, "jarvis", "knowledge.db")) as file:
        assert file.read() == "KNOW"
    with open(os.path.join(cfg, "jarvis.db")) as file:
        assert file.read() == "FTS"
    with open(os.path.join(cfg, "jarvis_memory", "chroma.sqlite3")) as file:
        assert file.read() == "CHROMA"


def test_restore_no_backup_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        backup.restore_backup(str(tmp_path))


def test_same_second_backups_are_distinct(tmp_path, monkeypatch):
    monkeypatch.setattr(backup.time, "strftime", lambda *_: "20261202-000000")
    state = tmp_path / "jarvis.db"
    state.write_text("first")
    first = backup.create_backup(str(tmp_path))
    state.write_text("second")
    second = backup.create_backup(str(tmp_path))
    assert first != second
    os.utime(first, ns=(1, 1))
    os.utime(second, ns=(2, 2))
    assert backup.restore_backup(str(tmp_path)) == second
    assert state.read_text() == "second"
    backup.restore_backup(str(tmp_path), first)
    assert state.read_text() == "first"


def test_failed_backup_leaves_no_partial_archive(tmp_path, monkeypatch):
    (tmp_path / "jarvis.db").write_text("state")

    def fail(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(tarfile.TarFile, "add", fail)
    with pytest.raises(OSError):
        backup.create_backup(str(tmp_path))
    assert not list((tmp_path / "jarvis_backups").iterdir())


def _write_member(tar, name, content=b"state"):
    member = tarfile.TarInfo(name)
    member.size = len(content)
    tar.addfile(member, io.BytesIO(content))


@pytest.mark.parametrize("name", ["../outside.txt", "jarvis/../configuration.yaml",
                                  "configuration.yaml", "/jarvis.db"])
def test_invalid_member_rejected_before_any_write(tmp_path, name):
    archive = tmp_path / "invalid.tar.gz"
    state = tmp_path / "jarvis.db"
    state.write_text("original")
    with tarfile.open(archive, "w:gz") as tar:
        _write_member(tar, "jarvis.db", b"replacement")
        _write_member(tar, name)
    with pytest.raises(ValueError):
        backup.restore_backup(str(tmp_path), str(archive))
    assert state.read_text() == "original"
    assert not (tmp_path / "configuration.yaml").exists()


def test_archive_symlink_is_rejected(tmp_path):
    archive = tmp_path / "links.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("jarvis/link")
        member.type = tarfile.SYMTYPE
        member.linkname = "target"
        tar.addfile(member)
    with pytest.raises(ValueError):
        backup.restore_backup(str(tmp_path), str(archive))
    assert not (tmp_path / "jarvis").exists()


def test_existing_destination_symlink_is_rejected(tmp_path):
    archive = tmp_path / "state.tar.gz"
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "jarvis").symlink_to(other, target_is_directory=True)
    with tarfile.open(archive, "w:gz") as tar:
        _write_member(tar, "jarvis/data.txt")
    with pytest.raises(ValueError):
        backup.restore_backup(str(tmp_path), str(archive))
    assert not (other / "data.txt").exists()


def test_restore_fails_closed_without_data_filter(tmp_path, monkeypatch):
    archive = tmp_path / "state.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        _write_member(tar, "jarvis.db")
    monkeypatch.delattr(tarfile, "data_filter")
    with pytest.raises(RuntimeError, match="data_filter"):
        backup.restore_backup(str(tmp_path), str(archive))
    assert not (tmp_path / "jarvis.db").exists()
