import json
import os
import threading

import pytest

from agent import app_settings, atomic


def test_the_content_is_replaced_and_no_temporary_file_is_left(tmp_path):
    target = tmp_path / "a.txt"

    atomic.write_text_atomic(target, "one")
    atomic.write_text_atomic(target, "two")

    assert target.read_text(encoding="utf-8") == "two"
    assert [path.name for path in tmp_path.iterdir()] == ["a.txt"]


def test_missing_folders_are_created(tmp_path):
    atomic.write_bytes_atomic(tmp_path / "x" / "y" / "z.bin", b"\x00\x01")

    assert (tmp_path / "x" / "y" / "z.bin").read_bytes() == b"\x00\x01"


def test_a_failed_write_keeps_the_old_file_and_cleans_up(tmp_path, monkeypatch):
    target = tmp_path / "keep.txt"
    target.write_text("old", encoding="utf-8")

    def broken(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(atomic.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        atomic.write_text_atomic(target, "new")

    assert target.read_text(encoding="utf-8") == "old"
    assert [path.name for path in tmp_path.iterdir()] == ["keep.txt"]


def test_a_symlink_is_followed_not_replaced(tmp_path):
    real = tmp_path / "volume" / "settings.local.json"
    real.parent.mkdir()
    real.write_text("{}", encoding="utf-8")
    link = tmp_path / "data" / "settings.local.json"
    link.parent.mkdir()
    try:
        os.symlink(real, link)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are not available here")

    atomic.write_text_atomic(link, '{"a": 1}')

    assert link.is_symlink()  # the Docker image links its settings files into a mounted volume
    assert real.read_text(encoding="utf-8") == '{"a": 1}'


@pytest.mark.skipif(os.name == "nt", reason="file modes are not used on Windows")
def test_the_mode_of_an_existing_file_is_kept(tmp_path):
    target = tmp_path / "script.sh"
    target.write_text("#!/bin/sh\n", encoding="utf-8")
    target.chmod(0o750)

    atomic.write_text_atomic(target, "#!/bin/sh\necho hi\n")

    assert target.stat().st_mode & 0o777 == 0o750


def test_a_reader_never_sees_half_a_file(tmp_path):
    target = tmp_path / "data.json"
    atomic.write_text_atomic(target, json.dumps({"n": 0, "pad": ""}))
    stop = threading.Event()
    torn: list[str] = []

    def read() -> None:
        while not stop.is_set():
            try:
                json.loads(target.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                torn.append(str(exc))
            except OSError:
                pass  # Windows may refuse to open the file for the instant of the rename
            stop.wait(0.0005)

    readers = [threading.Thread(target=read) for _ in range(3)]
    for reader in readers:
        reader.start()
    try:
        for index in range(1, 150):
            atomic.write_text_atomic(target, json.dumps({"n": index, "pad": "x" * (index * 400)}))
    finally:
        stop.set()
        for reader in readers:
            reader.join()

    assert torn == []


def test_saving_the_app_settings_goes_through_the_atomic_writer(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(app_settings, "write_text_atomic", lambda path, text: seen.append(path) or atomic.write_text_atomic(path, text))

    app_settings.save_app_settings({"ui": {"theme": "dark"}}, tmp_path / "settings.local.json")

    assert seen == [tmp_path / "settings.local.json"]
