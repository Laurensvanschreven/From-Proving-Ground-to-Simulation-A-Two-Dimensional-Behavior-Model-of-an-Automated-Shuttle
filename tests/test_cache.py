"""A cached file is returned only when it was built from the current sources."""
import pytest

from common import cache


def test_round_trip(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("a")
    fp = cache.fingerprint(str(source), "v1")
    cache.save(str(tmp_path / "c.pkl"), {"x": 1}, fp)
    assert cache.load(str(tmp_path / "c.pkl"), fp, "rebuild") == {"x": 1}


def test_changed_source_or_version_is_stale(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("a")
    cache.save(str(tmp_path / "c.pkl"), 1, cache.fingerprint(str(source), "v1"))
    source.write_text("b")
    with pytest.raises(cache.StaleCacheError, match="out of date; run `rebuild`"):
        cache.load(str(tmp_path / "c.pkl"), cache.fingerprint(str(source), "v1"), "rebuild")
    assert cache.fingerprint(str(source), "v1") != cache.fingerprint(str(source), "v2")


def test_missing_file_names_the_rebuild_command(tmp_path):
    with pytest.raises(cache.StaleCacheError, match="does not exist; run `python -m x`"):
        cache.load(str(tmp_path / "missing.pkl"), "fp", "python -m x")
