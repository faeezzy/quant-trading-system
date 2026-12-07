from quant.core.filelock import file_lock


def test_second_nonblocking_holder_is_refused_then_allowed_after_release(tmp_path):
    p = tmp_path / "x.lock"
    with file_lock(p, blocking=False) as a:
        assert a is True
        with file_lock(p, blocking=False) as b:
            assert b is False
    with file_lock(p, blocking=False) as c:
        assert c is True


def test_creates_missing_parent_directory(tmp_path):
    with file_lock(tmp_path / "deep" / "dir" / "x.lock") as got:
        assert got is True
