"""Checksums tell a rebuilt split from a different one."""
import gzip
import json

from igt_dict_mt import verify


def test_verify(tmp_path, monkeypatch, capsys):
    rows = [tmp_path / f"{i}.jsonl.gz" for i in (1, 2, 3)]
    for p, r in zip(rows, ({"a": 1, "b": 2}, {"b": 2, "gloss_source": "gold", "a": 1}, {"a": 1, "b": 3})):
        p.write_bytes(gzip.compress(json.dumps(r).encode()))
    h = [verify.content_sha256(p) for p in rows]
    assert h[0] == h[1] != h[2]
    good = tmp_path / "data/a/x.gz"
    good.parent.mkdir(parents=True)
    good.write_bytes(gzip.compress(b"one"))
    (tmp_path / "data/checksums.json").write_text(json.dumps({"a": {"x.gz": verify.content_sha256(good)}, "b": {"y.gz": "0"}}))
    monkeypatch.setattr(verify, "resolve", lambda p: tmp_path / p)
    assert verify.verify_splits() == 0 and "not built" in capsys.readouterr().out
    good.write_bytes(gzip.compress(b"two"))
    assert verify.verify_splits() == 1


def test_plain_files_are_hashed_too(tmp_path):
    (tmp_path / "x.csv").write_bytes(b"one")
    (tmp_path / "x.csv.gz").write_bytes(gzip.compress(b"one"))
    assert verify.content_sha256(tmp_path / "x.csv") == verify.content_sha256(tmp_path / "x.csv.gz")
