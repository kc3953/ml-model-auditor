import json

import nbformat as nbf
import pytest

from auditor import parser
from auditor.agent import run_static
from auditor.parser import UploadError, parse_csv, parse_pipeline


def nb(*cells):
    return nbf.writes(nbf.v4.new_notebook(cells=list(cells))).encode()


@pytest.mark.parametrize("name, data", [
    ("a.txt", b"x"), ("a.py", b"def ("), ("a.py", b"# only a comment"), ("a.py", b"\xff\xfe\x00"), ("a.ipynb", b"not json"),
    ("a.ipynb", b"[]"), ("a.ipynb", json.dumps({"cells": 3}).encode()), ("a.ipynb", nb(nbf.v4.new_markdown_cell("hi"))),
])
def test_bad_uploads_give_friendly_errors(name, data):
    with pytest.raises(UploadError):
        parse_pipeline(name, data)


def test_size_limits(monkeypatch):
    monkeypatch.setattr(parser, "MAX_CODE_BYTES", 5)
    with pytest.raises(UploadError):
        parse_pipeline("a.py", b"x = 123456")


def test_magics_keep_line_numbers_and_broken_cells_are_reported():
    p = parse_pipeline("a.ipynb", nb(nbf.v4.new_code_cell("%matplotlib inline\n!pip install x\nx = 1"), nbf.v4.new_code_cell("def (")))
    assert p.units[0].tree.body[-1].lineno == 3
    assert any("Cell 2" in x for x in p.limitations)


def test_uploaded_code_is_never_executed(tmp_path):
    marker = tmp_path / "ran"
    code = f"open({str(marker)!r}, 'w').write('x')\n"
    run_static(parse_pipeline("a.py", code.encode()))
    run_static(parse_pipeline("a.ipynb", nb(nbf.v4.new_code_cell(code))))
    assert not marker.exists()


def test_deeply_nested_and_recursive_code_is_survivable():
    deep = "x = " + "+".join(["1"] * 3000)
    for code in (deep, "def f(a):\n    return f(a)\nf(1)"):
        try:
            run_static(parse_pipeline("a.py", code.encode()))
        except UploadError:
            pass


def test_csv():
    df, notes = parse_csv(b"a,b\n1,2\n")
    assert df.shape == (1, 2) and not notes
    for bad in (b"", b"a\n1\n", b"a,b\n"):
        with pytest.raises(UploadError):
            parse_csv(bad)
