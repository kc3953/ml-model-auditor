"""The Streamlit page itself, driven headlessly in static mode."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def test_example_audit_in_static_mode(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Static checks only"
    next(b for b in at.button if b.label == "Audit ML Pipeline").click().run()
    assert not at.exception
    assert any("4 issues found" in m.value for m in at.markdown)
    labels = [e.label for e in at.expander]
    assert sum("confirmed" in x or "suspected" in x for x in labels) == 4
    assert any("Fix this first" in m.value for m in at.markdown)
    assert any("No AI agent" in i.value for i in at.info)


def test_agent_mode_needs_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("AI agent").run()
    assert next(b for b in at.button if b.label == "Audit ML Pipeline").disabled

