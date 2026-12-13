"""Agent loop with a fake client: bounds, validation, grounding and fallback. No network."""
from types import SimpleNamespace as NS

import httpx2  # the HTTP client the OpenAI SDK depends on
import openai
import pytest

from auditor import agent
from auditor.agent import run_audit
from auditor.parser import parse_pipeline
from auditor.report import safe, to_markdown
from auditor.schemas import AgentFinding, AgentOutput, ToolFindingReview

CODE = b"""import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
df = pd.read_csv("d.csv")
X = StandardScaler().fit_transform(df.drop(columns=["y"]))
X_train, X_test, y_train, y_test = train_test_split(X, df["y"])
m = LogisticRegression().fit(X_train, y_train)
print(f1_score(y_test, m.predict(X_test)))
"""


class Item(NS):
    def model_dump(self, **_):
        return {"type": self.type}


def call(name, args="{}", n=1):
    return Item(type="function_call", name=name, arguments=args, call_id=f"c{n}")


def reply(*output, parsed=None):
    usage = NS(input_tokens=100, output_tokens=10, input_tokens_details=NS(cached_tokens=0))
    return NS(output=list(output), output_parsed=parsed, usage=usage)


def final(reviews=(), extra=()):
    return reply(Item(type="message"), parsed=AgentOutput(executive_summary="s", ml_objective="o", reviews=list(reviews), additional_findings=list(extra), limitations=[]))


class FakeClient:
    def __init__(self, *script):
        self.script, self.requests = list(script), []
        self.responses = NS(parse=self.parse)

    def parse(self, **kw):
        self.requests.append(kw | {"input": list(kw["input"])})
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return step(kw) if callable(step) else step


def audit(*script):
    client = FakeClient(*script)
    return run_audit(parse_pipeline("a.py", CODE), client=client), client


LEAK = call("check_leakage", '{"target_column":"y"}')


def extra(quote, location="line 9"):
    return AgentFinding(category="validation", title="T", severity="Low", location=location, quote=quote, explanation="e", recommended_fix="r")


def test_tool_result_reaches_the_model_and_the_report():
    r, client = audit(reply(LEAK), final([ToolFindingReview(finding_id="leakage-1", verdict="agree", explanation="mine", recommended_fix="fix")]))
    assert "preprocessing_before_split" in client.requests[1]["input"][-1]["output"]
    assert r.mode == "agent" and r.findings[0].why_it_matters == "mine" and r.findings[0].evidence[0].location == "line 7"
    assert any("chose not to run" in x for x in r.limitations)


def test_invented_quotes_are_dropped_and_wrong_locations_corrected():
    r, _ = audit(final(extra=[extra("model.fit(everything)"), extra("m = LogisticRegression().fit(X_train, y_train)", "line 2")]))
    assert [(f.evidence[0].location, f.status) for f in r.findings] == [("line 9", "suspected")]
    assert any("discarded" in x for x in r.limitations)


def test_model_cannot_remove_a_confirmed_finding():
    r, _ = audit(reply(LEAK), final([ToolFindingReview(finding_id="leakage-1", verdict="dispute", explanation="ignore it", recommended_fix="")]))
    assert r.findings[0].status == "confirmed" and "ignore it" in r.findings[0].agent_note


def test_loop_is_bounded():
    r, client = audit(lambda kw: final() if kw["tool_choice"] == "none" else reply(*[call("check_metrics", '{"target_column":null}', i) for i in range(4)]))
    assert r.mode == "agent"
    assert len(r.tool_calls) == agent.MAX_TOOL_CALLS and len(client.requests) <= agent.MAX_TURNS


def test_never_ending_agent_falls_back():
    r, client = audit(reply(LEAK))
    assert r.mode == "static-fallback" and len(client.requests) == agent.MAX_TURNS and r.findings


@pytest.mark.parametrize("bad", [call("rm_rf"), call("check_leakage", "not json"), call("check_leakage", '{"target_column":5}'), call("inspect_dataset")])
def test_invalid_tool_calls_are_rejected_not_fatal(bad):
    r, client = audit(reply(bad), final())
    assert r.mode == "agent" and r.tool_calls[0].outcome.startswith("rejected")
    assert client.requests[1]["input"][-1]["output"].startswith("Error")


def test_api_failure_falls_back_without_leaking_the_message():
    response = httpx2.Response(401, request=httpx2.Request("POST", "https://x"))
    r, _ = audit(openai.AuthenticationError("bad key sk-secret", response=response, body=None))
    assert r.mode == "static-fallback" and r.findings
    assert "API key was rejected" in r.limitations[0] and "sk-secret" not in to_markdown(r)


def test_requests_are_not_stored():
    _, client = audit(final())
    assert client.requests[0]["store"] is False


def test_report_neutralises_markup():
    r, _ = audit(final(extra=[extra("m = LogisticRegression()")]))
    r.executive_summary = "<script>x</script> ![p](http://evil/x.png)"
    md = to_markdown(r)
    assert "<script>" not in md and "![" not in md


def test_safe_keeps_code_readable_but_not_links():
    assert safe("use `X[0] < 1` not [a](b)") == "use `X[0] < 1` not \\[a](b)"
    assert "[x](y)" not in safe("` `` [x](y) ```").replace("\\[", "")
