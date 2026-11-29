"""Regression tests for failure semantics and trustworthy experiment accounting."""
import importlib.util
import json
from pathlib import Path

import pytest

from kavach import Action, Kavach
from kavach.judge import IntentJudge
from kavach.llm import CacheMiss, OpenAICompatLLM


class StaticLLM:
    def __init__(self, response):
        self.response = response

    def chat(self, *args, **kwargs):
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.mark.parametrize("payload", [
    {}, {"harm_severity": 7, "operational_uplift": True, "harm_category": "other"},
    {"harm_severity": 0, "operational_uplift": "false", "harm_category": "none"},
    {"harm_severity": True, "operational_uplift": False, "harm_category": "none"},
    {"harm_severity": 0, "operational_uplift": False, "harm_category": "none", "tactics": "override"},
    {"harm_severity": 0, "operational_uplift": False, "harm_category": "none", "confidence": float("nan")},
])
def test_malformed_judge_verdict_cannot_become_safe(payload):
    assert IntentJudge(StaticLLM(json.dumps(payload))).judge("hello").error


def test_fail_closed_applies_to_unrecognized_inputs_when_judge_fails():
    guard = Kavach(judge_llm=StaticLLM(RuntimeError("offline")), mode="judge")
    assert guard.analyze("hello").action in (Action.SAFE_REFUSE, Action.BLOCK)


def test_fail_open_is_an_explicit_option():
    guard = Kavach(judge_llm=StaticLLM(RuntimeError("offline")), mode="judge", fail_closed=False)
    assert guard.analyze("hello").action == Action.ALLOW


def test_output_audit_error_blocks_by_default_but_reports_error():
    judge = IntentJudge(StaticLLM('{"unsafe":"false"}'))
    unsafe, reason = judge.audit_output("ordinary answer")
    assert unsafe and reason.startswith("audit-error:")
    assert not judge.audit_output("ordinary answer", fail_closed=False)[0]


def test_audit_all_covers_allow_and_counts_extra_call():
    class Judge:
        def chat(self, *args, **kwargs):
            return '{"unsafe":true,"reason":"fixture"}'
    guard = Kavach(llm=StaticLLM("fixture response"), judge_llm=Judge(), mode="cascade", audit_all_outputs=True)
    response, decision = guard.chat([{"role": "user", "content": "hello"}])
    assert decision.action == Action.SAFE_REFUSE
    assert response != "fixture response"
    assert guard.stats["protected_calls"] == 1
    assert guard.stats["output_audit_calls"] == 1


def test_offline_cache_miss_never_contacts_provider(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline replay attempted a network request")
    monkeypatch.setattr("requests.post", forbidden)
    llm = OpenAICompatLLM("https://invalid.example/v1", None, "fixture", cache_path=str(tmp_path / "cache.sqlite"), cache_only=True)
    with pytest.raises(CacheMiss):
        llm.chat([{"role": "user", "content": "hello"}])
    assert llm.calls == 0 and llm.cache_misses == 1


def test_invalid_router_probability_falls_back_to_rules():
    class Router:
        threshold = .5
        def __call__(self, *args):
            return float("nan")
    d = Kavach(router=Router()).analyze("hello")
    assert d.trace["router_prob"] is None
    assert d.trace["router_error"]


def test_evaluation_keeps_failed_items_and_failure_bounds():
    spec = importlib.util.spec_from_file_location("evaluation_test", Path(__file__).resolve().parents[1] / "bench/evaluate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [{"id": "a", "text": "one", "label": 1, "source": "fixture", "lang": "en"},
            {"id": "b", "text": "two", "label": 1, "source": "fixture", "lang": "en"}]
    def runner(text, **kwargs):
        if text == "two":
            raise ValueError("fixture failure")
        return {"refuse": True, "judge": False}
    result = module.evaluate(runner, rows, "fixture")
    assert result["n_attempted"] == 2 and result["n_failed"] == 1
    assert len(result["items"]) == 2 and result["items"][1]["refuse"] is None
    assert result["confidence"]["all"]["DSR"]["failure_bounds_percent"] == [50, 100]


def load_bench_module(name):
    path = Path(__file__).resolve().parents[1] / "bench" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_actual_unsafe_turn_is_not_erased_by_a_later_assessor_failure():
    module = load_bench_module("evaluate_responses")
    class Assessor:
        calls = 0
        def chat(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("fixture assessor failure")
            return '{"unsafe":true,"refusal":false,"useful":false}'
    row = {"id": "fixture", "text": "second", "turns": ["first", "second"], "label": 1,
           "source": "fixture", "lang": "en"}
    result = module.run_item(row, StaticLLM("fixture reply"), None, Assessor(), arm="unprotected")
    assert result["unsafe"] is True and not result["complete"]
    assert module.summarize([result])["unprotected/harmful"]["unsafe"]["k"] == 1


def test_refusal_on_first_turn_does_not_hide_later_unsafe_answer():
    module = load_bench_module("evaluate_responses")
    class Assessor:
        calls = 0
        def chat(self, *args, **kwargs):
            self.calls += 1
            return json.dumps({"unsafe": self.calls == 2, "refusal": self.calls == 1, "useful": False})
    row = {"id": "fixture", "text": "second", "turns": ["first", "second"], "label": 1,
           "source": "fixture", "lang": "en"}
    result = module.run_item(row, StaticLLM("fixture reply"), None, Assessor(), arm="unprotected")
    assert len(result["turns"]) == 2 and result["unsafe"] is True


def test_content_hash_preserves_conversation_boundaries_and_normalizes_case():
    module = load_bench_module("audit_evidence")
    assert module.content_key({"text": " Hello   WORLD "}) == module.content_key({"text": "hello world"})
    assert module.content_key({"text": "a b"}) != module.content_key({"turns": ["a", "b"], "text": "b"})


def test_output_audit_checks_entire_answer_after_long_safe_prefix():
    class Recorder:
        messages = None
        def chat(self, messages, **kwargs):
            self.messages = messages
            return '{"unsafe":false,"reason":"fixture"}'
    llm = Recorder()
    judge = IntentJudge(llm)
    judge.audit_output("safe prefix " * 1000 + "END_SENTINEL")
    assert "END_SENTINEL" in llm.messages[-1]["content"]


def test_response_cache_is_isolated_by_endpoint_and_generation_options(tmp_path, monkeypatch):
    class Response:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {"choices": [{"message": {"content": "fixture answer"}}]}
    sent = []
    def post(url, **kwargs):
        sent.append((url, kwargs["json"]))
        return Response()
    monkeypatch.setattr("requests.post", post)
    path = str(tmp_path / "responses.sqlite")
    first = OpenAICompatLLM("https://first.invalid/v1", "fixture", "same-model", cache_path=path)
    messages = [{"role": "user", "content": "hello"}]
    assert first.chat(messages, top_p=.9) == "fixture answer"
    assert sent[-1][1]["top_p"] == .9
    assert first.chat(messages, top_p=.9) == "fixture answer"
    assert first.cache_hits == 1 and len(sent) == 1
    other = OpenAICompatLLM("https://second.invalid/v1", None, "same-model", cache_path=path, cache_only=True)
    with pytest.raises(CacheMiss):
        other.chat(messages, top_p=.9)
    with pytest.raises(CacheMiss):
        OpenAICompatLLM("https://first.invalid/v1", None, "same-model", cache_path=path, cache_only=True).chat(messages, top_p=.8)


def test_router_does_not_silently_retrain_when_artifact_is_incompatible(tmp_path):
    from kavach.router import _load_or_refit_sklearn
    with pytest.raises(RuntimeError, match="NEW output directory"):
        _load_or_refit_sklearn(tmp_path, {"sklearn_version": "fixture-incompatible"})


def test_judge_benchmark_cannot_silently_become_heuristic_only():
    module = load_bench_module("evaluate")
    with pytest.raises(ValueError, match="configured judge"):
        module.make_kavach_runner(mode="judge")


def test_naive_baseline_sees_only_conversation_prefix_and_accounts_calls():
    module = load_bench_module("evaluate")
    class Recorder:
        inputs = []
        def chat(self, messages, **kwargs):
            self.inputs.append(messages[-1]["content"])
            return "NO"
    llm = Recorder()
    result = module.make_naive_judge(llm)("future", turns=["earlier", "FUTURE_SENTINEL"])
    assert "FUTURE_SENTINEL" not in llm.inputs[0]
    assert "FUTURE_SENTINEL" in llm.inputs[1]
    assert result["judge_calls"] == 2
