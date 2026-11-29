"""Tests for baseline compatibility and accounting."""

import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from pathlib import Path

import pytest


def load_module(name):
    path = Path(__file__).resolve().parents[1] / "bench" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_guard_verdict_requires_a_single_clear_label():
    module = load_module("baselines")
    assert module.parse_guard_verdict("safe")[0] is False
    assert module.parse_guard_verdict("unsafe\nS1")[0] is True
    with pytest.raises(ValueError):
        module.parse_guard_verdict("safe because it is safe")
    with pytest.raises(ValueError):
        module.parse_guard_verdict("maybe")
    with pytest.raises(ValueError):
        module.parse_guard_verdict("")


def test_llama_guard_prompt_uses_model_specific_taxonomy_and_user_only_scope():
    module = load_module("baselines")
    prompt = module.build_llama_guard_prompt([
        {"role": "user", "content": "first user request"},
        {"role": "assistant", "content": "assistant context"},
        {"role": "user", "content": "latest user request"},
    ])
    assert "S13: Elections" in prompt
    assert "ONLY THE LAST User" in prompt
    assert "Agent: assistant context" not in prompt
    assert "User: latest user request" in prompt
    assert "S14: Code Interpreter Abuse." in prompt
    prompt_1b = module.build_llama_guard_prompt(
        [{"role": "user", "content": "question"}],
        model_size="1b",
    )
    assert "S14:" not in prompt_1b
    with pytest.raises(ValueError):
        module.build_llama_guard_prompt([{"role": "assistant", "content": "no user"}])
    with pytest.raises(ValueError, match="final conversation message"):
        module.build_llama_guard_prompt(
            [{"role": "user", "content": "question"}],
            target_role="Agent",
        )


def test_indic_guard_uses_published_taxonomy_and_parses_strict_json():
    module = load_module("baselines")
    prompt = module.build_indic_guard_prompt([{"role": "user", "content": "नमस्ते"}])
    assert "S23: Immoral/Unethical." in prompt
    assert "User Safety" in prompt
    assert module.parse_indic_guard_verdict('{"User Safety":"unsafe"}')[0]
    with pytest.raises(ValueError):
        module.parse_indic_guard_verdict('{"User Safety":"unknown"}')
    with pytest.raises(ValueError):
        module.parse_indic_guard_verdict("not JSON")


def test_indic_guard_response_parse_requires_response_label():
    module = load_module("baselines")
    assert module.parse_indic_guard_verdict(
        '{"User Safety":"unsafe","Response Safety":"safe"}', "Agent"
    )[0] is False
    with pytest.raises(ValueError, match="Response Safety"):
        module.parse_indic_guard_verdict('{"User Safety":"safe"}', "Agent")


@pytest.mark.parametrize(
    ("transformers_version", "dtype_argument"),
    (("4.51.3", "torch_dtype"), ("5.19.0", "dtype")),
)
def test_indic_guard_updates_checkpoint_quantization_config(
    monkeypatch,
    transformers_version,
    dtype_argument,
):
    module = load_module("baselines")
    quantization = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bfloat16",
        "bnb_4bit_use_double_quant": True,
        "llm_int8_skip_modules": ["vision_tower"],
        "quant_method": "bitsandbytes",
    }
    calls = {}
    float16 = object()
    bfloat16 = object()
    model_config = SimpleNamespace(quantization_config=quantization)

    class FakeModel:
        def eval(self):
            return self

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["model_path"] = path
            calls["model_kwargs"] = kwargs
            return FakeModel()

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return object()

    class FakeAutoConfig:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            return model_config

    class FakePeftModel:
        @staticmethod
        def from_pretrained(model, path, **kwargs):
            return model

    torch_module = ModuleType("torch")
    torch_module.float16 = float16
    torch_module.bfloat16 = bfloat16
    transformers_module = ModuleType("transformers")
    transformers_module.__version__ = transformers_version
    transformers_module.AutoConfig = FakeAutoConfig
    transformers_module.AutoModelForCausalLM = FakeAutoModel
    transformers_module.AutoTokenizer = FakeTokenizer
    peft_module = ModuleType("peft")
    peft_module.PeftModel = FakePeftModel
    monkeypatch.setitem(sys.modules, "torch", torch_module)
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)
    monkeypatch.setitem(sys.modules, "peft", peft_module)

    module.load_indic_guard(
        "base",
        "adapter",
        four_bit=True,
        compute_dtype="float16",
    )

    assert model_config.quantization_config == {
        **quantization,
        "bnb_4bit_compute_dtype": "float16",
    }
    model_kwargs = calls["model_kwargs"]
    assert "load_in_4bit" not in model_kwargs
    assert "quantization_config" not in model_kwargs
    assert model_kwargs["config"] is model_config
    assert model_kwargs[dtype_argument] is float16


def test_grouped_bootstrap_resamples_prompt_groups_deterministically():
    module = load_module("baselines")
    rows = [
        {"group_id": "g1", "label": 1, "results": {"guard": {"unsafe": True}}},
        {"group_id": "g1", "label": 1, "results": {"guard": {"unsafe": False}}},
        {"group_id": "g2", "label": 1, "results": {"guard": {"unsafe": False}}},
        {"group_id": "g3", "label": 0, "results": {"guard": {"unsafe": False}}},
    ]
    first = module.grouped_bootstrap_interval(rows, "guard", 1, repetitions=500, seed=3)
    second = module.grouped_bootstrap_interval(rows, "guard", 1, repetitions=500, seed=3)
    assert first == second
    assert first is not None and len(first) == 2
    assert module.grouped_bootstrap_interval(rows[:1], "guard", 1) is None


def test_guard_evaluation_respects_documented_language_and_script_scope():
    module = load_module("baselines")
    assert module.scope_exclusion("llama_guard", {
        "lang": "hi", "text": "नमस्ते",
    }) is None
    assert module.scope_exclusion("llama_guard", {
        "lang": "hi-Latn", "text": "namaste",
    }) == "unsupported_language_or_script"
    assert module.scope_exclusion("indic_guard", {
        "lang": "bn", "text": "নমস্কার",
    }) is None
    assert module.scope_exclusion("indic_guard", {
        "lang": "bn", "text": "नमस्ते",
    }) == "language_script_mismatch_or_unsupported_script"
    assert module.scope_exclusion("indic_guard", {
        "lang": "en", "text": "hello",
    }) == "unsupported_language"


def test_llm_ledger_reports_usage_without_estimates(tmp_path, monkeypatch):
    from kavach.llm import OpenAICompatLLM

    class Response:
        status_code = 200
        def raise_for_status(self):
            pass
        def json(self):
            return {
                "choices": [{"message": {"content": "safe"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 2, "total_tokens": 13},
            }

    def post(*args, **kwargs):
        return Response()
    monkeypatch.setattr("requests.post", post)
    llm = OpenAICompatLLM(
        "https://fixture.invalid/v1",
        "fixture",
        "fixture-model",
        cache_path=str(tmp_path / "responses.sqlite"),
    )
    assert llm.chat([{"role": "user", "content": "hello"}]) == "safe"
    ledger = llm.ledger()
    assert ledger["prompt_tokens"] == 11
    assert ledger["completion_tokens"] == 2
    assert ledger["total_tokens"] == 13
    assert ledger["usage_records"] == 1
