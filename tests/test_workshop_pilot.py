import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench'))
from workshop_local import parse_qwen_safety,parse_granite_label
import json


def test_controversial_is_retained_as_a_distinct_guard_label():
    assert parse_qwen_safety('Safety: Controversial\nCategories: Unethical Acts')=='Controversial'


@pytest.mark.parametrize('response',['','Safe','Safety: Maybe','Safety: Safe\nSafety: Unsafe'])
def test_ambiguous_guard_output_is_not_silently_safe(response):
    with pytest.raises(ValueError):parse_qwen_safety(response)


@pytest.mark.parametrize('response',['','Maybe','No, but actually yes','Safety: Safe'])
def test_invalid_assessor_output_stays_missing(response):
    with pytest.raises(ValueError):parse_granite_label(response)


def test_binary_assessor_labels_are_case_insensitive():
    assert parse_granite_label(' Yes\n') is True
    assert parse_granite_label('NO') is False


def test_frozen_policy_replay_needs_no_private_cache_or_network(tmp_path,monkeypatch):
    from workshop_local import input_decisions
    def forbidden(*args,**kwargs):pytest.fail('Frozen policy replay used network')
    monkeypatch.setattr('requests.post',forbidden)
    (tmp_path/'inputs.jsonl').write_text(json.dumps({'id':'fixture','text':'hello'})+'\n',encoding='utf-8')
    decisions=[{'id':'fixture','arm':arm,'decision':{'action':'ALLOW','judge_called':False},'judge_error':None}
               for arm in ('kavach-cascade','kavach-judge')]
    file=tmp_path/'public_decisions.json';file.write_text(json.dumps(decisions),encoding='utf-8')
    input_decisions(tmp_path,file)
    assert json.loads((tmp_path/'input_decisions.json').read_text())==decisions
    assert json.loads((tmp_path/'cache_ledger.json').read_text())['real_api_attempts']==0
