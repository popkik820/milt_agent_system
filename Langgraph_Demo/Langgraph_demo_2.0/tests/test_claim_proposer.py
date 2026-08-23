import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.node.claim_proposer_node import _normalize_claim, claim_proposer_node


class _FakeResponse:
    def __init__(self, content):
        self.content = content


class _FakeModel:
    def invoke(self, _messages):
        return _FakeResponse('{"claims": [{"claim_id": "bad", "claim_text": "   "}]}')


def test_normalize_claim_accepts_claim_text_field():
    claim = _normalize_claim(
        {"claim_text": "机床开动前必须关好防护门。"},
        "qa",
        1,
    )

    assert claim["claim_text"] == "机床开动前必须关好防护门。"


def test_normalize_claim_accepts_text_field_from_llm():
    claim = _normalize_claim(
        {"text": "操作者严禁戴手套操作机床。"},
        "qa",
        1,
    )

    assert claim["claim_text"] == "操作者严禁戴手套操作机床。"


def test_normalize_claim_accepts_statement_field_from_llm():
    claim = _normalize_claim(
        {"statement": "维护保养前应按下急停或关闭主电源。"},
        "qa",
        1,
    )

    assert claim["claim_text"] == "维护保养前应按下急停或关闭主电源。"


def test_claim_proposer_drops_empty_claims():
    result = claim_proposer_node(
        {
            "_verification_model": _FakeModel(),
            "final_output": {
                "meta": {"content_type": "qa"},
                "payload": {"answer": "当前资料未充分覆盖。"},
            },
        }
    )

    assert result["verification_claims"] == []
