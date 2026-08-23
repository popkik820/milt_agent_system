import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.node.claim_checker_node import _build_prompt as build_checker_prompt
from agent.node.claim_proposer_node import _build_prompt as build_proposer_prompt
from agent.node.safe_reject_node import _reject_material


def test_verification_prompts_are_readable_chinese():
    checker_prompt = build_checker_prompt(
        [{"claim_id": "c1", "claim_text": "机床开动前必须关好防护门。"}],
        [{"source_file": "a.pdf", "chunk_id": "chunk1", "text": "机床开动前，必须关好机床防护门。"}],
    )
    proposer_prompt = build_proposer_prompt(
        "qa",
        {"payload": {"answer": "机床开动前必须关好防护门。"}},
    )

    assert "独立事实核验 Agent" in checker_prompt
    assert "只能依据 evidence 判断 claims" in checker_prompt
    assert "Claim Proposer" in proposer_prompt
    assert "拆分可核验专业事实" in proposer_prompt
    assert "浣犳槸" not in checker_prompt
    assert "浣犳槸" not in proposer_prompt


def test_safe_reject_text_is_readable_chinese():
    rejected = _reject_material(
        "qa",
        {
            "meta": {"content_type": "qa"},
            "payload": {"question": "库外问题"},
        },
    )

    assert rejected["summary"] == "当前知识库证据不足，暂不输出确定性结论。"
    assert rejected["payload"]["answer"] == "当前知识库未提供足够依据，暂不提供确定性结论。"
    assert "褰撳墠" not in rejected["summary"]
    assert "褰撳墠" not in rejected["payload"]["answer"]
