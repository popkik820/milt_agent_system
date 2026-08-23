import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.node.claim_checker_node import _normalize_check


def test_normalize_check_accepts_label_field():
    check = _normalize_check(
        {
            "claim_id": "qa_0001",
            "label": "supported",
            "evidence_refs": [{"chunk_id": "chunk-a"}],
        }
    )

    assert check["label"] == "supported"
    assert check["evidence_refs"] == [{"chunk_id": "chunk-a"}]


def test_normalize_check_accepts_status_field_from_llm():
    check = _normalize_check(
        {
            "claim_id": "qa_0001",
            "status": "supported",
            "evidence_refs": [{"chunk_id": "chunk-a"}],
        }
    )

    assert check["label"] == "supported"


def test_normalize_check_accepts_string_evidence_refs_from_llm():
    check = _normalize_check(
        {
            "claim_id": "qa_0001",
            "status": "supported",
            "evidence_refs": ["chunk-a", "chunk-b"],
        }
    )

    assert check["evidence_refs"] == [{"chunk_id": "chunk-a"}, {"chunk_id": "chunk-b"}]
