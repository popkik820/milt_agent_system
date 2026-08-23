import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.node.verification_router import verification_router


def _route(state):
    return verification_router(state).goto


def test_verified_when_all_claims_are_supported():
    route = _route(
        {
            "claim_checks": [
                {"label": "supported", "evidence_refs": [{"chunk_id": "a"}]},
                {"label": "supported", "evidence_refs": [{"chunk_id": "b"}]},
            ]
        }
    )

    assert route == "verified_persistence_node"


def test_rewrites_mixed_supported_and_partial_before_accepting():
    route = _route(
        {
            "content_type": "qa",
            "claim_checks": [
                {"label": "supported", "evidence_refs": [{"chunk_id": "a"}]},
                {"label": "partial", "evidence_refs": [{"chunk_id": "b"}]},
            ],
            "verification_rewrite_count": 0,
        }
    )

    assert route == "rewrite_node"


def test_accepts_grounded_partial_qa_after_rewrite_limit():
    route = _route(
        {
            "content_type": "qa",
            "claim_checks": [
                {"label": "supported", "evidence_refs": [{"chunk_id": "a"}]},
                {"label": "partial", "evidence_refs": [{"chunk_id": "b"}]},
            ],
            "verification_rewrite_count": 1,
        }
    )

    assert route == "verified_persistence_node"


def test_rejects_unsupported_after_retry_and_rewrite_limits():
    route = _route(
        {
            "content_type": "qa",
            "claim_checks": [
                {"label": "supported", "evidence_refs": [{"chunk_id": "a"}]},
                {"label": "unsupported", "evidence_refs": []},
            ],
            "verification_retrieval_count": 1,
            "verification_rewrite_count": 1,
        }
    )

    assert route == "safe_reject_node"


def test_rejects_conflict_after_retry_and_rewrite_limits():
    route = _route(
        {
            "content_type": "qa",
            "claim_checks": [
                {"label": "conflict", "evidence_refs": [{"chunk_id": "a"}]},
            ],
            "verification_retrieval_count": 1,
            "verification_rewrite_count": 1,
        }
    )

    assert route == "safe_reject_node"
