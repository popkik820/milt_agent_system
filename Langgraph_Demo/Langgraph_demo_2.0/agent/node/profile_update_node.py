from __future__ import annotations

from agent.node.node_logging import log_node_runtime
from agent.state import OverallState
from agent.tools.profile_tools import apply_profile_update_suggestions


@log_node_runtime("profile_update_node")
def profile_update_node(state: OverallState) -> OverallState:
    suggestions = state.get("profile_update_suggestions")
    if not isinstance(suggestions, dict) or not suggestions:
        return {"profile_update_result": {"accepted": False, "reason": "no_suggestions"}}
    result = apply_profile_update_suggestions(
        user_id=str(state.get("user_id") or "default_user"),
        request_id=str(state.get("request_id") or ""),
        suggestions=suggestions,
        storage_root=state.get("_storage_root"),
    )
    return {"profile_update_result": result}
