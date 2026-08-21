from __future__ import annotations

from agent.node.node_logging import log_node_runtime
from agent.state import OverallState
from agent.tools.profile_tools import load_profile_context


@log_node_runtime("profile_loader_node")
def profile_loader_node(state: OverallState) -> OverallState:
    user_id = str(state.get("user_id") or "default_user")
    context = load_profile_context(
        user_id=user_id,
        storage_root=state.get("_storage_root"),
    )
    return {
        "user_id": user_id,
        "profile_context": context,
        "profile_md_ref": context["profile_md_ref"],
        "profile_md_content": context["profile_md_content"],
    }
