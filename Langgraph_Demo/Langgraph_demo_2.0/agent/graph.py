from __future__ import annotations

import logging
import sys
from pathlib import Path

from langgraph.graph import END, START, StateGraph

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.node.generation_router import generation_router
from agent.node.claim_checker_node import claim_checker_node
from agent.node.claim_proposer_node import claim_proposer_node
from agent.node.evidence_retrieval_node import evidence_retrieval_node
from agent.node.evidence_selector_node import evidence_selector_node
from agent.node.generators import (
    lecture_generator,
    practice_guide_generator,
    qa_answer_generator,
    question_generator,
)
from agent.node.chapter_manifest_loader_node import chapter_manifest_loader_node
from agent.node.feedback_node import feedback_node
from agent.node.feedback_context_loader_nodes import qa_feedback_context_loader_node, quiz_feedback_context_loader_node
from agent.node.learning_status_router import learning_status_router
from agent.node.learning_path_resolver_node import learning_path_resolver_node
from agent.node.multi_generation_node import multi_generation_node
from agent.node.operation_review_nodes import (
    measurement_compare_node,
    operation_profile_update_node,
    operation_review_node,
    operation_submission_loader_node,
    submission_validation_node,
    vl_analysis_node,
    workpiece_standard_loader_node,
)
from agent.node.personalization_node import personalization_node
from agent.node.progress_branch_nodes import (
    chapter_resource_loader_node,
    course_resource_quiz_selection_node,
    gap_focus_analysis_node,
    knowledge_gap_loader_node,
    progress_patch_generation_node,
    progress_patch_rag_node,
    progress_quiz_generation_node,
    progress_quiz_rag_node,
    progress_quiz_storage_node,
    progress_rag_planner_node,
    quiz_strategy_node,
    quiz_adaptation_context_node,
)
from agent.node.progress_advance_node import progress_advance_node
from agent.node.rag_node import rag_node
from agent.node.risk_normalizer_node import risk_normalizer_node
from agent.node.rewrite_node import rewrite_node
from agent.node.safe_reject_node import safe_reject_node
from agent.node.input_router import input_router
from agent.state import OverallState
from agent.node.verification_prepare_node import verification_prepare_node
from agent.node.verification_query_planner_node import verification_query_planner_node
from agent.node.verification_router import verification_router
from agent.node.verified_persistence_node import verified_persistence_node


LOGGER = logging.getLogger("agent.graph")


def build_graph():
    LOGGER.info("building agent graph with learning status nodes: learning_status_router, feedback_node, progress_advance_node")
    builder = StateGraph(state_schema=OverallState)
    builder.add_node("input_router", input_router, destinations=("rag_node", "learning_status_router"))
    builder.add_node("rag_node", rag_node)
    builder.add_node(
        "generation_router",
        generation_router,
        destinations=(
            "multi_generation_node",
            "question_generator",
            "lecture_generator",
            "practice_guide_generator",
            "qa_answer_generator",
        ),
    )
    builder.add_node("multi_generation_node", multi_generation_node)
    builder.add_node("question_generator", question_generator)
    builder.add_node("lecture_generator", lecture_generator)
    builder.add_node("practice_guide_generator", practice_guide_generator)
    builder.add_node("qa_answer_generator", qa_answer_generator)

    # Learning status branch: feedback writes profile data, next_step will advance progress.
    builder.add_node(
        "learning_status_router",
        learning_status_router,
        destinations=(
            "feedback_node",
            "learning_path_resolver_node",
            "workpiece_standard_loader_node",
            "quiz_feedback_context_loader_node",
            "qa_feedback_context_loader_node",
        ),
    )
    builder.add_node("quiz_feedback_context_loader_node", quiz_feedback_context_loader_node)
    builder.add_node("qa_feedback_context_loader_node", qa_feedback_context_loader_node)
    builder.add_node("feedback_node", feedback_node)
    builder.add_node("learning_path_resolver_node", learning_path_resolver_node, destinations=("progress_advance_node",))
    builder.add_node("progress_advance_node", progress_advance_node, destinations=("chapter_manifest_loader_node",))
    builder.add_node("chapter_manifest_loader_node", chapter_manifest_loader_node)
    builder.add_node("knowledge_gap_loader_node", knowledge_gap_loader_node)
    builder.add_node("gap_focus_analysis_node", gap_focus_analysis_node)
    builder.add_node("chapter_resource_loader_node", chapter_resource_loader_node)
    builder.add_node("quiz_adaptation_context_node", quiz_adaptation_context_node)
    builder.add_node("progress_rag_planner_node", progress_rag_planner_node)
    builder.add_node("progress_patch_rag_node", progress_patch_rag_node)
    builder.add_node("progress_quiz_rag_node", progress_quiz_rag_node)
    builder.add_node("progress_patch_generation_node", progress_patch_generation_node)
    builder.add_node(
        "quiz_strategy_node",
        quiz_strategy_node,
        destinations=("progress_quiz_rag_node", "course_resource_quiz_selection_node"),
    )
    builder.add_node("course_resource_quiz_selection_node", course_resource_quiz_selection_node)
    builder.add_node("progress_quiz_generation_node", progress_quiz_generation_node)
    builder.add_node("progress_quiz_storage_node", progress_quiz_storage_node)
    builder.add_node("personalization_node", personalization_node)
    builder.add_node("verification_prepare_node", verification_prepare_node)
    builder.add_node("claim_proposer_node", claim_proposer_node)
    builder.add_node("risk_normalizer_node", risk_normalizer_node)
    builder.add_node("evidence_selector_node", evidence_selector_node)
    builder.add_node("claim_checker_node", claim_checker_node)
    builder.add_node(
        "verification_router",
        verification_router,
        destinations=(
            "verified_persistence_node",
            "verification_query_planner_node",
            "rewrite_node",
            "safe_reject_node",
        ),
    )
    builder.add_node("verification_query_planner_node", verification_query_planner_node)
    builder.add_node("evidence_retrieval_node", evidence_retrieval_node)
    builder.add_node("rewrite_node", rewrite_node)
    builder.add_node("safe_reject_node", safe_reject_node)
    builder.add_node("verified_persistence_node", verified_persistence_node)
    builder.add_node("workpiece_standard_loader_node", workpiece_standard_loader_node)
    builder.add_node("operation_submission_loader_node", operation_submission_loader_node)
    builder.add_node("submission_validation_node", submission_validation_node)
    builder.add_node("vl_analysis_node", vl_analysis_node)
    builder.add_node("measurement_compare_node", measurement_compare_node)
    builder.add_node("operation_review_node", operation_review_node)
    builder.add_node("operation_profile_update_node", operation_profile_update_node)
    
    builder.add_edge(START, "input_router")
    builder.add_edge("rag_node", "generation_router")
    builder.add_edge("multi_generation_node", "personalization_node")
    builder.add_edge("question_generator", "personalization_node")
    builder.add_edge("lecture_generator", "personalization_node")
    builder.add_edge("practice_guide_generator", "personalization_node")
    builder.add_edge("qa_answer_generator", "personalization_node")
    builder.add_edge("quiz_feedback_context_loader_node", END)
    builder.add_edge("qa_feedback_context_loader_node", "feedback_node")
    builder.add_edge("feedback_node", END)
    builder.add_edge("chapter_manifest_loader_node", "knowledge_gap_loader_node")
    builder.add_edge("knowledge_gap_loader_node", "gap_focus_analysis_node")
    builder.add_edge("gap_focus_analysis_node", "chapter_resource_loader_node")
    builder.add_edge("chapter_resource_loader_node", "quiz_adaptation_context_node")
    builder.add_edge("quiz_adaptation_context_node", "progress_rag_planner_node")
    builder.add_edge("progress_rag_planner_node", "progress_patch_rag_node")
    builder.add_edge("progress_patch_rag_node", "progress_patch_generation_node")
    builder.add_edge("progress_patch_generation_node", "quiz_strategy_node")
    builder.add_edge("progress_quiz_rag_node", "progress_quiz_generation_node")
    builder.add_edge("course_resource_quiz_selection_node", "progress_quiz_storage_node")
    builder.add_edge("progress_quiz_generation_node", "progress_quiz_storage_node")
    builder.add_edge("progress_quiz_storage_node", "personalization_node")
    builder.add_edge("personalization_node", "verification_prepare_node")
    builder.add_edge("verification_prepare_node", "claim_proposer_node")
    builder.add_edge("claim_proposer_node", "risk_normalizer_node")
    builder.add_edge("risk_normalizer_node", "evidence_selector_node")
    builder.add_edge("evidence_selector_node", "claim_checker_node")
    builder.add_edge("claim_checker_node", "verification_router")
    builder.add_edge("verification_query_planner_node", "evidence_retrieval_node")
    builder.add_edge("evidence_retrieval_node", "claim_checker_node")
    builder.add_edge("rewrite_node", "claim_proposer_node")
    builder.add_edge("verified_persistence_node", END)
    builder.add_edge("safe_reject_node", END)
    builder.add_edge("workpiece_standard_loader_node", "operation_submission_loader_node")
    builder.add_edge("operation_submission_loader_node", "submission_validation_node")
    builder.add_edge("submission_validation_node", "vl_analysis_node")
    builder.add_edge("vl_analysis_node", "measurement_compare_node")
    builder.add_edge("measurement_compare_node", "operation_review_node")
    builder.add_edge("operation_review_node", "operation_profile_update_node")
    builder.add_edge("operation_profile_update_node", END)
    return builder.compile()


graph = build_graph()


if __name__ == "__main__":
    import json
    from agent.graph import graph

    result = graph.invoke(
        {
            "content_type": "operation_review",
            "request_id": "req_operation_review_001",
            "user_id": "user_001",
            "course_id": "cnc_lathe",
            "chapter_id": "5.1",
            "task_id": "task_001",
            "workpiece_id": "lathe_part_001",
            "submission_id": "submission_real_001",

            "uploaded_images": [
                {
                    "name": "front_image",
                    "path": r"C:\Users\popkik\Desktop\front.jpg"
                },
                {
                    "name": "side_image",
                    "path": r"C:\Users\popkik\Desktop\side.jpg"
                }
            ],

            "measurement_params": {
                "outer_diameter_1": 20.01,
                "outer_diameter_2": 15.99,
                "total_length": 60.03
            }
        }
    )

    print(json.dumps(
        {
            "final_result": result.get("operation_review_result", {}).get("final_result"),
            "score": result.get("operation_review_result", {}).get("score"),
            "grade": result.get("operation_review_result", {}).get("grade"),
            "operation_review_paths": result.get("operation_review_paths"),
            "vl_analysis_result": result.get("vl_analysis_result"),
            "measurement_comparison_result": result.get("measurement_comparison_result"),
            "operation_review_result": result.get("operation_review_result"),
        },
        ensure_ascii=False,
        indent=2,
    ))
