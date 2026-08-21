from __future__ import annotations

import logging
import sys
from pathlib import Path

from langgraph.graph import END, START, StateGraph

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.node.generation_router import generation_router
from agent.node.generators import (
    lecture_generator,
    practice_guide_generator,
    qa_answer_generator,
    question_generator,
)
from agent.node.feedback_node import feedback_node
from agent.node.learning_status_router import learning_status_router
from agent.node.multi_generation_node import multi_generation_node
from agent.node.personalization_node import personalization_node
from agent.node.progress_advance_node import progress_advance_node
from agent.node.rag_node import rag_node
from agent.node.input_router import input_router
from agent.state import OverallState


LOGGER = logging.getLogger("agent.graph")


def build_graph():
    LOGGER.info("building agent graph with learning status nodes: learning_status_router, feedback_node, progress_advance_node")
    builder = StateGraph(state_schema=OverallState)
    builder.add_node("input_router", input_router)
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
        destinations=("feedback_node", "progress_advance_node"),
    )
    builder.add_node("feedback_node", feedback_node)
    builder.add_node("progress_advance_node", progress_advance_node, destinations=("rag_node",))
    builder.add_node("personalization_node", personalization_node)
    
    builder.add_edge(START, "input_router")
    builder.add_edge("rag_node", "generation_router")
    builder.add_edge("multi_generation_node", "personalization_node")
    builder.add_edge("question_generator", "personalization_node")
    builder.add_edge("lecture_generator", "personalization_node")
    builder.add_edge("practice_guide_generator", "personalization_node")
    builder.add_edge("qa_answer_generator", "personalization_node")
    builder.add_edge("feedback_node", END)
    builder.add_edge("personalization_node", END)
    return builder.compile()


graph = build_graph()


if __name__ == "__main__":
    result = graph.invoke(
        {
            "raw_prompt": "围绕生成机床加工基本概念的基础测试题生成的证据约束型练习题",
            "content_type": "quiz",
        }
    )
    print(result)
