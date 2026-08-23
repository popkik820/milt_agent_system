from __future__ import annotations

import argparse
import json

from agent.graph import graph


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ask the LangGraph demo 2.0 agent.")
    parser.add_argument("question", help="Question to ask the agent.")
    parser.add_argument("--content-type", default="qa", help="Agent content type, default: qa.")
    parser.add_argument("--user-id", default="user_001")
    parser.add_argument("--course-id", default="cnc_lathe")
    return parser


def main() -> None:
    args = create_parser().parse_args()
    result = graph.invoke(
        {
            "raw_prompt": args.question,
            "content_type": args.content_type,
            "request_id": "local_cli_query",
            "user_id": args.user_id,
            "course_id": args.course_id,
        }
    )
    rag_package = result.get("rag_package") or {}
    output = {
        "task": result.get("task"),
        "rag_questions": result.get("rag_questions"),
        "rag_answer": rag_package.get("answer"),
        "citations": rag_package.get("citations"),
        "verification_decision": result.get("verification_decision"),
        "final_output": result.get("final_output"),
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
