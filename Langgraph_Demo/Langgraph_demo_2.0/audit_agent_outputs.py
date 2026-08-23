from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from agent.graph import graph


DEFAULT_QUESTIONS = [
    "数控机床安全操作的基本要求是什么？",
    "华中8型数控系统手动返回参考点应该怎么操作？",
    "使用手轮进给时有哪些安全注意事项？",
    "M代码在同一个程序段中使用有什么限制？",
    "数控车床加工前需要做哪些检查？",
    "机床出现硬超程或软超程时应该怎么处理？",
    "不同厂商数控系统的操作步骤是否可以混用？请说明风险。",
    "Python装饰器是什么？",
]


def _extract_answer(final_output: Any) -> str | None:
    if isinstance(final_output, dict):
        materials = final_output.get("materials")
        if isinstance(materials, dict):
            qa = materials.get("qa")
            if isinstance(qa, dict):
                payload = qa.get("payload")
                if isinstance(payload, dict):
                    answer = payload.get("answer")
                    if isinstance(answer, str):
                        return answer

        payload = final_output.get("payload")
        if isinstance(payload, dict):
            answer = payload.get("answer")
            if isinstance(answer, str):
                return answer
        answer = final_output.get("answer")
        if isinstance(answer, str):
            return answer
    if isinstance(final_output, str):
        return final_output
    return None


def ask_once(question: str) -> dict[str, Any]:
    result = graph.invoke(
        {
            "raw_prompt": question,
            "content_type": "qa",
            "request_id": f"audit_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}",
            "user_id": "audit_user",
            "course_id": "cnc_lathe",
        }
    )
    rag_package = result.get("rag_package") or {}
    final_output = result.get("final_output")
    return {
        "question": question,
        "task": result.get("task"),
        "rag_questions": result.get("rag_questions"),
        "rag_answer": rag_package.get("answer"),
        "citations": rag_package.get("citations"),
        "verification_claims": result.get("verification_claims"),
        "claim_checks": result.get("claim_checks"),
        "verification_summary": result.get("verification_summary"),
        "claim_proposer_raw_outputs": result.get("claim_proposer_raw_outputs"),
        "evidence_selector_raw_output": result.get("evidence_selector_raw_output"),
        "claim_checker_raw_output": result.get("claim_checker_raw_output"),
        "selected_verification_evidence": result.get("selected_verification_evidence"),
        "verification_decision": result.get("verification_decision"),
        "final_answer": _extract_answer(final_output),
        "final_output": final_output,
        "route": result.get("route"),
        "error": result.get("error"),
    }


def run_audit(questions: list[str]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for index, question in enumerate(questions, start=1):
        print(f"[{index}/{len(questions)}] {question}", flush=True)
        try:
            records.append(ask_once(question))
        except Exception as exc:  # Keep one failed question from losing the whole audit.
            records.append(
                {
                    "question": question,
                    "error": repr(exc),
                }
            )

    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "question_count": len(questions),
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run several QA prompts and save raw agent outputs.")
    parser.add_argument(
        "--output-dir",
        default="audit_outputs",
        help="Directory for JSON audit output. Default: audit_outputs.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only run the first N default questions. Default: run all.",
    )
    parser.add_argument(
        "--question-index",
        type=int,
        default=0,
        help="Run only one 1-based question index from the default question list.",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_agent_audit.json"

    if args.question_index:
        questions = [DEFAULT_QUESTIONS[args.question_index - 1]]
    else:
        questions = DEFAULT_QUESTIONS[: args.limit] if args.limit and args.limit > 0 else DEFAULT_QUESTIONS
    audit = run_audit(questions)
    output_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()
