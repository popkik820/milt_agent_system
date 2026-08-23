import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agent.node.input_router import parse_llm_input_output


def test_parse_llm_input_output_rejects_meta_prompt_result():
    raw_prompt = "数控机床安全操作的基本要求是什么？"
    llm_output = """
    {
      "task": "解析用户原始提示词并提取RAG检索问题",
      "rag_questions": [
        "如何处理用户原始提示词以提炼任务",
        "如何设计适合RAG检索的具体问题",
        "RAG检索问题应覆盖哪些关键方向"
      ]
    }
    """

    parsed = parse_llm_input_output(llm_output, raw_prompt)

    assert "数控机床安全操作" in parsed["task"]
    assert all("用户原始提示词" not in question for question in parsed["rag_questions"])
    assert all("RAG检索问题" not in question for question in parsed["rag_questions"])


def test_parse_llm_input_output_rejects_unrelated_result():
    raw_prompt = "数控机床安全操作的基本要求是什么？"
    llm_output = """
    {
      "task": "解析机器学习模型过拟合与欠拟合的表现、成因及应对策略",
      "rag_questions": [
        "机器学习中过拟合和欠拟合的定义及典型表现是什么？",
        "导致模型过拟合和欠拟合的常见原因有哪些？"
      ]
    }
    """

    parsed = parse_llm_input_output(llm_output, raw_prompt)

    assert "数控机床安全操作" in parsed["task"]
    assert all("机器学习" not in question for question in parsed["rag_questions"])
    assert all("过拟合" not in question for question in parsed["rag_questions"])
