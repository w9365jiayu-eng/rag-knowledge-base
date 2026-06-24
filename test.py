"""
Project 2 RAG 测试脚本

测试内容：
1. 基本问答
2. 追问 / 上下文理解
3. 未知问题
4. 多轮对话稳定性
"""

import uuid

from core.chain import run_rag_with_sources
from core.memory import clear_memory


# =========================
# 测试用例
# =========================

test_cases = [
    {
        "name": "基本问答",
        "questions": [
            "什么是百年未有之大变局？",
            "中国为什么要构建人类命运共同体？"
        ],
        "check": "回答准确且有引用"
    },
    {
        "name": "追问",
        "conversation": [
            "什么是修昔底德陷阱？",
            "中国为什么有信心跨越它？",
            "这里提到的新型大国关系指什么？"
        ],
        "check": "追问能理解上下文"
    },
    {
        "name": "未知问题",
        "questions": [
            "量子纠缠是什么？"
        ],
        "check": "知识库没有资料时，应该提示资料不足，而不是编造"
    },
    {
        "name": "多轮对话",
        "conversation": [
            "什么是百年未有之大变局？",
            "这种变局主要体现在哪些方面？",
            "中国在这种背景下承担了哪些责任？",
            "文中提到的人类命运共同体是什么？",
            "中国如何参与全球治理？",
            "中国为什么提出一带一路倡议？",
            "什么是修昔底德陷阱？",
            "中国为什么希望避免陷入这个陷阱？",
            "马克思主义为什么能够在中国扎根？",
            "请总结前面三个文档的核心观点。"
        ],
        "check": "连续10轮对话不会崩溃，并能保持一定上下文"
    }
]


# =========================
# 工具函数
# =========================

def print_sources(sources):
    """打印来源信息"""

    if not sources:
        print("无来源")
        return

    for i, source in enumerate(sources, 1):
        print(
            f"[{i}] source={source.get('source')}, "
            f"chunk={source.get('chunk')}"
        )


def print_test_result(question, result):
    """统一打印每轮测试结果"""

    print("\n问题：")
    print(question)

    print("\n回答：")
    print(result.get("answer", ""))

    print("\n来源：")
    print_sources(result.get("sources", []))

    print("\n资料是否不足：")
    print(result.get("insufficient"))

    citation = result.get("citation")

    print("\n引用验证：")
    if citation is None:
        print("无引用验证结果")
    else:
        print(citation)

    tool_steps = result.get("tool_steps", [])

    if tool_steps:
        print("\n工具调用：")
        for index, step in enumerate(tool_steps, 1):
            action, observation = step
            print(f"\n工具 {index}: {action.tool}")
            print("输入：", action.tool_input)
            print("返回：", str(observation)[:1000])

    print("-" * 60)


def get_questions_from_test(test):
    """兼容 questions 和 conversation 两种字段"""

    if "questions" in test:
        return test["questions"]

    if "conversation" in test:
        return test["conversation"]

    return []


# =========================
# 主测试逻辑
# =========================

def run_all_tests():
    """运行全部测试"""

    for test in test_cases:

        print("\n" + "=" * 60)
        print(f"测试：{test['name']}")
        print(f"检查：{test['check']}")
        print("=" * 60)

        session_id = "test_" + str(uuid.uuid4())

        questions = get_questions_from_test(test)

        for round_index, question in enumerate(questions, 1):

            print(f"\n第 {round_index} 轮")

            try:
                result = run_rag_with_sources(
                    query=question,
                    session_id=session_id
                )

                print_test_result(question, result)

            except Exception as e:
                print("\n❌ 测试执行出错：")
                print(e)
                print("-" * 60)

        clear_memory(session_id)

    print("\n" + "=" * 60)
    print("全部测试执行完成")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()