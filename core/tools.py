import os
import requests

from pathlib import Path
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from core.config import TOP_K
from core.retriever import build_hybrid_retriever, rerank_documents


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@tool
def calculate_tool(expression: str) -> str:
    """执行简单数学计算，例如加减乘除、括号、小数、幂运算。"""

    try:
        allowed_chars = set("0123456789+-*/(). %")
        
        if not all(ch in allowed_chars for ch in expression):
            return "计算失败：表达式包含不允许的字符。"

        result = eval(expression, {"__builtins__": {}}, {})

        return str(result)

    except Exception as e:
        return f"计算错误: {e}"


@tool
def web_search_tool(query: str) -> str:
    """搜索互联网公开网页，适合查询知识库外部信息或较新的公开信息。"""

    try:
        url = "https://html.duckduckgo.com/html/"

        headers = {
            "User-Agent": "Mozilla/5.0"
        }

        response = requests.post(
            url,
            data={"q": query},
            headers=headers,
            timeout=10
        )

        soup = BeautifulSoup(response.text, "html.parser")

        results = []

        search_results = soup.find_all("div", class_="result")

        for item in search_results[:5]:
            title_tag = item.find("a", class_="result__a")
            snippet_tag = item.find("a", class_="result__snippet")

            if not title_tag:
                continue

            title = title_tag.get_text(strip=True)
            href = title_tag.get("href", "")
            snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""

            results.append(
                f"标题: {title}\n摘要: {snippet}\n链接: {href}"
            )

        if not results:
            return f"没有搜索到和 '{query}' 相关的结果。"

        return "\n\n".join(results)

    except requests.exceptions.Timeout:
        return "网页搜索超时。"

    except Exception as e:
        return f"网页搜索失败: {e}"


@tool
def read_project_file_tool(file_path: str) -> str:
    """读取当前项目目录内的代码或文本文件，不允许读取.env等敏感文件。"""

    try:
        target_path = (PROJECT_ROOT / file_path).resolve()

        # 防止路径逃逸
        if not str(target_path).startswith(str(PROJECT_ROOT)):
            return "拒绝访问：只能读取当前项目目录内的文件。"

        forbidden_names = {
            ".env",
            "id_rsa",
            "id_rsa.pub"
        }

        if target_path.name in forbidden_names:
            return "拒绝访问：不允许读取敏感文件。"

        allowed_suffix = {
            ".py",
            ".txt",
            ".md",
            ".json",
            ".yaml",
            ".yml"
        }

        if target_path.suffix not in allowed_suffix:
            return f"拒绝访问：不支持读取 {target_path.suffix} 文件。"

        if not target_path.exists():
            return f"文件不存在: {file_path}"

        if not target_path.is_file():
            return f"不是文件: {file_path}"

        with open(target_path, "r", encoding="utf-8") as f:
            content = f.read(5000)

        return content

    except Exception as e:
        return f"读取文件失败: {e}"


tools = [
    calculate_tool,
    web_search_tool,
    read_project_file_tool
]