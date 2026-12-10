"""법령 도구: 국가법령정보센터 법령 MCP 서버의 도구를 골라서 에이전트에 붙인다.

MCP 서버가 주는 24개 도구 중 의료기기 규제 질문에 필요한 것만 선별해
LLM의 도구 선택 혼란을 줄인다. 법령은 저장하지 않고 질문할 때마다 실시간으로 조회한다.
"""
import copy
import json

from langchain_core.tools import StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

import config

# 에이전트에 연결할 MCP 도구 (PLAN.md 에이전트 도구 표)
SELECTED_LAW_TOOLS = [
    "search_law_name",         # 법령명 검색 (필수)
    "search_law_text",         # 본문 키워드로 법령 검색 (필수)
    "get_article",             # 조문 전문 조회 (필수)
    "search_articles_in_law",  # 조문 번호를 모를 때 법령 안에서 키워드 검색 (get_article 보조)
    "compare_law_versions",    # 개정 전후 비교 (권장, F9)
    "get_upcoming_changes",    # 시행 예정 개정 (권장)
]


def _to_text(result):
    """MCP 결과(content block 리스트)를 문자열 하나로 합치고 너무 길면 자른다."""
    if isinstance(result, list):
        parts = [b.get("text", "") if isinstance(b, dict) else str(b) for b in result]
        text = "\n".join(parts)
    else:
        text = str(result)
    if len(text) > config.TOOL_OUTPUT_MAX_CHARS:
        text = text[: config.TOOL_OUTPUT_MAX_CHARS] + "\n...(이하 생략: 결과가 길어 잘림)"
    return text


def _filter_by_ministry(text, ministry):
    """search_law_name 결과(JSON)에서 소관부처에 ministry가 들어간 법령만 남긴다 (F4 부처별 필터)."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return text
    rows = data.get("결과", [])
    kept = [r for r in rows if ministry in r.get("소관부처", "")]
    data["결과"] = kept
    data["부처필터"] = f"{ministry} ({len(kept)}/{len(rows)}건)"
    return json.dumps(data, ensure_ascii=False, indent=2)


def _wrap(mcp_tool):
    """MCP 도구를 감싸서 결과를 문자열로 바꾼다. search_law_name에는 부처 필터 인자를 추가한다."""
    schema = copy.deepcopy(mcp_tool.args_schema)
    add_ministry = mcp_tool.name == "search_law_name"
    if add_ministry:
        schema["properties"]["ministry"] = {
            "type": "string",
            "description": "소관부처 필터 (선택). 예: 식품의약품안전처. 비우면 전체 부처",
        }

    async def _run(**kwargs):
        ministry = kwargs.pop("ministry", None) if add_ministry else None
        try:
            result = await mcp_tool.ainvoke(kwargs)
        except Exception as e:  # 네트워크 오류도 LLM이 읽고 판단하도록 문자열로 돌려준다
            return f"법령 MCP 호출 실패: {e}"
        text = _to_text(result)
        return _filter_by_ministry(text, ministry) if ministry else text

    return StructuredTool.from_function(
        coroutine=_run,
        name=mcp_tool.name,
        description=mcp_tool.description,
        args_schema=schema,
    )


async def get_law_tools():
    """법령 MCP에 접속해 선별한 도구만 LangChain 도구로 돌려준다."""
    client = MultiServerMCPClient(
        {"law": {"url": config.LAW_MCP_URL, "transport": "streamable_http"}}
    )
    all_tools = await client.get_tools()
    selected = [t for t in all_tools if t.name in SELECTED_LAW_TOOLS]
    missing = set(SELECTED_LAW_TOOLS) - {t.name for t in selected}
    if missing:
        print(f"[경고] 법령 MCP에 없는 도구: {missing}")
    return [_wrap(t) for t in selected]
