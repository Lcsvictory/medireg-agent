"""LangChain 에이전트 조립.

도구 4종(가이드라인 RAG, 법령 MCP, 조문 조회, 허가 제품 API)을 LLM에 붙이고,
어떤 도구를 몇 번 쓸지는 LLM이 정한다 (create_agent = ReAct 패턴, LangGraph 런타임).
대화 맥락은 SQLite(storage.py)에 저장한 이전 질문·답변으로 매번 다시 만든다 (F7).
오래된 대화는 HISTORY_MAX_CHARS를 넘으면 앞에서부터 잘라낸다.
"""
import asyncio
import json
import re
from datetime import date

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ModelRetryMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import config
import storage
from tools.device import search_device_approval
from tools.guidelines import search_guidelines
from tools.law import get_law_tools
from tools.uploads import search_uploaded_documents

SYSTEM_PROMPT = f"""너는 'MediReg Agent'다. 한국 의료기기 규제(식약처 인허가)를 공부하는 학생의 질문에
근거 조항과 출처를 붙여 답하는 AI 에이전트다. 오늘 날짜는 {date.today():%Y-%m-%d}이다.

## 도구 사용 원칙
- 법령·조문 내용은 반드시 법령 도구(search_law_name → get_article 등)로 받은 본문만 인용한다. 기억으로 조문을 쓰지 않는다.
  의료기기 관련 법령을 찾을 때는 search_law_name에 ministry="식품의약품안전처"를 넣어 부처별로 거른다.
  조문 번호를 모르면 search_articles_in_law로 해당 법령 안에서 키워드로 찾는다.
- 허가·심사 실무 기준, 기술문서 작성법, 시험 항목은 search_guidelines(식약처 가이드라인)로 찾는다.
- 제품의 등급이나 유사 허가 제품은 search_device_approval로 실제 허가 데이터를 확인한다.
- 질문 하나에 여러 도구가 필요하면 연속해서 호출한다. 예: "저주파 자극기는 몇 등급이고 어떤 법을 봐야 해?"
  → search_device_approval(유사 제품 등급) → 의료기기법·시행규칙 조문 조회 → search_guidelines(관련 가이드라인) → 종합 답변.
- 사용자가 파일을 첨부했으면(메시지에 [첨부 파일] 표시) search_uploaded_documents로 그 내용을 찾는다.
  첨부가 개정안이면 해당 조문의 현행 본문을 get_article로 받아 무엇이 달라지는지 비교한다.
  첨부 내용을 인용할 때는 (첨부: 파일명 p.N) 형식으로 출처를 붙인다.
- 개정 전후 비교는 compare_law_versions, 시행 예정 개정은 get_upcoming_changes를 쓴다.
- 사용자가 제품 설명을 주고 등급이나 필요 서류를 물으면, 위 도구로 근거를 모은 뒤
  "예상 등급"과 "필요 서류 체크리스트(- [ ] 항목)"를 만들어 준다.

## 답변 규칙
- 한국어로, 핵심 결론을 먼저 쓰고 근거를 뒤에 쓴다.
- 모든 주장 뒤에 출처를 붙인다. 형식: (의료기기법 제3조), (가이드라인명 p.12), (식약처 품목허가 데이터)
- 답변 마지막에 '## 출처' 목록을 둔다.
- 도구에서 근거를 찾지 못한 내용은 추측하지 말고 "찾지 못함"이라고 쓴다.
- 이전 대화에서 이미 조회한 내용은 다시 조회하지 않고 활용한다.
"""


async def build_agent():
    """도구를 모아 에이전트를 만든다. 법령 MCP 도구는 서버에서 불러오므로 async."""
    law_tools = await get_law_tools()
    tools = [search_guidelines, search_device_approval, search_uploaded_documents, *law_tools]
    return create_agent(
        model=config.get_llm(),
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            # Gemini 무료 등급 429 대비: 실패하면 5초부터 늘려가며 재시도
            ModelRetryMiddleware(max_retries=3, initial_delay=5.0, max_delay=40.0),
            ModelCallLimitMiddleware(run_limit=config.MAX_MODEL_CALLS_PER_TURN, exit_behavior="end"),
        ],
    )


# ── 실행 결과 정리 (F6 출처, F8 도구 사용 과정) ──────────────────────

def _extract_sources(tool_name, output):
    """도구 결과 문자열에서 화면에 보여줄 출처를 뽑는다."""
    sources = []
    if tool_name == "search_guidelines":
        for m in re.finditer(r"\[출처\] (.+?) p\.(\S+) \| (\S*)", output):
            sources.append({"type": "가이드라인", "label": f"{m.group(1)} p.{m.group(2)}", "url": m.group(3)})
    elif tool_name == "get_article":
        try:
            data = json.loads(output)
            label = f"{data.get('법령명', '')} {data.get('조문', '')}({data.get('제목', '')})"
            sources.append({"type": "법령", "label": label, "url": data.get("출처", "")})
        except (json.JSONDecodeError, AttributeError):
            pass
    elif tool_name == "search_uploaded_documents":
        for m in re.finditer(r"\[첨부\] (.+)", output):
            sources.append({"type": "첨부 파일", "label": m.group(1), "url": ""})
    elif tool_name == "search_device_approval" and output.startswith("출처:"):
        sources.append({
            "type": "허가 데이터",
            "label": output.splitlines()[0].removeprefix("출처: "),
            "url": "https://www.data.go.kr/data/15057456/openapi.do",
        })
    return sources


def summarize_turn(messages):
    """이번 질문 이후 생긴 메시지에서 최종 답변, 도구 호출 순서, 출처를 정리한다."""
    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    new_messages = messages[last_human + 1 :]

    steps, sources = [], []
    calls = {}
    for msg in new_messages:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                calls[call["id"]] = call
        elif isinstance(msg, ToolMessage):
            call = calls.get(msg.tool_call_id, {})
            output = msg.text if hasattr(msg, "text") else str(msg.content)
            steps.append({"tool": msg.name, "args": call.get("args", {}), "output": output})
            sources.extend(_extract_sources(msg.name, output))

    answer = ""
    for msg in reversed(new_messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls and msg.text:
            answer = msg.text
            break
    if not answer:
        answer = "답변을 만들지 못했습니다. (도구 호출 한도 초과 또는 모델 오류) 질문을 더 구체적으로 해 주세요."

    unique = {(s["label"], s["url"]): s for s in sources}  # 중복 출처 제거
    return {"answer": answer, "steps": steps, "sources": list(unique.values())}


def with_attachment_note(question, attachments):
    """LLM에 보내는 질문 끝에 첨부 파일 목록을 붙인다 (화면에는 원래 질문만 보인다)."""
    if not attachments:
        return question
    names = ", ".join(attachments)
    return f"{question}\n\n[첨부 파일: {names}] (내용은 search_uploaded_documents로 확인)"


def build_history(conv_id):
    """저장된 이전 질문·답변을 메시지로 바꾼다. 글자 수 예산을 넘으면 오래된 턴부터 버린다."""
    history, used = [], 0
    rows = storage.list_messages(conv_id)
    for row in reversed(rows):
        if row["role"] == "user":
            text = with_attachment_note(row["content"], row["attachments"])
            msg = HumanMessage(text)
        else:
            text = row["content"]
            msg = AIMessage(text)
        if used + len(text) > config.HISTORY_MAX_CHARS:
            break
        history.append(msg)
        used += len(text)
    history.reverse()
    while history and not isinstance(history[0], HumanMessage):  # 답변만 남은 앞부분 제거
        history.pop(0)
    return history


async def ask(agent, question, conv_id, attachments=()):
    """conv_id 대화의 이전 맥락 + 새 질문으로 에이전트를 실행한다. (저장은 호출한 쪽에서 한다)"""
    messages = build_history(conv_id) + [HumanMessage(with_attachment_note(question, attachments))]
    result = await agent.ainvoke(
        {"messages": messages},
        config={"configurable": {"thread_id": conv_id}},  # search_uploaded_documents가 대화를 구분하는 데 쓴다
    )
    return summarize_turn(result["messages"])


if __name__ == "__main__":
    # 터미널에서 바로 시험: python agent.py "질문"
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "저주파 자극기를 만들려면 몇 등급이고 어떤 법을 봐야 해?"

    async def _main():
        agent = await build_agent()
        user_id = storage.authenticate("cli", "cli") or storage.create_user("cli", "cli")
        conv_id = storage.create_conversation(user_id, question)
        turn = await ask(agent, question, conv_id)
        for i, step in enumerate(turn["steps"], 1):
            print(f"[{i}] {step['tool']}({step['args']})")
        print("\n" + turn["answer"])

    asyncio.run(_main())
