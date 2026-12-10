"""Gemini 연결 테스트: LLM 응답, 도구 호출, 임베딩을 차례로 확인한다.

실행: python scripts/test_gemini.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.tools import tool

import config


@tool
def get_device_class(product: str) -> str:
    """의료기기 품목명을 받아 등급을 알려준다 (테스트용 가짜 도구)."""
    return f"{product}: 2등급 (테스트 값)"


def main():
    if config.LLM_PROVIDER == "gemini" and not config.GEMINI_API_KEY:
        print("GEMINI_API_KEY가 없습니다. .env에 넣고 다시 실행하세요.")
        return

    llm = config.get_llm()
    print(f"[1] LLM 응답 테스트 ({config.LLM_PROVIDER})")
    answer = llm.invoke("의료기기법의 목적을 한 문장으로 말해줘.")
    print("   ", answer.text)

    print("[2] 도구 호출 테스트")
    msg = llm.bind_tools([get_device_class]).invoke("저주파자극기는 몇 등급이야? 도구를 써서 확인해.")
    print("    tool_calls:", msg.tool_calls)

    print(f"[3] 임베딩 테스트 ({config.EMBEDDING_MODEL})")
    vector = config.get_embeddings().embed_query("의료기기 등급 분류")
    print(f"    차원 수: {len(vector)}")
    print("모든 테스트 통과")


if __name__ == "__main__":
    main()
