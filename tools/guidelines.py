"""가이드라인 도구: 미리 만든 FAISS 인덱스에서 식약처 안내서를 의미 기반으로 검색한다 (RAG)."""
from functools import lru_cache

from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool

import config


@lru_cache(maxsize=1)
def load_vectorstore():
    """FAISS 인덱스를 한 번만 읽어서 재사용한다."""
    if not (config.FAISS_DIR / "index.faiss").exists():
        return None
    return FAISS.load_local(
        str(config.FAISS_DIR),
        config.get_embeddings(),
        allow_dangerous_deserialization=True,  # 직접 만든 인덱스만 읽으므로 안전
    )


def format_doc(doc):
    meta = doc.metadata
    return (
        f"[출처] {meta.get('title', '?')} ({meta.get('reg_no', '')}) p.{meta.get('page', '?')} "
        f"| {meta.get('source_url', '')}\n{doc.page_content}"
    )


@tool
def search_guidelines(query: str) -> str:
    """식약처 의료기기 가이드라인·민원인 안내서를 의미 기반으로 검색한다.
    허가·심사 절차, 등급 분류 기준, 기술문서 작성법, 소프트웨어·전기 안전·임상 요건처럼
    법 조문보다 구체적인 실무 기준을 찾을 때 쓴다. 결과에는 문서명과 페이지가 붙는다.
    """
    vectorstore = load_vectorstore()
    if vectorstore is None:
        return "가이드라인 인덱스가 없습니다. ingest/build_index.py를 먼저 실행해야 합니다."
    docs = vectorstore.similarity_search(query, k=config.RETRIEVER_K)
    if not docs:
        return "관련 가이드라인을 찾지 못함."
    return "\n\n---\n\n".join(format_doc(d) for d in docs)
