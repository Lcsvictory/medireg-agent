"""사용자가 첨부한 PDF에서 텍스트를 뽑고, 대화별로 검색하는 도구.

- PDF: pypdf로 페이지별 텍스트 추출 (스캔 이미지 PDF는 글자가 없어 추출 불가)

첨부 문서는 임베딩하지 않고 BM25(키워드) 검색으로 찾는다.
'제3조', '별표 1' 같은 조문 번호 검색에 강하고, 임베딩 무료 한도를 쓰지 않으며 바로 검색할 수 있다.
"""
import io
import re
from functools import lru_cache

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

import config
import storage

SUPPORTED_TYPES = ["pdf"]
FULL_TEXT_LIMIT = 12000   # 첨부 전체가 이보다 짧으면 검색 대신 전문을 돌려준다
SEARCH_K = 5


class ExtractError(Exception):
    """사용자에게 그대로 보여줄 추출 실패 사유."""


# ── 텍스트 추출 → [(페이지 번호, 텍스트)] ─────────────────────────────

def extract_pdf(data):
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt("")
        # \x00은 PostgreSQL TEXT에 저장할 수 없어 제거
        pages = [(i, (p.extract_text() or "").replace("\x00", "").strip()) for i, p in enumerate(reader.pages, 1)]
    except Exception as e:
        raise ExtractError(f"PDF를 읽지 못했습니다 ({e})")
    pages = [(n, t) for n, t in pages if t]
    if not pages:
        raise ExtractError("PDF에 글자 정보가 없습니다. 스캔 이미지 PDF는 OCR이 필요해 지원하지 않습니다.")
    return pages


def extract(file_name, data):
    ext = file_name.rsplit(".", 1)[-1].lower()
    if ext == "pdf":
        return extract_pdf(data)
    raise ExtractError(f"지원하지 않는 형식입니다: .{ext} (PDF만 가능)")


# ── 대화별 검색 ────────────────────────────────────────────────────

def _tokenize(text):
    """한국어는 조사가 붙어 띄어쓰기 단위로는 잘 안 맞으므로 단어 + 글자 2-gram을 같이 쓴다."""
    words = re.findall(r"[\w]+", text.lower())
    grams = [w[i : i + 2] for w in words for i in range(len(w) - 1)]
    return words + grams


@lru_cache(maxsize=32)
def _retriever(conv_id, version):
    """version(첨부 개수)이 바뀌면 다시 만든다."""
    rows = storage.list_upload_pages(conv_id)
    docs = [Document(page_content=r["text"], metadata={"file": r["file_name"], "page": r["page"]}) for r in rows]
    splitter = RecursiveCharacterTextSplitter(chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    return BM25Retriever.from_documents(chunks, preprocess_func=_tokenize, k=SEARCH_K), chunks


def _label(meta):
    return f"[첨부] {meta['file']} p.{meta['page']}"


@tool
def search_uploaded_documents(query: str, config: RunnableConfig) -> str:
    """사용자가 이 대화에 첨부한 PDF 파일에서 내용을 찾는다.
    사용자가 '첨부한 파일', '올린 개정안' 등을 언급하거나 첨부 문서 내용을 물을 때 쓴다.
    조문 번호(예: 제3조)나 핵심 단어로 검색한다. 첨부가 짧으면 전문을 돌려준다.
    """
    conv_id = config.get("configurable", {}).get("thread_id")
    rows = storage.list_upload_pages(conv_id) if conv_id else []
    if not rows:
        return "이 대화에 첨부된 파일이 없습니다."

    total = sum(len(r["text"]) for r in rows)
    if total <= FULL_TEXT_LIMIT:
        return "\n\n---\n\n".join(f"{_label(r | {'file': r['file_name']})}\n{r['text']}" for r in rows)

    retriever, _ = _retriever(conv_id, len(rows))
    docs = retriever.invoke(query)
    if not docs:
        return "첨부 파일에서 관련 내용을 찾지 못함."
    return "\n\n---\n\n".join(f"{_label(d.metadata)}\n{d.page_content}" for d in docs)
