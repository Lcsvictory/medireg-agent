"""data/raw/의 PDF를 청크로 나누고 Gemini 임베딩으로 FAISS 인덱스를 만든다.

청크: 약 1,000자, 150자 겹침. 메타데이터(문서명, 등록번호, 페이지, 원본 URL)는 출처 표시(F6)에 쓴다.

실행: python ingest/build_index.py            # 색인 생성
      python ingest/build_index.py --dry-run  # 임베딩 없이 청크 수만 확인
      python ingest/build_index.py --resume   # 일일 한도 등으로 끊겼을 때 이어서 색인
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

BATCH_SIZE = 50          # 한 번에 임베딩할 청크 수
BATCH_DELAY = 2.0        # 무료 등급 분당 요청 제한 대비 대기(초)
MIN_PAGE_CHARS = 50      # 표지·빈 페이지 제외


def clean_text(text):
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_documents():
    """manifest.json 순서대로 PDF를 페이지 단위 Document로 읽는다."""
    manifest = json.loads(config.MANIFEST_PATH.read_text())
    docs = []
    for item in manifest:
        path = config.RAW_DIR / item["file"]
        if not path.exists():
            continue
        try:
            reader = PdfReader(str(path))
        except Exception as e:
            print(f"  읽기 실패: {item['title']} ({e})")
            continue
        pages = 0
        for page_no, page in enumerate(reader.pages, start=1):
            text = clean_text(page.extract_text() or "")
            if len(text) < MIN_PAGE_CHARS:
                continue
            docs.append(Document(
                page_content=text,
                metadata={
                    "title": item["title"],
                    "reg_no": item.get("reg_no", ""),
                    "page": page_no,
                    "source_url": item["source_url"],
                    "file": item["file"],
                },
            ))
            pages += 1
        print(f"  {item['title']}: {pages}페이지")
    return docs


def embed_with_retry(vectorstore, batch, embeddings):
    """429 등 일시 오류가 나면 점점 길게 기다렸다가 다시 시도한다."""
    for attempt in range(6):
        try:
            if vectorstore is None:
                return FAISS.from_documents(batch, embeddings)
            vectorstore.add_documents(batch)
            return vectorstore
        except Exception as e:
            wait = 2 ** attempt * 5
            print(f"    임베딩 오류, {wait}초 후 재시도: {str(e)[:120]}")
            time.sleep(wait)
    raise RuntimeError("임베딩 재시도 횟수 초과")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="임베딩 없이 청크 통계만 출력")
    parser.add_argument("--resume", action="store_true", help="저장된 인덱스에 이어서 색인")
    args = parser.parse_args()

    if not config.MANIFEST_PATH.exists():
        print("data/raw/manifest.json이 없습니다. ingest/crawl_mfds.py를 먼저 실행하세요.")
        return

    print("[1] PDF 읽기")
    docs = load_documents()

    print("[2] 청크 분할")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    print(f"    페이지 {len(docs)}개 → 청크 {len(chunks)}개")

    if args.dry_run:
        print("    예시 청크:\n", chunks[0].metadata, chunks[0].page_content[:300] if chunks else "")
        return
    if not config.GEMINI_API_KEY:
        print("GEMINI_API_KEY가 없습니다. .env에 넣고 다시 실행하세요.")
        return

    print(f"[3] 임베딩 ({config.EMBEDDING_MODEL}) → FAISS")
    embeddings = config.get_embeddings()
    vectorstore, done = None, 0
    if args.resume and (config.FAISS_DIR / "index.faiss").exists():
        vectorstore = FAISS.load_local(
            str(config.FAISS_DIR), embeddings, allow_dangerous_deserialization=True
        )
        done = vectorstore.index.ntotal  # 청크 순서가 같으므로 저장된 개수만큼 건너뜀
        print(f"    이어서 색인: {done}개 완료된 상태")

    config.FAISS_DIR.mkdir(parents=True, exist_ok=True)
    for start in range(done, len(chunks), BATCH_SIZE):
        batch = chunks[start : start + BATCH_SIZE]
        vectorstore = embed_with_retry(vectorstore, batch, embeddings)
        vectorstore.save_local(str(config.FAISS_DIR))  # 배치마다 저장 → 끊겨도 --resume 가능
        print(f"    {min(start + BATCH_SIZE, len(chunks))}/{len(chunks)}")
        time.sleep(BATCH_DELAY)

    print(f"완료: {config.FAISS_DIR} 저장 (벡터 {vectorstore.index.ntotal}개)")


if __name__ == "__main__":
    main()
