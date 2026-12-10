"""MediReg Agent 설정.

모델명, 경로, API 키를 이 파일 한 곳에서 관리한다.
키는 로컬에서는 .env, Streamlit Cloud에서는 secrets에서만 읽는다 (코드에 직접 쓰지 않음).
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_secret(name, default=""):
    """환경변수(.env) → Streamlit secrets 순서로 값을 찾는다."""
    value = os.getenv(name)
    if value:
        return value
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


# ── LLM 설정 (모델 교체는 여기서 한 줄만 바꾸면 된다) ─────────────────
LLM_PROVIDER = _get_secret("LLM_PROVIDER", "gemini")      # "gemini" 또는 "openai"
GEMINI_MODEL = _get_secret("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_THINKING_LEVEL = "medium"
OPENAI_MODEL = _get_secret("OPENAI_MODEL", "gpt-5.4-mini")  # 예비 모델

# 임베딩 모델 ID (미정 사항: AI Studio 콘솔에서 확인 후 .env의 EMBEDDING_MODEL로 덮어쓸 것)
EMBEDDING_MODEL = _get_secret("EMBEDDING_MODEL", "models/gemini-embedding-001")

# ── API 키 ─────────────────────────────────────────────────────────
GEMINI_API_KEY = _get_secret("GEMINI_API_KEY")
OPENAI_API_KEY = _get_secret("OPENAI_API_KEY")
DATA_GO_KR_SERVICE_KEY = _get_secret("DATA_GO_KR_SERVICE_KEY")  # 공공데이터포털 서비스키 (Decoding 키)
# 대화 기록 DB. 비우면 로컬 SQLite(data/app.db). 배포판은 Supabase PostgreSQL (Session pooler 주소):
# postgresql://postgres.<프로젝트ID>:<DB비밀번호>@aws-0-<리전>.pooler.supabase.com:5432/postgres
DATABASE_URL = _get_secret("DATABASE_URL")

# ── 외부 서비스 주소 ─────────────────────────────────────────────────
LAW_MCP_URL = "https://www.law.go.kr/lawmcp"
DEVICE_API_URL = (
    "https://apis.data.go.kr/1471000/MdlpPrdlstPrmisnInfoService06/getMdlpPrdlstPrmisnList05"
)
MFDS_BOARD_URL = "https://www.mfds.go.kr/brd/m_1060"   # 법령/자료 → 민원인안내서
MFDS_DEVICE_CATEGORY = "C1004"                          # 분야: 의료기기

# ── 경로 ───────────────────────────────────────────────────────────
RAW_DIR = BASE_DIR / "data" / "raw"
MANIFEST_PATH = RAW_DIR / "manifest.json"
FAISS_DIR = BASE_DIR / "data" / "faiss_index"

# ── RAG 파라미터 ────────────────────────────────────────────────────
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
RETRIEVER_K = 4

# ── 에이전트 안정성 ──────────────────────────────────────────────────
LLM_MAX_RETRIES = 6          # 429(분당 요청 제한) 대비 재시도 횟수
MAX_MODEL_CALLS_PER_TURN = 12  # 도구 호출 무한 반복 방지
TOOL_OUTPUT_MAX_CHARS = 6000   # 도구 결과가 너무 길면 잘라서 토큰 절약
HISTORY_MAX_CHARS = 30000      # 이전 대화를 LLM에 넘기는 최대 글자 수 (한국어 기준 약 2만 토큰). 넘으면 오래된 턴부터 버림


def get_llm():
    """설정에 맞는 채팅 모델을 만든다."""
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=OPENAI_MODEL, api_key=OPENAI_API_KEY, max_retries=LLM_MAX_RETRIES)

    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        thinking_config={"thinking_level": GEMINI_THINKING_LEVEL},
        max_retries=LLM_MAX_RETRIES,
    )


def get_embeddings():
    """가이드라인 색인과 검색에 쓰는 임베딩 모델."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL, google_api_key=GEMINI_API_KEY)
