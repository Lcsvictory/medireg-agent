"""MediReg Agent Streamlit 채팅 화면.

실행: streamlit run app.py
"""
import asyncio
import json
import re

import streamlit as st

import config
import storage
from agent import ask, build_agent
from tools.uploads import SUPPORTED_TYPES, ExtractError, extract

st.set_page_config(page_title="MediReg Agent", page_icon="⚕️", layout="centered")

EXAMPLES = [
    "저주파 자극기를 만들려면 몇 등급이고 어떤 법을 봐야 해?",
    "의료기기 등급은 어떤 기준으로 나뉘어? 근거 조문도 알려줘.",
    "의료기기법 시행규칙에 시행 예정인 개정이 있어?",
    "AI 기반 영상 진단 소프트웨어를 허가받으려면 어떤 서류가 필요해?",
]
MAX_UPLOAD_MB = 20


@st.cache_resource(show_spinner="에이전트 준비 중 (법령 MCP 연결)…")
def get_agent():
    return asyncio.run(build_agent())


def plain(text):
    """사용자가 쓴 글을 마크다운으로 해석하지 않고 입력한 그대로 보여준다.
    (예: '1~2등급'의 ~가 취소선으로, '1.'이 목록으로 바뀌는 것을 막음)"""
    text = re.sub(r"([\\`*_{}\[\]()#+\-.!~|<>])", r"\\\1", text)
    return text.replace("\n", "  \n")


def render_message(msg):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(plain(msg["content"]))
            for name in msg.get("attachments", []):
                st.caption(f"📎 {name}")
            return
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 출처 {len(msg['sources'])}건"):
                for s in msg["sources"]:
                    link = f"[{s['label']}]({s['url']})" if s["url"] else s["label"]
                    st.markdown(f"- **{s['type']}** · {link}")
        if msg.get("steps"):
            with st.expander(f"🛠️ 도구 사용 과정 {len(msg['steps'])}단계"):
                st.caption("검색어(괄호 안 인자)는 LLM이 도구에 맞게 만든 것이며, 사용자 질문은 그대로 전달됩니다.")
                for i, step in enumerate(msg["steps"], 1):
                    args = json.dumps(step["args"], ensure_ascii=False)
                    st.markdown(f"**{i}. `{step['tool']}`** `{args}`")
                    st.code(step["output"][:1500] + ("…" if len(step["output"]) > 1500 else ""), language=None)


def save_uploads(conv_id, files):
    """첨부 파일에서 텍스트를 뽑아 저장한다. 성공한 파일명 목록과 실패 사유를 돌려준다."""
    saved, errors = [], []
    for f in files:
        if f.size > MAX_UPLOAD_MB * 1024 * 1024:
            errors.append(f"{f.name}: {MAX_UPLOAD_MB}MB를 넘습니다.")
            continue
        try:
            pages = extract(f.name, f.getvalue())
        except ExtractError as e:
            errors.append(f"{f.name}: {e}")
            continue
        storage.add_upload(conv_id, f.name, pages)
        saved.append(f.name)
    return saved, errors


def login_page():
    """아이디·비밀번호 로그인과 회원가입. 로그인하면 session_state에 user_id를 넣는다."""
    st.title("⚕️ MediReg Agent")
    st.caption("의료기기 규제 문서 AI 에이전트 · 대화 기록은 계정별로 따로 저장됩니다.")
    tab_login, tab_signup = st.tabs(["로그인", "회원가입"])
    with tab_login, st.form("login"):
        username = st.text_input("아이디")
        password = st.text_input("비밀번호", type="password")
        if st.form_submit_button("로그인", use_container_width=True):
            user_id = storage.authenticate(username.strip(), password)
            if user_id:
                st.session_state.user = {"id": user_id, "name": username.strip()}
                st.rerun()
            st.error("아이디 또는 비밀번호가 맞지 않습니다.")
    with tab_signup, st.form("signup"):
        username = st.text_input("아이디 (영문·숫자 4~20자)")
        password = st.text_input("비밀번호 (6자 이상)", type="password")
        password2 = st.text_input("비밀번호 확인", type="password")
        if st.form_submit_button("가입하기", use_container_width=True):
            username = username.strip()
            if not re.fullmatch(r"[A-Za-z0-9_]{4,20}", username):
                st.error("아이디는 영문·숫자·밑줄 4~20자로 만들어 주세요.")
            elif len(password) < 6:
                st.error("비밀번호는 6자 이상이어야 합니다.")
            elif password != password2:
                st.error("비밀번호 확인이 일치하지 않습니다.")
            elif storage.create_user(username, password) is None:
                st.error("이미 있는 아이디입니다.")
            else:
                st.success("가입했습니다. 로그인 탭에서 로그인하세요.")


if "user" not in st.session_state:
    try:
        login_page()
    except Exception as e:
        st.error(f"대화 기록 DB에 연결하지 못했습니다: {e}")
    st.stop()

user = st.session_state.user

# ── 사이드바: 대화 목록 ─────────────────────────────────────────────
if "conv_id" not in st.session_state:
    st.session_state.conv_id = None  # None = 아직 저장되지 않은 새 대화

with st.sidebar:
    st.header("⚕️ MediReg Agent")
    col_user, col_out = st.columns([3, 2])
    col_user.markdown(f"👤 **{user['name']}**")
    if col_out.button("로그아웃", use_container_width=True):
        st.session_state.clear()
        st.rerun()
    if st.button("➕ 새 대화", use_container_width=True):
        st.session_state.conv_id = None
        st.rerun()

    st.subheader("대화 기록")
    conversations = storage.list_conversations(user["id"])
    if not conversations:
        st.caption("아직 대화가 없습니다.")
    for conv in conversations:
        selected = conv["id"] == st.session_state.conv_id
        col_title, col_del = st.columns([5, 1])
        if col_title.button(
            conv["title"], key=f"open_{conv['id']}", use_container_width=True,
            type="primary" if selected else "secondary", help=f"{conv['updated_at']:%Y-%m-%d %H:%M}",
        ):
            st.session_state.conv_id = conv["id"]
            st.rerun()
        if col_del.button("🗑", key=f"del_{conv['id']}", help="이 대화 삭제"):
            storage.delete_conversation(user["id"], conv["id"])
            if selected:
                st.session_state.conv_id = None
            st.rerun()

    st.divider()
    model = config.GEMINI_MODEL if config.LLM_PROVIDER == "gemini" else config.OPENAI_MODEL
    st.caption(f"LLM: `{model}` · 가이드라인 FAISS · 법령 MCP · 공공데이터포털")

# ── 본문 ──────────────────────────────────────────────────────────
conv_id = st.session_state.conv_id
if conv_id and not storage.owns_conversation(user["id"], conv_id):  # 다른 사용자의 대화는 열지 않는다
    conv_id = st.session_state.conv_id = None
history = storage.list_messages(conv_id) if conv_id else []

if not history:
    st.title("⚕️ MediReg Agent")
    st.caption("의료기기 규제 질문에 근거 조항과 출처를 붙여 답합니다. PDF를 첨부해 물어볼 수도 있습니다.")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if cols[i % 2].button(example, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending = example

missing = []
if config.LLM_PROVIDER == "gemini" and not config.GEMINI_API_KEY:
    missing.append("GEMINI_API_KEY")
if not config.DATA_GO_KR_SERVICE_KEY:
    missing.append("DATA_GO_KR_SERVICE_KEY (허가 제품 조회만 비활성)")
if missing:
    st.warning("설정되지 않은 키: " + ", ".join(missing))

for msg in history:
    render_message(msg)

submitted = st.chat_input(
    "의료기기 규제에 대해 질문하세요 (PDF 첨부 가능)",
    accept_file="multiple",
    file_type=SUPPORTED_TYPES,
    max_upload_size=MAX_UPLOAD_MB,
)
question, files = "", []
if submitted:
    question, files = (submitted.text or "").strip(), list(submitted.files)
elif "pending" in st.session_state:
    question = st.session_state.pop("pending")

if files and not question:
    question = "첨부한 파일의 핵심 내용을 요약하고, 관련된 현행 법령·가이드라인을 알려줘."

if question:
    if conv_id is None:
        conv_id = storage.create_conversation(user["id"], question)
        st.session_state.conv_id = conv_id

    attachments, upload_errors = save_uploads(conv_id, files)
    user_msg = {"role": "user", "content": question, "attachments": attachments}
    render_message(user_msg)
    for err in upload_errors:
        st.error(err)

    with st.chat_message("assistant"):
        with st.spinner("법령·가이드라인·허가 데이터를 찾는 중…"):
            try:
                turn = asyncio.run(ask(get_agent(), question, conv_id, attachments))
            except Exception as e:
                turn = {"answer": f"오류가 발생했습니다: {e}\n\n잠시 후 다시 시도해 주세요.", "steps": [], "sources": []}

    # 질문은 사용자가 입력한 원문 그대로 저장한다
    storage.add_message(conv_id, "user", question, attachments=attachments)
    storage.add_message(conv_id, "assistant", turn["answer"], steps=turn["steps"], sources=turn["sources"])
    st.rerun()

st.divider()
st.caption("⚠️ 이 답변은 학습용 참고 자료이며 법적 효력이 없습니다. 실제 인허가는 식약처 공식 자료와 전문가 확인을 거치세요.")
