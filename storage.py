"""대화 기록 저장소.

DATABASE_URL이 있으면 그 DB(배포: 집 미니PC의 PostgreSQL)를, 없으면 로컬 SQLite(data/app.db)를 쓴다.
SQLAlchemy Core로 작성해서 두 DB에서 같은 코드가 돈다.

- users        : 로그인 계정 (비밀번호는 scrypt 해시로만 저장)
- conversations: 사용자별 대화 목록 (사이드바)
- messages     : 화면에 보이는 질문·답변과 그 답변의 출처·도구 사용 과정
- uploads      : 대화에 첨부한 PDF에서 뽑은 텍스트 (페이지 단위)

에이전트에 넘기는 대화 맥락도 messages 표에서 다시 만든다 (agent.build_history).
"""
import hashlib
import hmac
import json
import os
import uuid
from datetime import datetime
from functools import lru_cache

from sqlalchemy import (
    Column, DateTime, ForeignKey, Integer, MetaData, String, Table, Text,
    create_engine, delete, insert, select, update,
)

import config

metadata = MetaData()

users = Table(
    "users", metadata,
    Column("id", String(36), primary_key=True),
    Column("username", String(40), unique=True, nullable=False),
    Column("password_hash", String(200), nullable=False),
    Column("created_at", DateTime, nullable=False),
)
conversations = Table(
    "conversations", metadata,
    Column("id", String(36), primary_key=True),
    Column("user_id", String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("title", String(100), nullable=False),
    Column("created_at", DateTime, nullable=False),
    Column("updated_at", DateTime, nullable=False),
)
messages = Table(
    "messages", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("conv_id", String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("role", String(20), nullable=False),
    Column("content", Text, nullable=False),
    Column("attachments", Text, nullable=False, default="[]"),
    Column("steps", Text, nullable=False, default="[]"),
    Column("sources", Text, nullable=False, default="[]"),
    Column("created_at", DateTime, nullable=False),
)
uploads = Table(
    "uploads", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("conv_id", String(36), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False, index=True),
    Column("file_name", String(255), nullable=False),
    Column("page", Integer, nullable=False),
    Column("text", Text, nullable=False),
)


@lru_cache(maxsize=1)
def get_engine():
    url = config.DATABASE_URL or f"sqlite:///{config.BASE_DIR / 'data' / 'app.db'}"
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    connect_args = {}
    if url.startswith("postgresql"):
        # Supabase 연결 풀러(PgBouncer)는 prepared statement를 지원하지 않는 모드가 있어 끈다
        connect_args["prepare_threshold"] = None
    engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)  # 끊긴 연결은 다시 맺는다
    if engine.dialect.name == "sqlite":
        from sqlalchemy import event

        @event.listens_for(engine, "connect")
        def _fk_on(conn, _):
            conn.execute("PRAGMA foreign_keys = ON")
    metadata.create_all(engine)  # 표가 없으면 만든다
    if engine.dialect.name == "postgresql":
        # Supabase는 public 스키마 표를 데이터 API로 공개한다. RLS를 켜고 정책을 두지 않으면
        # API(anon·authenticated)로는 아무것도 못 읽고, 표 소유자인 이 앱의 접속만 허용된다.
        with engine.begin() as conn:
            for table in metadata.sorted_tables:
                conn.exec_driver_sql(f'ALTER TABLE "{table.name}" ENABLE ROW LEVEL SECURITY')
    return engine


def _now():
    return datetime.now().replace(microsecond=0)


# ── 계정 ───────────────────────────────────────────────────────────

def _hash_password(password, salt=None):
    salt = salt or os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def _check_password(password, stored):
    _, salt_hex, _ = stored.split("$")
    return hmac.compare_digest(_hash_password(password, bytes.fromhex(salt_hex)), stored)


def create_user(username, password):
    """계정을 만들고 user_id를 돌려준다. 이미 있는 아이디면 None."""
    with get_engine().begin() as conn:
        if conn.execute(select(users.c.id).where(users.c.username == username)).first():
            return None
        user_id = str(uuid.uuid4())
        conn.execute(insert(users).values(
            id=user_id, username=username, password_hash=_hash_password(password), created_at=_now()
        ))
    return user_id


def authenticate(username, password):
    """아이디·비밀번호가 맞으면 user_id, 아니면 None."""
    with get_engine().connect() as conn:
        row = conn.execute(select(users).where(users.c.username == username)).mappings().first()
    if row and _check_password(password, row["password_hash"]):
        return row["id"]
    return None


# ── 대화 ───────────────────────────────────────────────────────────

def create_conversation(user_id, title):
    conv_id = str(uuid.uuid4())
    with get_engine().begin() as conn:
        conn.execute(insert(conversations).values(
            id=conv_id, user_id=user_id, title=title[:40], created_at=_now(), updated_at=_now()
        ))
    return conv_id


def list_conversations(user_id):
    query = (select(conversations).where(conversations.c.user_id == user_id)
             .order_by(conversations.c.updated_at.desc()))
    with get_engine().connect() as conn:
        return [dict(r) for r in conn.execute(query).mappings()]


def owns_conversation(user_id, conv_id):
    query = select(conversations.c.id).where(
        conversations.c.id == conv_id, conversations.c.user_id == user_id
    )
    with get_engine().connect() as conn:
        return conn.execute(query).first() is not None


def delete_conversation(user_id, conv_id):
    if not owns_conversation(user_id, conv_id):
        return
    with get_engine().begin() as conn:
        # SQLite·PostgreSQL 모두 확실히 지우도록 자식 표부터 직접 삭제
        conn.execute(delete(messages).where(messages.c.conv_id == conv_id))
        conn.execute(delete(uploads).where(uploads.c.conv_id == conv_id))
        conn.execute(delete(conversations).where(conversations.c.id == conv_id))


def add_message(conv_id, role, content, attachments=(), steps=(), sources=()):
    with get_engine().begin() as conn:
        conn.execute(insert(messages).values(
            conv_id=conv_id, role=role, content=content,
            attachments=json.dumps(list(attachments), ensure_ascii=False),
            steps=json.dumps(list(steps), ensure_ascii=False),
            sources=json.dumps(list(sources), ensure_ascii=False),
            created_at=_now(),
        ))
        conn.execute(update(conversations).where(conversations.c.id == conv_id).values(updated_at=_now()))


def list_messages(conv_id):
    query = select(messages).where(messages.c.conv_id == conv_id).order_by(messages.c.id)
    with get_engine().connect() as conn:
        rows = [dict(r) for r in conn.execute(query).mappings()]
    for m in rows:
        for key in ("attachments", "steps", "sources"):
            m[key] = json.loads(m[key])
    return rows


def add_upload(conv_id, file_name, pages):
    with get_engine().begin() as conn:
        conn.execute(insert(uploads), [
            {"conv_id": conv_id, "file_name": file_name, "page": page, "text": text}
            for page, text in pages
        ])


def list_upload_pages(conv_id):
    query = (select(uploads.c.file_name, uploads.c.page, uploads.c.text)
             .where(uploads.c.conv_id == conv_id).order_by(uploads.c.id))
    with get_engine().connect() as conn:
        return [dict(r) for r in conn.execute(query).mappings()]
