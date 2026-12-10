# MediReg Agent 기획서

## 프로젝트 개요

MediReg Agent는 의료기기 규제 질문에 근거 조항과 출처를 붙여 답하는 LangChain 기반 AI 에이전트입니다. 2026학년도 생성형 AI 프로그래밍 최종 과제(분야: 생성형 AI 기반의 챗봇 개발)입니다.

- **정식 명칭**: MediReg Agent: 의료기기 규제 문서 AI 에이전트
- **목적**: 식약처 가이드라인, 법령, 허가 데이터로 흩어진 의료기기 규제 정보를 한 곳에서 근거와 함께 조회합니다.
- **대상 사용자**: 의료기기 인허가를 공부하는 학생 (과제용 데모)
- **기대 효과**: 질문 하나로 관련 법 조문, 가이드라인, 유사 허가 제품을 한꺼번에 확인합니다. 출처를 인용해서 LLM 환각을 줄이고, 법령은 실시간으로 조회해서 최신성을 보장합니다.
- **과제 필수 요건**: LangChain, RAG, LLM을 모두 사용합니다.

## 기술 스택

Python과 LangChain으로 만들고, Gemini API 무료 등급을 LLM과 임베딩에 쓰며, Streamlit Community Cloud에 배포합니다. 모델명과 키는 설정 파일로 분리해서 다른 모델로 한 줄만 바꿔 교체할 수 있게 합니다. Gemini가 속도 제한이나 도구 호출 문제로 불안정하면 OpenAI GPT-5.4 mini로 전환합니다.

| 영역 | 선택 | 선택 이유 |
| --- | --- | --- |
| 언어 | Python 3.11+ | 수업 실습 환경과 동일 |
| 에이전트 프레임워크 | LangChain (tool-calling agent) | 과제 필수 요건, 10주차 Tool 실습과 연결 |
| LLM | gemini-3.8-flash (무료 등급, thinking_level medium), 예비: GPT-5.4 mini | 비용 0원, 한국어·도구 호출 지원, 분당 요청 제한은 재시도 로직으로 대응 |
| 임베딩 | Gemini 임베딩 모델 (무료 등급) | 한국어 무난, 키 하나로 LLM과 통합 |
| 벡터DB | FAISS (로컬 파일) | 서버 불필요, 인덱스를 리포에 포함해 배포 |
| 문서 파싱 | pypdf (PDF), HWP는 변환 가능한 것만 | 안내서 대부분이 PDF |
| 크롤링 | requests + BeautifulSoup | 식약처 게시판 첨부파일 수집 |
| 법령 조회 | 국가법령정보센터 법령 MCP 서버 (인증 불필요) + langchain-mcp-adapters | 최신 법령·조문 실시간 조회, 소관부처 필터 |
| 허가 데이터 | 공공데이터포털 식약처 의료기기 품목허가 API | 실제 허가 제품의 품목·등급·업체 조회 |
| UI | Streamlit (채팅 화면 + 출처 표시) | 확정 |
| 배포 | Streamlit Community Cloud, 키는 secrets | 교수님 PC 사양과 무관하게 링크로 실행 |
| 버전 관리 | GitHub | 배포 연동, 보고서 Source Code 첨부 |

### Gemini 호출 참고 (google-genai SDK)

연결 테스트와 모델 확인용 기준 코드입니다. 에이전트 본체는 과제 요건에 맞게 LangChain(`langchain-google-genai`의 `ChatGoogleGenerativeAI`, model=`gemini-3.8-flash`)으로 감쌉니다.

```python
import os
from google import genai

client = genai.Client(
    api_key=os.environ.get("GEMINI_API_KEY"),
)

tools = [
    {
        'type': 'google_search',
    },
]

generation_config = {
    'max_output_tokens': 65536,
    'thinking_level': 'medium',
}

interaction = client.interactions.create(
    model='models/gemini-3.8-flash',
    input="""INSERT_INPUT_HERE""",
    tools=tools,
    generation_config=generation_config,
)

print(interaction.steps[-1])
```

## 시스템 구조

```
사용자 · Streamlit 채팅 화면
        │  질문 / 출처 붙은 답변
        ▼
LangChain 에이전트  (LLM: gemini-3.8-flash · 도구 선택 · 대화 메모리)
        │
  ┌─────┼──────────────────┬──────────────────┬───────────────────────┐
  ▼     ▼                  ▼                  ▼                       
가이드라인 검색        법령 검색            조문 조회             허가 제품 조회
search_guidelines   search_law_name     get_article        search_device_approval
  │                     └────────┬─────────┘                       │
  ▼                              ▼                                  ▼
FAISS 벡터DB          국가법령정보센터 법령 MCP            공공데이터포털 API
(식약처 가이드라인 PDF)  (인증 불필요 · 조문 조회, 개정 비교)    (식약처 의료기기 품목허가)
  ▲
사전 구축: 크롤링 → 청크 → 임베딩
```

가이드라인은 미리 구축한 FAISS에서 찾고, 법령과 허가 제품은 질문할 때마다 API로 조회합니다. 어떤 도구를 몇 번 쓸지는 에이전트의 LLM이 정합니다.

### 에이전트 도구

| 도구 | 하는 일 | 데이터 출처 | 범위 |
| --- | --- | --- | --- |
| `search_guidelines` | 식약처 가이드라인·안내서를 의미 기반으로 검색 (직접 구현) | FAISS (RAG) | 필수 |
| `search_law_name`, `search_law_text` | 법령명이나 본문 키워드로 현행 법령 검색 | 법령 MCP | 필수 |
| `get_article` | 특정 법령의 조문 전문 조회 (예: 의료기기법 제6조) | 법령 MCP | 필수 |
| `search_device_approval` | 허가 제품의 품목명, 등급, 허가일, 업체 조회 (직접 구현) | 공공데이터포털 식약처 품목허가 API | 필수 |
| `compare_law_versions` | 법령 개정 전후 조문 비교 | 법령 MCP | 권장 |
| `get_upcoming_changes` | 시행 예정인 개정 사항 조회 | 법령 MCP | 권장 |
| `web_search` | 위 출처에 없는 최신 공지·뉴스 검색 | Gemini 내장 google_search | 선택 |

법령 도구는 직접 만들지 않고, MCP 서버(`https://www.law.go.kr/lawmcp`)의 도구를 langchain-mcp-adapters로 불러와 에이전트에 붙입니다. 서버가 제공하는 24개 중 위 도구만 골라 연결해서 LLM의 도구 선택 혼란을 줄입니다.

**시연 시나리오**: "저주파 자극기를 만들려면 몇 등급이고 어떤 법을 봐야 해?" → 유사 허가 제품의 등급 확인 → 의료기기법과 시행규칙 조문 조회 → 관련 가이드라인 검색 → 조문 번호와 문서 출처를 인용해 답변. 질문 하나로 도구 4개가 모두 쓰입니다.

## 요구사항

필수 기능 7개(F1~F7)는 반드시 구현하고, 권장·선택 기능은 여유가 있으면 추가합니다.

### 기능 요구사항

| ID | 요구사항 | 우선순위 |
| --- | --- | --- |
| F1 | 사용자가 Streamlit 채팅창에 자연어로 규제 질문을 입력한다 | 필수 |
| F2 | 에이전트가 질문에 맞는 도구를 LLM 판단으로 선택하고, 필요하면 여러 도구를 연속 호출한다 | 필수 |
| F3 | 크롤링한 식약처 가이드라인을 RAG로 검색해서 답변에 활용한다 | 필수 |
| F4 | 국가법령정보센터 법령 MCP로 현행 법령과 조문을 실시간 조회한다 (부처별 필터 포함) | 필수 |
| F5 | 식약처 품목허가 API로 실제 허가 제품의 품목, 등급, 업체를 조회한다 | 필수 |
| F6 | 모든 답변에 출처(문서명과 페이지, 법령명과 조문 번호)를 표시한다 | 필수 |
| F7 | 대화 맥락을 유지해서 후속 질문에 답한다 | 필수 |
| F8 | 에이전트가 어떤 도구를 어떤 순서로 썼는지 화면에서 펼쳐 볼 수 있다 | 권장 |
| F9 | 법령의 개정 전후 조문을 비교한다 (법령 MCP의 compare_law_versions) | 선택 |
| F10 | 제품 설명을 입력하면 예상 등급과 필요 서류 체크리스트를 만든다 | 선택 |
| F11 | 위 소스에 없는 최신 공지를 웹 검색한다 | 선택 |

### 비기능 요구사항

- **배포**: 링크만으로 실행되어야 하고, 교수님 PC에 설치가 필요 없어야 합니다.
- **보안**: API 키는 코드와 GitHub에 넣지 않고 `.env`(로컬)와 Streamlit secrets(배포)로만 관리합니다.
- **정확성**: 근거를 찾지 못하면 추측하지 않고 "찾지 못함"이라고 답합니다. 화면 하단에 "참고용이며 법적 효력 없음" 문구를 표시합니다.
- **응답 속도**: 일반 질문은 20초 안에 답합니다.
- **비용**: Gemini 무료 등급과 무료 공공 API만 써서 0원을 목표로 합니다. GPT-5.4 mini로 전환해도 몇 달러 수준입니다.
- **안정성**: Gemini 무료 등급의 분당 요청 제한(429)에 대비해 재시도·대기 로직을 넣습니다.
- **교체 가능성**: LLM 모델명은 설정 한 곳에서만 바꾸면 되도록 합니다.

## 데이터 수집 계획

크롤링한 식약처 PDF 20~50개는 RAG(FAISS)에 넣고, 법령은 벡터DB에 넣지 않고 매번 MCP로 조회합니다. 법은 개정되므로 정적 저장 대신 실시간 조회로 최신성을 보장하는 구조입니다.

| 데이터 | 출처 | 수집 방식 | 저장 위치 |
| --- | --- | --- | --- |
| 가이드라인·안내서·지침 | 식약처 "법령/자료 → 안내서/지침" 게시판 | 크롤러로 PDF 다운로드 (요청 간격 1~2초) | FAISS 인덱스 |
| 법령·조문 | 국가법령정보센터 법령 MCP (인증 불필요) | 질문 시점에 실시간 호출 | 저장 안 함 |
| 의료기기 허가 제품 | 공공데이터포털 식약처 품목허가 API | 질문 시점에 실시간 호출 | 저장 안 함 |

- **범위**: 의료기기 핵심 안내서 20~50개를 목표로 합니다. 우선순위는 품목 분류·등급, 허가·인증·신고 절차, 소프트웨어 의료기기, 전기·기계적 안전, 임상 순입니다.
- **HWP**: 텍스트 추출이 까다로워 PDF를 우선 수집하고, HWP는 변환되는 것만 넣습니다.
- **청크**: 약 1,000자 단위, 150자 겹침으로 나누고 문서명, 페이지, 원본 URL을 메타데이터로 저장해 출처 표시(F6)에 씁니다.
- **사전 발급**: 공공데이터포털 서비스키(품목허가 API 활용신청), Google AI Studio API 키(`GEMINI_API_KEY`).

## 구현 계획

### 폴더 구조

```
final_project/
├─ PLAN.md             # 이 기획서
├─ app.py              # Streamlit 채팅 UI
├─ agent.py            # LangChain 에이전트 조립
├─ config.py           # 모델명, 경로, 키 로딩
├─ tools/
│  ├─ guidelines.py    # search_guidelines (RAG)
│  ├─ law.py           # 법령 MCP 연결, 사용할 도구 선별
│  └─ device.py        # search_device_approval
├─ ingest/
│  ├─ crawl_mfds.py    # 식약처 PDF 크롤링
│  └─ build_index.py   # 청크 → 임베딩 → FAISS
├─ data/raw/           # 내려받은 PDF
├─ data/faiss_index/   # 배포에 포함
├─ .env.example
└─ requirements.txt
```

### Claude Code 착수 지시

> PLAN.md를 읽고 폴더 구조대로 프로젝트를 만들어줘. 먼저 gemini-3.8-flash 연결과 법령 MCP(langchain-mcp-adapters) 연결을 각각 테스트하는 스크립트부터 만들고, 그다음 ingest/crawl_mfds.py와 build_index.py를 만들어. 수업 교안(../pdfs 09~12주차 LangChain, RAG) 코드 스타일에 맞추고, 키는 .env로만 읽어.

### 미정 사항

- [ ] 사용할 Gemini 임베딩 모델의 정확한 ID (AI Studio 콘솔에서 확인)
