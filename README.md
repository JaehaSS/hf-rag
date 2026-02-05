# Financial RAG Chatbot

한국어 금융 보고서 기반 RAG(Retrieval-Augmented Generation) 챗봇.
HuggingFace 금융 데이터셋을 Qdrant 벡터DB에 저장하고, Streamlit UI를 통해 질의응답을 수행한다.

## 아키텍처

```
사용자 질문
    │
    ▼
┌─────────┐    BGE-M3 임베딩     ┌─────────┐    상위 K개 문서     ┌─────────┐
│Streamlit │ ──────────────────► │ Qdrant  │ ──────────────────► │ Gemini  │
│  (UI)    │                     │(벡터DB) │                     │  (LLM)  │
└─────────┘                     └─────────┘                     └─────────┘
                                                                     │
                                                                     ▼
                                                                  답변 생성
```

## 사용 데이터셋

| 데이터셋 | 건수 | 설명 |
|----------|------|------|
| `nmixx-fin/synthetic_financial_report_korean` | ~5,000 | 합성 금융 보고서 |
| `nmixx-fin/opensource_korean_finance_datasets` | ~502,000 | 오픈소스 한국어 금융 데이터 |
| `nmixx-fin/synthetic_dart_report_korean` | ~5,000 | 합성 DART 공시 보고서 |

## 기술 스택

- **임베딩**: BAAI/bge-m3 (1024차원, 코사인 유사도)
- **벡터DB**: Qdrant (Docker)
- **LLM**: Google Gemini 또는 OpenAI (환경변수로 전환)
- **프레임워크**: LangChain
- **UI**: Streamlit
- **RAG 평가**: RAGAS
- **패키지 관리**: uv

## 파일 구조

```
.
├── app.py               # Streamlit 챗봇 UI
├── rag.py               # RAG 핵심 로직 (데이터 로딩, 청킹, 임베딩, 검색, 생성)
├── ingest.py            # 데이터 수집 스크립트 (HuggingFace → Qdrant)
├── evaluate_rag.py      # RAGAS 기반 RAG 평가 스크립트
├── docker-compose.yml   # Qdrant 컨테이너 설정
├── pyproject.toml       # Python 의존성 정의
├── uv.lock              # 의존성 잠금 파일
├── .env                 # 환경변수 (API 키, LLM 설정)
└── .env.example         # 환경변수 예시
```

### 각 파일 역할

- **`rag.py`** — 전체 RAG 파이프라인의 핵심 모듈. 데이터 로딩(`load_financial_data`), 청킹(`chunk_documents`), 임베딩(`get_embeddings`), Qdrant 벡터 스토어 관리, LLM 호출, 질의응답(`ask`) 함수를 포함한다.
- **`ingest.py`** — 3개 HuggingFace 데이터셋을 로드하여 청킹 후 Qdrant에 배치 저장하는 수집 스크립트. `--limit`과 `--batch` 옵션을 지원한다.
- **`app.py`** — Streamlit 기반 챗봇 UI. 사용자 질문을 받아 `rag.ask()`를 호출하고, 답변과 참조 문서를 표시한다.
- **`evaluate_rag.py`** — RAGAS 프레임워크를 사용한 RAG 파이프라인 평가 스크립트. 8개 금융 도메인 질문으로 Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall 4개 메트릭을 측정하고 CSV로 결과를 저장한다.
- **`docker-compose.yml`** — Qdrant 벡터DB 컨테이너를 정의. 데이터는 `./qdrant_data`에 바인드 마운트된다.

## 실행 방법

### 1. 환경 설정

```bash
# 의존성 설치
uv sync

# 환경변수 설정
cp .env.example .env
# .env 파일에서 GOOGLE_API_KEY 입력
```

### 2. Qdrant 실행

```bash
docker-compose up -d
```

### 3. 데이터 수집

```bash
# 데이터셋당 1000건씩 수집 (총 ~3000건)
uv run python ingest.py --limit 1000

# 전체 데이터 수집 (50만건 이상, 오래 걸림)
uv run python ingest.py --limit 0
```

### 4. 챗봇 실행

```bash
uv run streamlit run app.py
```

### 5. RAG 평가

RAGAS 프레임워크로 RAG 파이프라인의 품질을 평가한다.

```bash
# 기본 평가 실행 (top-k=5, 결과 → eval_results.csv)
uv run python evaluate_rag.py

# 검색 문서 수 조정
uv run python evaluate_rag.py --top-k 10

# 결과 파일 지정
uv run python evaluate_rag.py --output my_results.csv
```

#### 평가 메트릭

| 메트릭 | 설명 | 측정 대상 |
|--------|------|-----------|
| **Faithfulness** | 답변이 검색된 컨텍스트에 근거하는지 | 환각(hallucination) 방지 |
| **AnswerRelevancy** | 답변이 질문에 적절한지 | 답변 품질 |
| **ContextPrecision** | 검색된 문서 중 관련 문서 비율 | 검색 정밀도 |
| **ContextRecall** | 필요한 정보를 얼마나 검색했는지 | 검색 재현율 |

#### 평가 흐름

```
평가 질문 (8개) → RAG 파이프라인 실행 → 답변 + 컨텍스트 수집 → RAGAS 메트릭 평가 → CSV 저장
```

`evaluate_rag.py`의 `EVAL_QUESTIONS` 리스트에 질문/정답 쌍을 추가하여 평가 범위를 확장할 수 있다.

## 환경변수

| 변수 | 설명 | 기본값 |
|------|------|--------|
| `GOOGLE_API_KEY` | Google AI API 키 | - |
| `OPENAI_API_KEY` | OpenAI API 키 | - |
| `LLM_PROVIDER` | LLM 제공자 (`google` 또는 `openai`) | `openai` |
| `LLM_MODEL` | 사용할 모델명 | `gpt-4o-mini` |
| `QDRANT_HOST` | Qdrant 호스트 | `localhost` |
| `QDRANT_PORT` | Qdrant 포트 | `6333` |
