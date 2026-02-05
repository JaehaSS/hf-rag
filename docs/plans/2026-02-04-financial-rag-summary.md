# Financial RAG Chatbot 구현 완료

## 개요
- **날짜**: 2026-02-04
- **요청**: LangChain + Qdrant 조합으로 금융 데이터 RAG 챗봇 구현

## 변경 사항

### 생성된 파일
| 파일 | 설명 |
|------|------|
| `rag.py` | RAG 핵심 로직 (데이터 로딩, 청킹, 임베딩, 검색, LLM, ask 함수) |
| `ingest.py` | 데이터 수집 스크립트 |
| `app.py` | Streamlit 챗봇 UI |
| `.env.example` | 환경 변수 템플릿 |

### 수정된 파일
| 파일 | 변경 내용 |
|------|----------|
| `pyproject.toml` | 의존성 추가 |
| `.gitignore` | .env, qdrant_storage 등 추가 |

### 삭제된 파일
- `main.py` (불필요)
- `src/` 디렉토리 (단순화)

## 구현 세부사항

### 아키텍처
```
User → Streamlit (app.py) → RAG (rag.py) → Qdrant + LLM
```

### 주요 함수 (rag.py)
| 함수 | 설명 |
|------|------|
| `load_financial_data()` | HuggingFace 데이터 로드 |
| `chunk_documents()` | 문서 청킹 (512자, 100자 오버랩) |
| `get_embeddings()` | BGE-M3 임베딩 모델 |
| `get_vector_store()` | Qdrant 벡터 스토어 |
| `search()` | 유사 문서 검색 |
| `get_llm()` | OpenAI/Gemini LLM |
| `ask()` | **RAG 메인 함수** |

### 설정값
| 항목 | 값 |
|------|-----|
| 임베딩 모델 | BAAI/bge-m3 (1024차원) |
| 청크 크기 | 512자 |
| 오버랩 | 100자 (~20%) |
| 검색 결과 | top 5 |

## 사용법

```bash
# 1. 의존성 설치
uv sync

# 2. 환경 변수 설정
cp .env.example .env
# .env 파일에 API 키 입력

# 3. Qdrant 시작
docker-compose up -d

# 4. 데이터 수집 (처음 한 번만)
python ingest.py --limit 1000

# 5. 챗봇 실행
streamlit run app.py
```

## 향후 개선 사항

1. **하이브리드 검색**: BM25 + Vector 조합
2. **Reranker**: Cross-encoder로 검색 품질 향상
3. **RAGAS 평가**: RAG 품질 측정
4. **캐싱**: 임베딩 모델 캐싱으로 성능 개선

## 파일 구조 (최종)

```
security_agent/
├── pyproject.toml
├── docker-compose.yml
├── .env
├── .env.example
├── .gitignore
├── rag.py              # RAG 핵심 (~140줄)
├── ingest.py           # 데이터 수집 (~30줄)
├── app.py              # Streamlit UI (~45줄)
└── docs/
    └── plans/
        ├── 2026-02-04-financial-rag-chatbot-plan.md
        └── 2026-02-04-financial-rag-summary.md
```
