# Financial RAG Chatbot 구현 플랜 (단순화 버전)

> LangChain + Qdrant 기반 금융 데이터 RAG 챗봇

**작성일**: 2026-02-04
**원칙**: 최소한의 파일, 클래스 없이 함수만, 동작하는 MVP 먼저

---

## 1. 프로젝트 구조

```
security_agent/
├── pyproject.toml          # 의존성
├── docker-compose.yml      # Qdrant
├── .env                    # API 키
├── .gitignore
├── rag.py                  # RAG 핵심 로직 (모든 함수)
├── ingest.py               # 데이터 수집 스크립트
└── app.py                  # Streamlit 챗봇
```

**총 3개 Python 파일**

---

## 2. 데이터셋

| 데이터셋 | 레코드 | 용도 |
|---------|--------|------|
| [nmixx-fin/synthetic_financial_report_korean](https://huggingface.co/datasets/nmixx-fin/synthetic_financial_report_korean) | 20,846 | 메인 RAG 코퍼스 |

---

## 3. 설정 파일

### pyproject.toml

```toml
[project]
name = "financial-rag"
version = "0.1.0"
description = "Financial RAG Chatbot"
requires-python = ">=3.13"
dependencies = [
    "langchain>=0.3.0",
    "langchain-openai>=0.3.0",
    "langchain-google-genai>=2.0.0",
    "langchain-qdrant>=0.2.0",
    "langchain-community>=0.3.0",
    "langchain-text-splitters>=0.3.0",
    "qdrant-client>=1.12.0",
    "sentence-transformers>=3.0.0",
    "datasets>=3.0.0",
    "streamlit>=1.40.0",
    "python-dotenv>=1.0.0",
    "tqdm>=4.66.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

### docker-compose.yml

```yaml
services:
  qdrant:
    image: qdrant/qdrant:latest
    container_name: qdrant
    ports:
      - "6333:6333"
    volumes:
      - ./qdrant_storage:/qdrant/storage
```

### .env

```bash
OPENAI_API_KEY=your_key_here
# 또는
GOOGLE_API_KEY=your_key_here

LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
```

### .gitignore

```gitignore
.env
.venv
__pycache__/
qdrant_storage/
```

---

## 4. 핵심 코드

### rag.py (RAG 핵심 로직)

```python
"""RAG 핵심 로직 - 모든 함수를 하나의 파일에"""
import os
from dotenv import load_dotenv
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

# ===== 설정 =====
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "financial_docs"
EMBEDDING_MODEL = "BAAI/bge-m3"
EMBEDDING_DIM = 1024
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")


# ===== 데이터 로딩 =====
def load_financial_data(limit: int = None) -> list[Document]:
    """HuggingFace에서 금융 데이터 로드"""
    dataset = load_dataset(
        "nmixx-fin/synthetic_financial_report_korean",
        split="train"
    )
    if limit:
        dataset = dataset.select(range(min(limit, len(dataset))))

    return [
        Document(
            page_content=item["text"],
            metadata={"category": item["category"], "doc_id": f"kr_{i}"}
        )
        for i, item in enumerate(dataset)
    ]


# ===== 청킹 =====
def chunk_documents(
    docs: list[Document],
    chunk_size: int = 512,
    overlap: int = 100
) -> list[Document]:
    """문서를 청크로 분할"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ".", "。", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


# ===== 임베딩 =====
def get_embeddings():
    """임베딩 모델 반환"""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# ===== 벡터 스토어 =====
def get_qdrant_client():
    """Qdrant 클라이언트 반환"""
    return QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def ensure_collection():
    """컬렉션이 없으면 생성"""
    client = get_qdrant_client()
    collections = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in collections:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE)
        )
        print(f"컬렉션 '{COLLECTION_NAME}' 생성됨")


def get_vector_store():
    """벡터 스토어 반환"""
    ensure_collection()
    return QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=COLLECTION_NAME,
        embedding=get_embeddings()
    )


def add_documents(docs: list[Document]) -> int:
    """문서를 벡터 스토어에 추가"""
    store = get_vector_store()
    store.add_documents(docs)
    return len(docs)


def search(query: str, k: int = 5) -> list[Document]:
    """유사 문서 검색"""
    store = get_vector_store()
    return store.similarity_search(query, k=k)


# ===== LLM =====
def get_llm():
    """LLM 반환 (OpenAI 또는 Google)"""
    if LLM_PROVIDER == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=LLM_MODEL, temperature=0.1)
    elif LLM_PROVIDER == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.1)
    else:
        raise ValueError(f"지원하지 않는 LLM: {LLM_PROVIDER}")


# ===== RAG =====
SYSTEM_PROMPT = """당신은 금융 전문가 AI입니다.
주어진 컨텍스트를 기반으로 질문에 답변하세요.
컨텍스트에 없는 정보는 추측하지 마세요.
모르면 솔직히 모른다고 하세요.

컨텍스트:
{context}
"""


def ask(question: str, top_k: int = 5) -> dict:
    """RAG로 질문에 답변"""
    # 1. 검색
    docs = search(question, k=top_k)
    context = "\n\n---\n\n".join(d.page_content for d in docs)

    # 2. 생성
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "질문: {question}\n\n답변:")
    ])
    chain = prompt | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {
        "question": question,
        "answer": answer,
        "sources": docs
    }
```

---

### ingest.py (데이터 수집)

```python
"""데이터 수집 스크립트"""
import argparse
from tqdm import tqdm
from rag import load_financial_data, chunk_documents, add_documents, ensure_collection


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000, help="문서 수 제한")
    parser.add_argument("--batch", type=int, default=100, help="배치 크기")
    args = parser.parse_args()

    print(f"데이터 로딩 (limit={args.limit})...")
    docs = load_financial_data(limit=args.limit)
    print(f"  → {len(docs)}개 문서 로드")

    print("청킹...")
    chunks = chunk_documents(docs)
    print(f"  → {len(chunks)}개 청크 생성")

    print("컬렉션 확인...")
    ensure_collection()

    print("벡터 스토어 저장...")
    for i in tqdm(range(0, len(chunks), args.batch)):
        batch = chunks[i:i + args.batch]
        add_documents(batch)

    print(f"완료! {len(chunks)}개 청크 저장됨")


if __name__ == "__main__":
    main()
```

---

### app.py (Streamlit 챗봇)

```python
"""Streamlit 금융 RAG 챗봇"""
import streamlit as st
from rag import ask

# 페이지 설정
st.set_page_config(page_title="금융 RAG 챗봇", page_icon="📈")
st.title("📈 금융 RAG 챗봇")
st.caption("한국어 금융 보고서 기반 Q&A")

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []

# 채팅 히스토리 표시
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "sources" in msg:
            with st.expander("📚 Sources"):
                for src in msg["sources"]:
                    st.caption(src)

# 사용자 입력
if prompt := st.chat_input("질문을 입력하세요..."):
    # 사용자 메시지 추가
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    # AI 응답 생성
    with st.chat_message("assistant"):
        with st.spinner("생각 중..."):
            result = ask(prompt)

            st.write(result["answer"])

            # 소스 표시
            sources = [doc.page_content[:150] + "..." for doc in result["sources"][:3]]
            with st.expander("📚 Sources"):
                for i, src in enumerate(sources, 1):
                    st.caption(f"{i}. {src}")

            # 히스토리에 추가
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": sources
            })
```

---

## 5. 실행 방법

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

---

## 6. 아키텍처

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   User      │────▶│  Streamlit  │────▶│   rag.py    │
│             │◀────│   (app.py)  │◀────│   ask()     │
└─────────────┘     └─────────────┘     └─────────────┘
                                              │
                    ┌─────────────────────────┼─────────────────────────┐
                    │                         │                         │
                    ▼                         ▼                         ▼
             ┌─────────────┐          ┌─────────────┐          ┌─────────────┐
             │   search()  │          │  get_llm()  │          │  context    │
             │   Qdrant    │          │  OpenAI/    │          │  formatting │
             │             │          │  Gemini     │          │             │
             └─────────────┘          └─────────────┘          └─────────────┘
```

---

## 7. 주요 함수 정리

| 함수 | 파일 | 설명 |
|------|------|------|
| `load_financial_data()` | rag.py | HuggingFace 데이터 로드 |
| `chunk_documents()` | rag.py | 문서 청킹 |
| `get_embeddings()` | rag.py | BGE-M3 임베딩 모델 |
| `get_vector_store()` | rag.py | Qdrant 벡터 스토어 |
| `add_documents()` | rag.py | 문서 저장 |
| `search()` | rag.py | 유사 문서 검색 |
| `get_llm()` | rag.py | OpenAI/Gemini LLM |
| `ask()` | rag.py | **RAG 메인 함수** |

---

## 8. 설정값

| 항목 | 기본값 | 설명 |
|------|--------|------|
| EMBEDDING_MODEL | BAAI/bge-m3 | 다국어 임베딩 |
| EMBEDDING_DIM | 1024 | 임베딩 차원 |
| chunk_size | 512 | 청크 크기 |
| overlap | 100 | 청크 오버랩 (~20%) |
| top_k | 5 | 검색 결과 수 |

---

## 9. 확장 가이드 (나중에 필요할 때)

### 하이브리드 검색 추가

```python
# rag.py에 추가
from rank_bm25 import BM25Okapi

def hybrid_search(query: str, docs: list[Document], k: int = 5):
    """BM25 + Vector 하이브리드 검색"""
    # Vector 검색
    vector_results = search(query, k=k*2)

    # BM25 검색
    tokenized = [d.page_content.split() for d in docs]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.split())

    # 점수 결합 (RRF)
    # ... 구현
```

### Reranker 추가

```python
# rag.py에 추가
from sentence_transformers import CrossEncoder

def rerank(query: str, docs: list[Document], k: int = 5):
    """Cross-encoder로 reranking"""
    model = CrossEncoder("BAAI/bge-reranker-base")
    pairs = [(query, d.page_content) for d in docs]
    scores = model.predict(pairs)
    ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
    return [d for d, _ in ranked[:k]]
```

### RAGAS 평가 추가

```python
# evaluate.py 새로 생성
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
# ... 구현
```

---

## 체크리스트

- [ ] pyproject.toml 작성
- [ ] docker-compose.yml 작성
- [ ] .env 설정
- [ ] rag.py 구현
- [ ] ingest.py 구현
- [ ] app.py 구현
- [ ] Qdrant 실행
- [ ] 데이터 수집 테스트
- [ ] 챗봇 동작 확인
