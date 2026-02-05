# Code Review: Financial RAG Chatbot Plan

## Overview
- **Date**: 2026-02-04
- **Reviewer**: Claude
- **Target**: `docs/plans/2026-02-04-financial-rag-chatbot-plan.md`
- **Verdict**: REQUEST CHANGES

## Summary

기존 플랜은 프로덕션급 엔터프라이즈 아키텍처로 설계되어 있습니다. 학습/실습 목적의 프로젝트에는 **과도한 복잡도**를 가지고 있습니다.

---

## Findings

### Critical Issues: Over-engineering

#### 1. 과도한 디렉토리 분리 (8개 하위 디렉토리)

**현재**:
```
src/
├── data/
├── chunking/
├── embeddings/
├── vectorstore/
├── retrieval/
├── generation/
├── evaluation/
└── chatbot/
```

**문제점**:
- 각 디렉토리에 `__init__.py` 필수 (8개 추가 파일)
- 파일 간 import 경로가 복잡해짐
- 학습/실습 프로젝트에 불필요한 구조
- 파일당 10-30줄 코드인데 디렉토리로 분리

#### 2. 불필요한 클래스화

| 클래스 | 라인 수 | 실제 로직 | 대안 |
|--------|---------|-----------|------|
| `FinancialDataLoader` | 45줄 | 2개 함수 | 함수 2개 |
| `FinancialTextSplitter` | 30줄 | 1개 함수 | 함수 1개 |
| `QdrantStore` | 60줄 | 래퍼 | LangChain 직접 사용 |
| `CrossEncoderReranker` | 25줄 | 1개 함수 | 함수 1개 |
| `RAGChain` | 50줄 | 1개 함수 | 함수 1개 |
| `RAGEvaluator` | 45줄 | 2개 함수 | 함수 2개 |
| `Settings` | 35줄 | 설정 | `os.environ` 직접 사용 |

**문제점**:
- 클래스 인스턴스화 오버헤드
- 불필요한 `self.` 접두사
- 상속, 확장성 - 현재 필요 없음
- "나중에 필요할 수도 있어서" = YAGNI 위반

#### 3. 복잡도 지표

| 지표 | 현재 | 권장 | 판정 |
|------|------|------|------|
| 파일 수 | 15+ | 3-5 | ❌ |
| 클래스 수 | 7 | 0-2 | ❌ |
| 디렉토리 깊이 | 3 | 1-2 | ❌ |
| Import 경로 | `src.generation.chain` | `rag` | ❌ |

---

## Recommendations: 단순화된 구조

### 제안 1: 미니멀 구조 (권장)

```
security_agent/
├── pyproject.toml
├── .env
├── docker-compose.yml
├── ingest.py          # 데이터 수집 스크립트
├── app.py             # Streamlit 챗봇 (메인)
└── rag.py             # RAG 핵심 로직 (모든 함수)
```

**총 3개 Python 파일**로 동일한 기능 구현 가능

### 제안 2: 약간의 분리

```
security_agent/
├── pyproject.toml
├── .env
├── docker-compose.yml
├── scripts/
│   └── ingest.py      # 데이터 수집
├── rag.py             # RAG 핵심 로직
├── app.py             # Streamlit UI
└── evaluate.py        # RAGAS 평가 (선택)
```

---

## 단순화된 코드 예시

### rag.py (모든 핵심 로직을 함수로)

```python
"""RAG 핵심 로직 - 모든 함수를 하나의 파일에"""
import os
from dotenv import load_dotenv
from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from qdrant_client import QdrantClient

load_dotenv()

# ===== 설정 =====
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "financial_docs"
EMBEDDING_MODEL = "BAAI/bge-m3"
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
def chunk_documents(docs: list[Document], chunk_size=512, overlap=100) -> list[Document]:
    """문서를 청크로 분할"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ".", " ", ""]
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
        encode_kwargs={"normalize_embeddings": True}
    )


# ===== 벡터 스토어 =====
def get_vector_store(embeddings=None):
    """Qdrant 벡터 스토어 반환"""
    if embeddings is None:
        embeddings = get_embeddings()

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings
    )


def ingest_documents(docs: list[Document]):
    """문서를 벡터 스토어에 저장"""
    store = get_vector_store()
    store.add_documents(docs)
    return len(docs)


# ===== RAG 체인 =====
SYSTEM_PROMPT = """당신은 금융 전문가 AI입니다.
컨텍스트를 기반으로 질문에 답변하세요. 모르면 모른다고 하세요.

컨텍스트:
{context}
"""

def ask(question: str, top_k: int = 5) -> dict:
    """RAG로 질문에 답변"""
    # 검색
    store = get_vector_store()
    docs = store.similarity_search(question, k=top_k)
    context = "\n\n---\n\n".join(d.page_content for d in docs)

    # 생성
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0.1)
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "질문: {question}\n\n답변:")
    ])

    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {
        "question": question,
        "answer": answer,
        "sources": docs
    }
```

### ingest.py (데이터 수집)

```python
"""데이터 수집 스크립트"""
from rag import load_financial_data, chunk_documents, ingest_documents

def main():
    print("데이터 로딩...")
    docs = load_financial_data(limit=1000)
    print(f"로드: {len(docs)}개")

    print("청킹...")
    chunks = chunk_documents(docs)
    print(f"청크: {len(chunks)}개")

    print("벡터 스토어 저장...")
    count = ingest_documents(chunks)
    print(f"완료: {count}개 저장")

if __name__ == "__main__":
    main()
```

### app.py (Streamlit UI)

```python
"""Streamlit 챗봇"""
import streamlit as st
from rag import ask

st.title("📈 금융 RAG 챗봇")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("질문하세요..."):
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("생각 중..."):
            result = ask(prompt)
            st.write(result["answer"])

            with st.expander("📚 Sources"):
                for i, doc in enumerate(result["sources"][:3], 1):
                    st.text(f"{i}. {doc.page_content[:150]}...")

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"]
    })
```

---

## 비교: 기존 vs 단순화

| 항목 | 기존 | 단순화 |
|------|------|--------|
| Python 파일 수 | 15+ | 3 |
| 디렉토리 | 8 | 0 (루트만) |
| 클래스 | 7 | 0 |
| 라인 수 | ~600 | ~150 |
| 학습 곡선 | 높음 | 낮음 |
| 기능 | 동일 | 동일 |

---

## 선택적 기능 (나중에 추가)

단순 버전으로 시작 후, 필요시 추가:

1. **하이브리드 검색** - BM25 + Vector (실제로 필요할 때)
2. **Reranker** - 성능 개선이 필요할 때
3. **RAGAS 평가** - 품질 측정이 필요할 때
4. **설정 분리** - 환경별 배포가 필요할 때

---

## 결론

**기존 플랜은 기각하고, 단순화된 버전으로 시작하는 것을 권장합니다.**

- 학습/실습 목적에는 단순 구조가 적합
- 동작하는 MVP를 먼저 만들고
- 필요에 따라 복잡도를 추가하는 것이 올바른 접근

> "Make it work, make it right, make it fast" - Kent Beck

---

## Files Reviewed
- `docs/plans/2026-02-04-financial-rag-chatbot-plan.md`
