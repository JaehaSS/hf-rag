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
DATASETS = [
    "nmixx-fin/synthetic_financial_report_korean",
    "nmixx-fin/opensource_korean_finance_datasets",
    "nmixx-fin/synthetic_dart_report_korean",
]


def load_financial_data(limit: int = None) -> list[Document]:
    """HuggingFace에서 금융 데이터 로드 (3개 데이터셋 통합)"""
    all_docs = []
    for ds_name in DATASETS:
        print(f"  로딩: {ds_name}")
        dataset = load_dataset(ds_name, split="train")
        if limit:
            dataset = dataset.select(range(min(limit, len(dataset))))

        short_name = ds_name.split("/")[-1]
        for i, item in enumerate(dataset):
            all_docs.append(
                Document(
                    page_content=item["text"],
                    metadata={
                        "category": item.get("category", ""),
                        "source": item.get("source", short_name),
                        "dataset": short_name,
                        "doc_id": f"{short_name}_{i}",
                    }
                )
            )
        print(f"    → {min(limit, len(dataset)) if limit else len(dataset)}개 로드")

    return all_docs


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
