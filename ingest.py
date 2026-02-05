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
