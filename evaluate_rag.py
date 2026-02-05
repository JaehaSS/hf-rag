"""RAG 평가 스크립트 - RAGAS 기반"""
import os
import asyncio
import argparse
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from dotenv import load_dotenv
from google.genai import Client
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from rag import ask, LLM_MODEL, EMBEDDING_MODEL

load_dotenv()

# RAGAS collections 메트릭이 agenerate()만 호출하지만
# Google genai Client는 sync만 지원하므로, sync generate()를 async로 감싼다.
_executor = ThreadPoolExecutor(max_workers=4)


def _patch_llm_async(llm):
    """sync LLM의 agenerate를 thread pool 기반 async로 패치"""
    original_generate = llm.generate

    async def _agenerate(prompt, response_model):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            _executor, original_generate, prompt, response_model
        )

    llm.agenerate = _agenerate
    return llm

# ===== 평가용 질문 데이터셋 =====
# 금융 도메인 질문 + 기대 답변(reference)
EVAL_QUESTIONS = [
    {
        "question": "삼성전자의 매출 현황에 대해 설명해주세요.",
        "reference": "삼성전자는 반도체, 스마트폰, 가전 등 다양한 사업부에서 매출을 창출하고 있으며, 반도체 부문이 주요 매출원입니다.",
    },
    {
        "question": "ESG 경영이란 무엇인가요?",
        "reference": "ESG는 환경(Environmental), 사회(Social), 지배구조(Governance)의 약자로, 기업의 비재무적 성과를 평가하는 지표입니다.",
    },
    {
        "question": "한국은행의 기준금리 정책에 대해 알려주세요.",
        "reference": "한국은행은 물가 안정과 경제 성장을 위해 기준금리를 조정하며, 금융통화위원회에서 결정합니다.",
    },
    {
        "question": "코스피 지수의 최근 동향은 어떤가요?",
        "reference": "코스피 지수는 한국 주식시장의 대표 지수로, 거시경제 환경과 글로벌 시장 상황에 따라 변동합니다.",
    },
    {
        "question": "DART 공시 시스템이란 무엇인가요?",
        "reference": "DART는 금융감독원이 운영하는 전자공시시스템으로, 상장법인의 사업보고서, 감사보고서 등 공시 정보를 제공합니다.",
    },
    {
        "question": "국내 은행의 자산건전성 지표에는 무엇이 있나요?",
        "reference": "은행의 자산건전성 지표로는 고정이하여신비율, 대손충당금적립비율, BIS 자기자본비율 등이 있습니다.",
    },
    {
        "question": "한국 기업의 배당 정책 동향은 어떤가요?",
        "reference": "한국 기업들은 주주환원 강화 추세에 따라 배당성향을 높이고 있으며, 중간배당 도입도 증가하고 있습니다.",
    },
    {
        "question": "금융 시장에서 유동성이란 무엇인가요?",
        "reference": "유동성은 자산을 가격 손실 없이 빠르게 현금화할 수 있는 정도를 의미하며, 시장의 안정성과 효율성을 나타내는 지표입니다.",
    },
]


def run_evaluation(top_k: int = 5, output_file: str = None):
    """RAGAS 평가 실행"""
    # 평가용 LLM & 임베딩 설정
    google_client = Client(api_key=os.getenv("GOOGLE_API_KEY"))
    evaluator_llm = llm_factory(LLM_MODEL, provider="google", client=google_client)
    _patch_llm_async(evaluator_llm)
    evaluator_embeddings = embedding_factory(provider="huggingface", model=EMBEDDING_MODEL, interface="modern")

    # 평가 메트릭 초기화
    faithfulness = Faithfulness(llm=evaluator_llm)
    answer_relevancy = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)
    context_precision = ContextPrecision(llm=evaluator_llm)
    context_recall = ContextRecall(llm=evaluator_llm)

    # RAG 실행 + 메트릭별 평가
    print("=" * 50)
    print("RAG 파이프라인 실행 및 평가 중...")
    print("=" * 50)

    rows = []
    for item in EVAL_QUESTIONS:
        q = item["question"]
        ref = item["reference"]

        # RAG 파이프라인 실행
        result = ask(q, top_k=top_k)
        answer = result["answer"]
        contexts = [doc.page_content for doc in result["sources"]]

        # 각 메트릭 평가
        f_score = faithfulness.score(user_input=q, response=answer, retrieved_contexts=contexts)
        ar_score = answer_relevancy.score(user_input=q, response=answer)
        cp_score = context_precision.score(user_input=q, reference=ref, retrieved_contexts=contexts)
        cr_score = context_recall.score(user_input=q, retrieved_contexts=contexts, reference=ref)

        row = {
            "question": q,
            "faithfulness": f_score.value,
            "answer_relevancy": ar_score.value,
            "context_precision": cp_score.value,
            "context_recall": cr_score.value,
        }
        rows.append(row)
        print(f"  [완료] {q[:30]}... | F={f_score.value:.2f} AR={ar_score.value:.2f} CP={cp_score.value:.2f} CR={cr_score.value:.2f}")

    df = pd.DataFrame(rows)

    # 전체 평균 출력
    print("\n" + "=" * 50)
    print("평가 결과 (평균)")
    print("=" * 50)
    for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        print(f"  {col:30s}: {df[col].mean():.4f}")

    # 질문별 상세 결과
    print("\n" + "=" * 50)
    print("질문별 상세 결과")
    print("=" * 50)
    for _, row in df.iterrows():
        print(f"\n  Q: {row['question'][:50]}...")
        print(f"    faithfulness             : {row['faithfulness']:.4f}")
        print(f"    answer_relevancy         : {row['answer_relevancy']:.4f}")
        print(f"    context_precision        : {row['context_precision']:.4f}")
        print(f"    context_recall           : {row['context_recall']:.4f}")

    # 결과 저장
    if output_file:
        df.to_csv(output_file, index=False, encoding="utf-8-sig")
        print(f"\n결과 저장됨: {output_file}")

    return df


def main():
    parser = argparse.ArgumentParser(description="RAG 평가 스크립트")
    parser.add_argument("--top-k", type=int, default=5, help="검색 문서 수 (기본: 5)")
    parser.add_argument("--output", type=str, default="eval_results.csv", help="결과 CSV 파일명")
    args = parser.parse_args()

    run_evaluation(top_k=args.top_k, output_file=args.output)


if __name__ == "__main__":
    main()
