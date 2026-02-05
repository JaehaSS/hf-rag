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
