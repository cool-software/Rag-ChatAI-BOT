import streamlit as st

from rag_chatbot import RAGChatbot


st.set_page_config(
    page_title="HK Labour RAG Chatbot",
    page_icon="💬",
    layout="centered",
)

st.title("💬 HK Labour RAG Chatbot")
st.caption("Ask questions about Hong Kong labour regulations (English).")


@st.cache_resource
def load_bot() -> RAGChatbot:
    return RAGChatbot()


bot = load_bot()
show_sources = st.checkbox("Show sources", value=False)

if "history" not in st.session_state:
    st.session_state.history = []


with st.form("chat_form", clear_on_submit=True):
    question = st.text_input(
        "Your question",
        placeholder="e.g. What are the rules for recruitment agencies?",
    )
    submitted = st.form_submit_button("Ask")


if submitted and question.strip():
    result = bot.ask(question.strip())
    st.session_state.history.append(
        {
            "question": question.strip(),
            "answer": result["answer"],
            "references": result["references"],
        }
    )


for item in reversed(st.session_state.history):
    st.markdown(f"**You:** {item['question']}")
    st.markdown(f"**Assistant:** {item['answer']}")
    if show_sources:
        st.markdown("**Sources:**")
        for ref in item["references"]:
            st.markdown(
                f"- {ref['title']} (score={ref['score']})  \n"
                f"  {ref['url']}"
            )
    st.divider()
