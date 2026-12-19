import json
import pandas as pd
import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_chunks


@st.cache_resource
def load_resources():
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    kb = pd.read_csv("data/kb_articles.csv")
    chunks, embs = build_chunks(kb, strategy=choice["strategy"])
    return choice, chunks, embs


st.title("Airtel Care Assistant")
choice, chunks, embs = load_resources()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")
if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        msg = f"Blocked: {decision}"
        st.warning(msg)
        st.session_state.history.append({"question": question, "outcome": msg})
    else:
        ans, _ = answer_question(
            question,
            chunks,
            embs,
            k=choice["k"],
            threshold=choice["threshold"],
        )
        if ans in (FALLBACK, REFUSAL):
            st.error(ans)
        else:
            st.success(ans)
        st.session_state.history.append({"question": question, "outcome": ans})

for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
    st.sidebar.divider()