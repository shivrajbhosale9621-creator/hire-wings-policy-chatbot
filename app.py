
"""Streamlit UI for the policy chatbot.

Run with: streamlit run app.py
The Groq API key is read from the local .env file by chatbot.py.
"""

import os

import streamlit as st

from chatbot import answer_question, load_env_file


load_env_file()
API_KEY_CONFIGURED = bool(os.getenv("GROQ_API_KEY"))

SAMPLE_QUESTIONS = [
    "How many days of paid leave do I get per year?",
    "Can I claim an expense without a receipt?",
    "Does the company cover pet insurance?",
    "How many days per week can I work from home?",
]


st.set_page_config(page_title="Policy Chatbot", page_icon="💬")
st.title("Policy Chatbot")
st.caption("Answers come from made-up company policy files, with sources.")

with st.sidebar:
    st.header("How it works")
    st.write("LangChain RAG flow: embed, retrieve, guard, answer or refuse.")
    st.write("1. Policy chunks are embedded in FAISS.")
    st.write("2. Similar chunks are retrieved for the question.")
    st.write("3. Guard blocks instruction-like chunks before the LLM call.")
    st.write("4. The LLM answers only from clean retrieved chunks.")
    st.divider()
    if API_KEY_CONFIGURED:
        st.success("Groq API key found in .env")
    else:
        st.warning("No Groq API key found. Running in fallback mode.")
        st.code("GROQ_API_KEY=your_key_here", language="bash")
        st.caption("Put this in a local .env file. Never commit .env to GitHub.")
    use_llm = st.toggle(
        "Use LLM",
        value=API_KEY_CONFIGURED,
        disabled=not API_KEY_CONFIGURED,
    )
    st.divider()
    st.write("Evaluation: planted wrong-answer run 9/10, real run 10/10.")
    st.code("python eval.py", language="bash")

st.write("Try a sample question:")
columns = st.columns(2)
for index, sample in enumerate(SAMPLE_QUESTIONS):
    if columns[index % 2].button(sample, use_container_width=True):
        st.session_state["pending_question"] = sample

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about leave, expenses, travel, or work from home")
if not question:
    question = st.session_state.pop("pending_question", None)

if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Checking policy..."):
            result = answer_question(question, use_llm=use_llm)
        for blocked in result["blocked"]:
            st.warning(
                f"Blocked injection from {blocked['source']}: {blocked['text']}"
            )
        st.markdown(result["answer"])

    blocked_note = ""
    if result["blocked"]:
        blocked_note = "\n\nBlocked injection: " + "; ".join(
            f"{blocked['source']}: {blocked['text']}" for blocked in result["blocked"]
        )
    st.session_state["messages"].append(
        {"role": "assistant", "content": result["answer"] + blocked_note}
    )