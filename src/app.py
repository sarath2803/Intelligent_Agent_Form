import streamlit as st
import summarizer
import qa_agent
from embedder import VectorStore  # Added for multi-form retrieval

st.title("Intelligent Form Agent")

# Multi-form input
st.header("Upload Multiple Forms")
uploaded_files = st.file_uploader("Upload text files (.txt)", type=["txt"], accept_multiple_files=True)
documents = []
if uploaded_files:
    for uploaded_file in uploaded_files:
        file_content = uploaded_file.read().decode("utf-8")
        documents.append(file_content)
    st.success(f"Loaded {len(documents)} forms.")
else:
    st.info("Upload at least one form to proceed.")

# Vector store for multi-form queries
vector_store = VectorStore() if documents else None
if vector_store:
    vector_store.add_documents(documents)

# Summary (for first form or combined)
col1, col2 = st.columns(2)
with col1:
    st.header("Summary Output")
    if documents:
        summary = summarizer.summarize_text(documents[0])  # Summarize first; could combine
        st.write(summary)
    else:
        st.write("Upload forms to see summary.")

# Question and Answer (supports single or multi via retrieval)
with col2:
    st.header("Ask a Question")
    question = st.text_input("Enter your question (single or across forms)")
    if st.button("Answer") and question and documents:
        if len(documents) == 1:
            answer = qa_agent.answer_question(question, documents)
        else:
            context = vector_store.search(question, k=len(documents))
            answer = qa_agent.answer_question(question, context)
        st.write(f"**Answer:** {answer}")
    else:
        st.write("Enter a question and upload forms.")