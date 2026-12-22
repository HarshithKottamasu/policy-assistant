"""The web interface. Run with: streamlit run app.py"""

import hashlib
import io

import streamlit as st

import rag

st.set_page_config(page_title="Policy Assistant")
st.title("Health Insurance Policy Assistant")
st.caption("For information only. Always confirm answers with your insurer.")

uploaded = st.file_uploader("Upload a policy PDF", type="pdf")
if uploaded is None:
    st.stop()

file_bytes = uploaded.getvalue()
file_id = hashlib.sha256(file_bytes).hexdigest()[:16]

# Streamlit reruns this whole file after every action, so index each PDF once.
if st.session_state.get("file_id") != file_id:
    with st.spinner("Reading the policy..."):
        pages = rag.remove_headers(rag.read_pdf(io.BytesIO(file_bytes)))
        if not pages:
            st.error("No text found. This PDF may be a scanned image.")
            st.stop()
        chunks = rag.make_chunks(pages)
        st.session_state.collection = rag.build_index(chunks, name=f"policy-{file_id}")
        st.session_state.file_id = file_id

st.success(f"Policy ready: {st.session_state.collection.count()} sections indexed.")

question = st.text_input("Ask a question", placeholder="Is air ambulance covered?")
if not question.strip():
    st.stop()

try:
    with st.spinner("Searching the policy and writing an answer..."):
        reply, chunks = rag.answer(st.session_state.collection, question)
except Exception as error:
    st.error(f"Couldn't get an answer. Is Ollama running? Details: {error}")
    st.stop()

st.markdown("### Answer")
st.write(reply)

for problem in rag.check_citations(reply, chunks):
    st.warning(f"Check this answer carefully. {problem}")

with st.expander("Policy text used for this answer"):
    for chunk in chunks:
        st.markdown(f"**{rag.page_label(chunk)}** (distance {chunk['distance']:.2f})")
        st.write(chunk["text"])
