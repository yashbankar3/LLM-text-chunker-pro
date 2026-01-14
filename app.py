import streamlit as st
import nltk
from nltk.tokenize import sent_tokenize
import re
import time

# ------------------ NLTK DOWNLOADS ------------------
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="LLM Text Chunker Pro",
    layout="wide"
)

# ------------------ CUSTOM CSS ------------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
    color: white;
}
.title {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
}
.subtitle {
    text-align: center;
    opacity: 0.7;
    margin-bottom: 2em;
}
.card {
    background: rgba(255,255,255,0.05);
    padding: 20px;
    border-radius: 16px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
}
.metric {
    font-size: 1.6rem;
    font-weight: bold;
}
.chunk-box {
    background: rgba(255,255,255,0.04);
    padding: 15px;
    border-radius: 12px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# ------------------ FUNCTIONS ------------------
def estimate_tokens(text):
    """Rough token estimate (safe for LLMs)"""
    return max(1, len(text.split()) // 0.75)

def chunk_text(text, max_tokens=500, overlap=50):
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_tokens = 0

    for sentence in sentences:
        tokens = estimate_tokens(sentence)

        if current_tokens + tokens > max_tokens:
            chunks.append(" ".join(current_chunk))

            # overlap logic
            overlap_sentences = current_chunk[-overlap:] if overlap < len(current_chunk) else current_chunk
            current_chunk = overlap_sentences.copy()
            current_tokens = sum(estimate_tokens(s) for s in current_chunk)

        current_chunk.append(sentence)
        current_tokens += tokens

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks

def show_loader():
    with st.spinner("Chunking text..."):
        time.sleep(1)

# ------------------ HEADER ------------------
st.markdown('<div class="title">🧩 LLM Text Chunker Pro</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Split long text into LLM-ready chunks</div>', unsafe_allow_html=True)

# ------------------ INPUT ------------------
text_input = st.text_area("Paste long text here", height=280)

col1, col2 = st.columns(2)
max_tokens = col1.slider("Max tokens per chunk", 200, 2000, 500)
overlap = col2.slider("Sentence overlap", 0, 10, 2)

if st.button("✨ Chunk Text"):
    if text_input.strip():
        show_loader()

        chunks = chunk_text(text_input, max_tokens, overlap)

        # ------------------ STATS ------------------
        col1, col2, col3 = st.columns(3)
        col1.markdown(f"<div class='card'><div class='metric'>{len(chunks)}</div>Total Chunks</div>", unsafe_allow_html=True)
        col2.markdown(f"<div class='card'><div class='metric'>{max_tokens}</div>Max Tokens</div>", unsafe_allow_html=True)
        col3.markdown(f"<div class='card'><div class='metric'>{overlap}</div>Overlap</div>", unsafe_allow_html=True)

        # ------------------ OUTPUT ------------------
        st.subheader("📦 Generated Chunks")

        output_text = ""
        for i, chunk in enumerate(chunks, 1):
            st.markdown(f"<div class='chunk-box'><b>Chunk {i}</b><br>{chunk}</div>", unsafe_allow_html=True)
            output_text += f"--- CHUNK {i} ---\n{chunk}\n\n"

        st.download_button(
            label="⬇️ Download Chunks",
            data=output_text,
            file_name="chunks.txt",
            mime="text/plain"
        )
    else:
        st.warning("Please paste some text.")
