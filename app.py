import streamlit as st
import os
import time
from rag_using_langchain import YouTubeSummarizerRAG

# Page Configuration
st.set_page_config(
    page_title="NexusAI | YouTube Summarizer & RAG",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Mode, Glassmorphism & Animations)
st.markdown("""
<style>
    /* Global Typography & Background */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Background Gradient */
    .stApp {
        background: radial-gradient(circle at 10% 20%, rgb(15, 23, 42) 0%, rgb(9, 13, 22) 90%);
        color: #e2e8f0;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.75) !important;
        backdrop-filter: blur(16px);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    
    /* Header Gradient Text */
    .title-gradient {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 2.8rem;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
        font-weight: 300;
    }

    /* Glassmorphic Cards */
    .glass-card {
        background: rgba(30, 41, 59, 0.5);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.3s ease, border-color 0.3s ease;
        margin-bottom: 1.5rem;
    }
    .glass-card:hover {
        transform: translateY(-3px);
        border-color: rgba(79, 172, 254, 0.4);
    }

    /* Primary Button Styling */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
        color: white;
        border: none;
        padding: 0.6rem 1.8rem;
        font-weight: 600;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(255, 65, 108, 0.3);
        transition: all 0.3s ease;
        width: 100%;
    }
    div.stButton > button:first-child:hover {
        transform: scale(1.02);
        box-shadow: 0 6px 20px rgba(255, 65, 108, 0.5);
        background: linear-gradient(135deg, #ff4b2b 0%, #ff416c 100%);
    }

    /* Secondary Action Button */
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        color: white;
        border-radius: 12px;
        border: 1px solid rgba(255,255,255,0.1);
        width: 100%;
    }

    /* Metric Boxes */
    div[data-testid="metric-container"] {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 1rem;
        border-radius: 12px;
        text-align: center;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 8px;
        color: #94a3b8;
        font-size: 1rem;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        color: #00f2fe !important;
        border-bottom: 2px solid #00f2fe !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "rag_pipeline" not in st.session_state:
    st.session_state.rag_pipeline = None
if "indexed_video_id" not in st.session_state:
    st.session_state.indexed_video_id = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "video_summary" not in st.session_state:
    st.session_state.video_summary = None

# Sidebar Configuration
with st.sidebar:
    st.markdown("### ⚙️ Engine Settings")
    st.markdown("Configure local Ollama RAG parameters.")
    
    ollama_url = st.text_input("Ollama Base URL", value="http://localhost:11434", help="Local host endpoint for Ollama API.")
    llm_model = st.text_input("LLM Model", value="qwen3:4b-instruct", help="Generation model hosted in Ollama.")
    embedding_model = st.text_input("Embedding Model", value="nomic-embed-text", help="Embedding vector model hosted in Ollama.")
    
    st.markdown("---")
    st.markdown("### 🧩 Text Splitter")
    chunk_size = st.slider("Chunk Size", min_value=500, max_value=2000, value=1000, step=100)
    chunk_overlap = st.slider("Chunk Overlap", min_value=50, max_value=500, value=200, step=50)
    
    if st.button("🔄 Apply Configuration"):
        st.session_state.rag_pipeline = YouTubeSummarizerRAG(
            llm_model=llm_model,
            embedding_model=embedding_model,
            base_url=ollama_url,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        st.toast("Settings applied successfully!", icon="✅")

if st.session_state.rag_pipeline is None:
    st.session_state.rag_pipeline = YouTubeSummarizerRAG(
        llm_model=llm_model,
        embedding_model=embedding_model,
        base_url=ollama_url,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

# Main Content Header
st.markdown('<div class="title-gradient">NexusAI YouTube Studio</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Autonomous AI Summarizer & Transcript Intelligence powered by Local Ollama</div>', unsafe_allow_html=True)

# Video Ingestion Section
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("#### 📺 Input YouTube URL or Video ID")
    video_input = st.text_input("Paste YouTube link here", value="Gfr50f6ZBvo", placeholder="e.g. https://www.youtube.com/watch?v=Gfr50f6ZBvo")
    
    ingest_btn = st.button("⚡ Index & Process Video")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    extracted_id = YouTubeSummarizerRAG.extract_video_id(video_input) if video_input else None
    if extracted_id:
        st.markdown('<div class="glass-card" style="text-align:center;">', unsafe_allow_html=True)
        st.markdown("#### Preview")
        st.image(f"https://img.youtube.com/vi/{extracted_id}/hqdefault.jpg", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

# Handle Ingestion
if ingest_btn and video_input:
    with st.spinner("Processing video transcript and embedding into FAISS vector space..."):
        try:
            status_msg = st.session_state.rag_pipeline.ingest_video(video_input)
            st.session_state.indexed_video_id = extracted_id
            st.session_state.video_summary = None
            st.session_state.chat_history = []
            st.success(status_msg, icon="🔥")
        except Exception as e:
            st.error(f"Failed to ingest video: {str(e)}", icon="🚨")

# Tabs for Summary and Chatbot
if st.session_state.indexed_video_id:
    st.markdown("---")
    tab1, tab2 = st.tabs(["✨ Executive Summary", "💬 AI Chat Assistant"])
    
    with tab1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown(f"### Comprehensive AI Breakdown for Video ID: `{st.session_state.indexed_video_id}`")
        
        if st.session_state.video_summary is None:
            if st.button("🚀 Generate Full Video Summary"):
                with st.spinner("Synthesizing core themes, key takeaways, and insights..."):
                    try:
                        summary_res = st.session_state.rag_pipeline.generate_summary()
                        st.session_state.video_summary = summary_res
                        st.rerun()
                    except Exception as e:
                        st.error(f"Summary generation error: {e}")
        else:
            st.markdown(st.session_state.video_summary)
            st.download_button(
                label="📥 Download Summary Report",
                data=st.session_state.video_summary,
                file_name=f"summary_{st.session_state.indexed_video_id}.md",
                mime="text/markdown"
            )
        st.markdown('</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### Interactive Transcript Q&A")
        st.caption("Ask specific questions about topics discussed in the video.")
        
        # Display Chat History
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                
        user_query = st.chat_input("Ask a question about this video...")
        if user_query:
            st.session_state.chat_history.append({"role": "user", "content": user_query})
            with st.chat_message("user"):
                st.markdown(user_query)
                
            with st.chat_message("assistant"):
                with st.spinner("Analyzing vector database..."):
                    try:
                        ans = st.session_state.rag_pipeline.ask_question(user_query)
                        st.markdown(ans)
                        st.session_state.chat_history.append({"role": "assistant", "content": ans})
                    except Exception as e:
                        st.error(f"Error answering question: {e}")
        st.markdown('</div>', unsafe_allow_html=True)
else:
    st.info("👆 Please paste a YouTube URL above and click **Index & Process Video** to unlock AI summarization and Q&A capabilities.")
