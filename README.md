# ⚡ NexusAI YouTube Studio
### Autonomous AI Summarizer & Transcript Intelligence powered by Local Ollama

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58+-FF4B4B.svg)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.3+-121212.svg)](https://python.langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-000000.svg)](https://ollama.ai)
[![Docker](https://img.shields.io/badge/Docker-Enabled-2496ED.svg)](https://www.docker.com/)
[![CI/CD](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF.svg)](https://github.com/features/actions)

---

## 🌟 Overview

**NexusAI YouTube Studio** is a state-of-the-art Retrieval-Augmented Generation (RAG) web application designed to transform lengthy YouTube videos into structured executive summaries and unlock interactive transcript Q&A—**all running 100% locally and privately on your machine using Ollama**.

Say goodbye to expensive API keys and data leaks. By leveraging lightweight open-weight LLMs like `qwen3:4b-instruct` and high-performance embeddings like `nomic-embed-text` indexed inside a local FAISS vector store, NexusAI processes hours of video content in seconds.

---

## 📸 Application Showcase

Here is a look at the NexusAI YouTube Studio interface in action:

### 🖥️ Main Dashboard & Video Ingestion
Easily paste any YouTube URL or Video ID to fetch transcripts and generate high-dimensional vector embeddings on the fly.
![UI Overview](assets/ui_overview.png)

### ✨ Executive Summary Generation
Automatically synthesize comprehensive executive overviews, core themes, and key takeaways with one click.
![Executive Summary](assets/summary_generation.png)

### 💬 Interactive Transcript Chat Assistant
Ask specific questions against the indexed video transcript and get precise, grounded answers in real-time.
![Chat Assistant](assets/chat_assistant.png)

---

## 🚀 Key Features

- **🔒 100% Local & Private**: No OpenAI API keys required. Runs entirely on local hardware via [Ollama](https://ollama.ai).
- **📺 Dynamic Transcript Extraction**: Supports multi-language fallback and auto-generated captions with full backwards compatibility across all `youtube-transcript-api` versions.
- **⚡ Smart Vector Chunking**: Utilizes LangChain's `RecursiveCharacterTextSplitter` stored in a fast CPU-optimized `FAISS` vector database.
- **🎨 Premium Dark Mode UI**: Custom-styled Streamlit interface featuring glassmorphic cards (`backdrop-filter: blur(12px)`), vibrant gradient typography, and micro-animations.
- **🐳 Docker & CI/CD Ready**: Fully containerized with host bridge networking support and integrated GitHub Actions workflows for automated linting and build checks.

---

## 🏗️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit + Custom CSS | Premium responsive web dashboard |
| **RAG Framework** | LangChain & LangChain Ollama | Orchestrating chains, prompts, and retrievers |
| **Local LLM** | Ollama (`qwen3:4b-instruct`) | Text generation & summarization |
| **Embeddings** | Ollama (`nomic-embed-text`) | 768-dimensional text embedding vectors |
| **Vector Database** | FAISS (Facebook AI Similarity Search) | High-speed local similarity retrieval |
| **Containerization** | Docker & Docker Compose | Multi-platform reproducible environments |

---

## 🛠️ Getting Started

### Prerequisites
1. Install [Ollama](https://ollama.ai) on your system.
2. Pull the required models:
   ```bash
   ollama pull qwen3:4b-instruct
   ollama pull nomic-embed-text
   ```
3. Ensure the Ollama server is running on `http://localhost:11434`.

---

### Option 1: Running Locally via Python Virtual Environment

1. **Clone the repository and activate environment**:
   ```bash
   # On Windows PowerShell
   .\.venv\Scripts\activate
   ```

2. **Install dependencies** *(if not already installed)*:
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the web application**:
   ```bash
   streamlit run app.py
   ```
   Open your browser at `http://localhost:8501`.

---

### Option 2: Running via Docker Compose

1. **Build and launch the container**:
   ```bash
   docker compose up --build
   ```
   *Note: The `docker-compose.yml` is pre-configured with `extra_hosts: ["host.docker.internal:host-gateway"]` so the Docker container can communicate directly with your host machine's Ollama daemon.*

---

## ⚙️ Configuration

In the sidebar of the web interface, you can dynamically customize engine settings without restarting the application:
- **Ollama Base URL**: Default is `http://localhost:11434`.
- **LLM Model**: Switch between any local chat model (e.g., `qwen3:4b-instruct`, `llama3`, `mistral`).
- **Embedding Model**: Switch embedding engines (e.g., `nomic-embed-text`, `mxbai-embed-large`).
- **Chunk Size & Overlap**: Fine-tune text segmentation parameters for optimal RAG precision.

---

## 🧪 CI/CD Pipeline

This repository includes a pre-configured GitHub Actions pipeline inside `.github/workflows/ci_cd.yml` that automatically triggers on pushes and pull requests to:
1. Validate Python syntax and PEP8 compliance using `flake8`.
2. Verify core module initialization and dependency health.
3. Perform a dry-run build of the Docker container image.

---

## 📄 License
This project is open-source and available under the MIT License. Built with ❤️ for local AI enthusiasts.
