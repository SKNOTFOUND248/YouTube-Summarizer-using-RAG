# -*- coding: utf-8 -*-
"""
YouTube Summarizer & RAG Pipeline using LangChain and Local Ollama Models.

Original file was located at Colab notebook.
Enhanced to support modular Object-Oriented architecture with local Ollama LLM & Embeddings.
"""

import os
import re
from typing import List, Dict, Any, Optional
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda


class YouTubeSummarizerRAG:
    """
    Modular RAG pipeline for YouTube video summarization and question answering
    using local Ollama models.
    """

    def __init__(
        self,
        llm_model: str = "qwen3:4b-instruct",
        embedding_model: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        temperature: float = 0.2
    ):
        """
        Initialize the local Ollama LLM and Embeddings.
        """
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.base_url = base_url
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.temperature = temperature

        # Initialize local embeddings and chat model via Ollama
        self.embeddings = OllamaEmbeddings(
            model=self.embedding_model,
            base_url=self.base_url
        )
        self.llm = ChatOllama(
            model=self.llm_model,
            base_url=self.base_url,
            temperature=self.temperature
        )
        
        self.vector_store: Optional[FAISS] = None
        self.retriever = None
        self.transcript_text: str = ""
        self.video_id: str = ""

    @staticmethod
    def extract_video_id(url_or_id: str) -> str:
        """
        Extract the 11-character YouTube video ID from a full URL or ID string.
        """
        url_or_id = url_or_id.strip()
        if len(url_or_id) == 11 and not "/" in url_or_id:
            return url_or_id
            
        patterns = [
            r'(?:https?:\/\/)?(?:www\.)?youtube\.com\/watch\?v=([a-zA-Z0-9_-]{11})',
            r'(?:https?:\/\/)?(?:www\.)?youtu\.be\/([a-zA-Z0-9_-]{11})',
            r'(?:https?:\/\/)?(?:www\.)?youtube\.com\/embed\/([a-zA-Z0-9_-]{11})'
        ]
        for pattern in patterns:
            match = re.search(pattern, url_or_id)
            if match:
                return match.group(1)
        return url_or_id

    def _extract_text_from_chunk(self, chunk: Any) -> str:
        """Helper to safely extract text from transcript snippet object or dict."""
        if hasattr(chunk, 'text'):
            return chunk.text
        elif isinstance(chunk, dict) and 'text' in chunk:
            return chunk['text']
        return str(chunk)

    def ingest_video(self, url_or_id: str, languages: List[str] = ["en", "en-US", "en-GB"]) -> str:
        """
        Step 1a - Indexing (Document Ingestion)
        Fetches the transcript of a YouTube video given its video_id or URL.
        Supports both v1.x (instance fetch) and v0.x (class method get_transcript) of youtube_transcript_api.
        """
        self.video_id = self.extract_video_id(url_or_id)
        api = YouTubeTranscriptApi()
        
        try:
            if hasattr(api, 'fetch'):
                transcript_list = api.fetch(self.video_id, languages=languages)
            elif hasattr(YouTubeTranscriptApi, 'get_transcript'):
                transcript_list = YouTubeTranscriptApi.get_transcript(self.video_id, languages=languages)
            else:
                raise AttributeError("YouTubeTranscriptApi has neither fetch nor get_transcript methods.")
                
            self.transcript_text = " ".join(self._extract_text_from_chunk(chunk) for chunk in transcript_list)
        except (TranscriptsDisabled, NoTranscriptFound, Exception) as primary_err:
            # Try listing all available transcripts and fetching the first one
            try:
                if hasattr(api, 'list'):
                    t_list = api.list(self.video_id)
                    for t in t_list:
                        fetched = t.fetch() if hasattr(t, 'fetch') else t.fetch_transcript()
                        self.transcript_text = " ".join(self._extract_text_from_chunk(chunk) for chunk in fetched)
                        break
                elif hasattr(YouTubeTranscriptApi, 'list_transcripts'):
                    t_list = YouTubeTranscriptApi.list_transcripts(self.video_id)
                    for t in t_list:
                        fetched = t.fetch()
                        self.transcript_text = " ".join(self._extract_text_from_chunk(chunk) for chunk in fetched)
                        break
                else:
                    raise primary_err
            except Exception as fallback_err:
                raise ValueError(f"Failed to fetch transcript for video ID {self.video_id}: {str(primary_err)}")

        if not self.transcript_text.strip():
            raise ValueError(f"Extracted transcript for video ID {self.video_id} is empty.")

        # Step 1b - Indexing (Text Splitting)
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )
        chunks = splitter.create_documents([self.transcript_text])

        # Step 1c & 1d - Indexing (Embedding Generation and Storing in Vector Store)
        self.vector_store = FAISS.from_documents(chunks, self.embeddings)
        
        # Step 2 - Retrieval setup
        self.retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        return f"Successfully indexed video {self.video_id} ({len(chunks)} text chunks created)."

    def format_docs(self, retrieved_docs) -> str:
        """Helper to format retrieved document chunks."""
        return "\n\n".join(doc.page_content for doc in retrieved_docs)

    def ask_question(self, question: str) -> str:
        """
        Step 3 & Step 4 - Augmentation and Generation
        Answers specific user questions based purely on the ingested video transcript.
        """
        if not self.retriever:
            raise RuntimeError("No video indexed yet. Please run ingest_video() first.")

        prompt = PromptTemplate(
            template="""
            You are a helpful YouTube assistant.
            Answer the user's question accurately using ONLY the provided transcript context below.
            If the answer cannot be found in the context, clearly state that the information is not mentioned in the video.

            Transcript Context:
            {context}

            User Question: {question}
            Answer:
            """,
            input_variables=['context', 'question']
        )

        parser = StrOutputParser()
        chain = (
            {"context": self.retriever | RunnableLambda(self.format_docs), "question": RunnablePassthrough()}
            | prompt
            | self.llm
            | parser
        )

        return chain.invoke(question)

    def generate_summary(self) -> str:
        """
        Building a Chain - Generates an executive structured summary of the entire video.
        Uses top representative chunks or full transcript if concise.
        """
        if not self.transcript_text:
            raise RuntimeError("No video transcript available. Please run ingest_video() first.")

        prompt = PromptTemplate(
            template="""
            You are an expert content analyst. Provide a comprehensive, well-structured summary of the following video transcript.
            Include:
            1. Executive Overview (2-3 sentences summarizing the core message)
            2. Key Takeaways (Bullet points of main insights or concepts discussed)
            3. Notable Quotes or Details (If applicable)

            Video Transcript Context:
            {context}

            Comprehensive Summary:
            """,
            input_variables=['context']
        )

        parser = StrOutputParser()
        chain = prompt | self.llm | parser

        # If transcript is very long, retrieve top 8 chunks summarizing various sections
        if len(self.transcript_text) > 12000 and self.retriever:
            retrieved_docs = self.vector_store.similarity_search("summary main points core topics conclusion", k=8)
            context = self.format_docs(retrieved_docs)
        else:
            context = self.transcript_text[:12000]

        return chain.invoke({"context": context})


if __name__ == "__main__":
    # Test execution when run as standalone module
    print("Testing YouTubeSummarizerRAG with local Ollama models...")
    rag = YouTubeSummarizerRAG()
    test_video_id = "Gfr50f6ZBvo"
    print(f"Ingesting video ID: {test_video_id}...")
    try:
        status = rag.ingest_video(test_video_id)
        print(status)
        print("\nTesting summary generation...")
        summary = rag.generate_summary()
        print("--- SUMMARY ---")
        print(summary)
    except Exception as e:
        print(f"Error during test execution: {e}")
