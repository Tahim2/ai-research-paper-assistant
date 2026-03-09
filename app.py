import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.loader import load_pdf, save_uploaded_files
from src.llm_client import GroqLLM
from src.paper_analyzer import PaperAnalyzer
from src.rag_pipeline import ResearchPaperAssistant
from src.retriever import Retriever
from src.summarizer import PaperSummarizer
from src.utils import get_documents_for_paper, get_paper_names
from src.vectorstore import FaissVectorStore

load_dotenv()

st.set_page_config(page_title="AI Research Paper Assistant", layout="wide")
st.title("AI Research Paper Assistant")
st.caption(
    "Upload multiple research papers, ask grounded questions, generate practical summaries, and compare papers for real-world decision-making."
)

AUDIENCE_OPTIONS = [
    "General",
    "Student",
    "Researcher",
    "Clinician",
    "Business/Product",
]

ANSWER_MODES = [
    "Concise Answer",
    "Practical Answer",
    "Critical Review",
]

SUMMARY_TYPES = [
    "Executive Summary",
    "Technical Summary",
    "Decision Brief",
]


@st.cache_resource
def get_embedder() -> EmbeddingModel:
    return EmbeddingModel(model_name="sentence-transformers/all-MiniLM-L6-v2")


def initialize_objects_from_store() -> None:
    index_path = Path("vectorstore/index.faiss")
    docs_path = Path("vectorstore/documents.pkl")

    if not index_path.exists() or not docs_path.exists():
        return

    if st.session_state.get("assistant") is not None:
        return

    try:
        embedder = get_embedder()
        store = FaissVectorStore("vectorstore")
        store.load()

        llm = GroqLLM()
        retriever = Retriever(store, embedder)
        assistant = ResearchPaperAssistant(retriever, llm)
        summarizer = PaperSummarizer(llm)
        analyzer = PaperAnalyzer(llm)

        st.session_state.store = store
        st.session_state.embedder = embedder
        st.session_state.llm = llm
        st.session_state.retriever = retriever
        st.session_state.assistant = assistant
        st.session_state.summarizer = summarizer
        st.session_state.analyzer = analyzer
        st.session_state.documents = store.documents
    except Exception:
        pass


def build_pipeline(uploaded_files, chunk_size: int, chunk_overlap: int) -> None:
    saved_paths = save_uploaded_files(uploaded_files, data_dir="data")

    page_docs = []
    for pdf_path in saved_paths:
        page_docs.extend(load_pdf(pdf_path))

    if not page_docs:
        raise ValueError("No readable text was found in the uploaded PDFs.")

    chunks = chunk_documents(
        page_docs,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    if not chunks:
        raise ValueError("No chunks were created from the uploaded PDFs.")

    embedder = get_embedder()
    embeddings = embedder.encode([doc["content"] for doc in chunks])

    store = FaissVectorStore("vectorstore")
    store.build(chunks, embeddings)
    store.save()

    llm = GroqLLM()
    retriever = Retriever(store, embedder)
    assistant = ResearchPaperAssistant(retriever, llm)
    summarizer = PaperSummarizer(llm)
    analyzer = PaperAnalyzer(llm)

    st.session_state.store = store
    st.session_state.embedder = embedder
    st.session_state.llm = llm
    st.session_state.retriever = retriever
    st.session_state.assistant = assistant
    st.session_state.summarizer = summarizer
    st.session_state.analyzer = analyzer
    st.session_state.documents = chunks
    st.session_state.last_processed = [os.path.basename(path) for path in saved_paths]


initialize_objects_from_store()

st.markdown("## Upload and Process Papers")
upload_col, help_col = st.columns([2, 1], gap="large")

with upload_col:
    uploaded_files = st.file_uploader(
        "Upload research papers (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more research papers. The app will extract text, chunk it, embed it, and build a FAISS index.",
    )

    slider_col1, slider_col2 = st.columns(2)
    with slider_col1:
        chunk_size = st.slider("Chunk size", 500, 2000, 1000, 100)
    with slider_col2:
        chunk_overlap = st.slider("Chunk overlap", 50, 500, 200, 50)

    if st.button("Process PDFs", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            with st.spinner("Processing papers and building the vector index..."):
                try:
                    build_pipeline(uploaded_files, chunk_size, chunk_overlap)
                    st.success("PDFs processed successfully.")
                except Exception as e:
                    st.error(f"Processing failed: {e}")

with help_col:
    st.markdown("### Why this is more useful")
    st.markdown(
        """
- Ask **grounded questions** across papers  
- Generate **executive summaries** and **technical summaries**  
- Extract **limitations, deployment risks, and use cases**  
- Compare papers for **real-world adoption decisions**
"""
    )

if st.session_state.get("llm") is None:
    st.info("Add your `GROQ_API_KEY` to `.env` to enable grounded answers, summaries, and analysis.")
elif not st.session_state["llm"].is_available():
    st.warning("`GROQ_API_KEY` not found. Retrieval works, but LLM-based generation needs the API key.")

documents = st.session_state.get("documents", [])
paper_names = get_paper_names(documents)

if documents:
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("Indexed Chunks", len(documents))
    metric_col2.metric("Papers", len(paper_names))
    metric_col3.metric("LLM Ready", "Yes" if st.session_state["llm"].is_available() else "No")

    if st.session_state.get("last_processed"):
        st.caption("Last processed: " + ", ".join(st.session_state["last_processed"]))
else:
    st.info("Upload and process PDFs to start using the assistant.")
    st.stop()

tab1, tab2, tab3 = st.tabs(["Ask Questions", "Summaries & Insights", "Compare Papers"])

with tab1:
    st.subheader("Ask questions across one paper or all papers")

    available_filters = ["All papers"] + paper_names

    with st.form("qa_form"):
        query = st.text_input("Ask a question")
        qa_col1, qa_col2, qa_col3 = st.columns(3)
        with qa_col1:
            selected_paper = st.selectbox("Paper scope", available_filters)
        with qa_col2:
            audience = st.selectbox("Audience", AUDIENCE_OPTIONS)
        with qa_col3:
            answer_mode = st.selectbox("Answer style", ANSWER_MODES)

        submitted = st.form_submit_button("Generate Answer")

    if submitted:
        if not query.strip():
            st.warning("Please enter a question.")
        else:
            filter_paper = None if selected_paper == "All papers" else selected_paper

            with st.spinner("Searching papers and generating a grounded answer..."):
                result = st.session_state["assistant"].ask(
                    query=query,
                    top_k=5,
                    score_threshold=0.20,
                    filter_paper=filter_paper,
                    audience=audience,
                    answer_mode=answer_mode,
                )

            st.markdown("### Answer")
            st.markdown(result["answer"])
            st.caption(f"Confidence score: {result['confidence']}")

            if result["sources"]:
                st.markdown("### Supporting Evidence")
                for i, source in enumerate(result["sources"], start=1):
                    with st.expander(
                        f"{i}. {source['source']} | page {source['page']} | score {source['score']:.3f}"
                    ):
                        st.write(source["preview"])

with tab2:
    st.subheader("Generate summaries and practical insights")

    if not paper_names:
        st.info("No papers indexed yet.")
    else:
        selected_summary_paper = st.selectbox("Choose a paper", paper_names, key="summary_paper")

        control_col1, control_col2 = st.columns(2)
        with control_col1:
            summary_audience = st.selectbox("Audience", AUDIENCE_OPTIONS, key="summary_audience")
        with control_col2:
            summary_type = st.selectbox("Summary type", SUMMARY_TYPES, key="summary_type")

        paper_docs = get_documents_for_paper(documents, selected_summary_paper)

        btn_col1, btn_col2 = st.columns(2)

        with btn_col1:
            if st.button("Generate Summary", use_container_width=True):
                if not st.session_state["llm"].is_available():
                    st.error("Please set `GROQ_API_KEY` in your `.env` file first.")
                else:
                    with st.spinner("Generating summary..."):
                        summary = st.session_state["summarizer"].summarize(
                            paper_name=selected_summary_paper,
                            paper_docs=paper_docs,
                            audience=summary_audience,
                            summary_type=summary_type,
                        )
                    st.markdown(summary)

        with btn_col2:
            if st.button("Analyze Practical Value", use_container_width=True):
                if not st.session_state["llm"].is_available():
                    st.error("Please set `GROQ_API_KEY` in your `.env` file first.")
                else:
                    with st.spinner("Generating practical analysis..."):
                        analysis = st.session_state["analyzer"].analyze(
                            paper_name=selected_summary_paper,
                            paper_docs=paper_docs,
                            audience=summary_audience,
                        )
                    st.markdown(analysis)

with tab3:
    st.subheader("Compare papers for decision-making")

    if len(paper_names) < 2:
        st.info("Upload at least two papers to compare.")
    else:
        compare_col1, compare_col2, compare_col3 = st.columns(3)
        with compare_col1:
            paper_a = st.selectbox("Paper A", paper_names, key="paper_a")
        with compare_col2:
            default_index = 1 if len(paper_names) > 1 else 0
            paper_b = st.selectbox("Paper B", paper_names, index=default_index, key="paper_b")
        with compare_col3:
            compare_audience = st.selectbox("Audience", AUDIENCE_OPTIONS, key="compare_audience")

        if st.button("Compare Papers", use_container_width=True):
            if paper_a == paper_b:
                st.warning("Please choose two different papers.")
            elif not st.session_state["llm"].is_available():
                st.error("Please set `GROQ_API_KEY` in your `.env` file first.")
            else:
                docs_a = get_documents_for_paper(documents, paper_a)
                docs_b = get_documents_for_paper(documents, paper_b)

                with st.spinner("Comparing papers..."):
                    comparison = st.session_state["summarizer"].compare_papers(
                        paper_a_name=paper_a,
                        paper_a_docs=docs_a,
                        paper_b_name=paper_b,
                        paper_b_docs=docs_b,
                        audience=compare_audience,
                    )
                st.markdown(comparison)