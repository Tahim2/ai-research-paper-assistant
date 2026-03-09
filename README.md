# AI Research Paper Assistant

An advanced RAG-based research assistant that lets users upload research papers in PDF format, ask grounded questions, generate decision-oriented summaries, extract practical insights, and compare papers through an interactive Streamlit app.

## Live Demo
[Try the live app](https://ai-research-paper-assistant-102.streamlit.app/)

## Overview
AI Research Paper Assistant is designed to make research papers more accessible and useful for real-world users such as students, researchers, clinicians, and product teams.

Instead of only returning generic summaries, the app focuses on:
- grounded question answering from uploaded papers
- practical summaries for different audiences
- contribution and limitation analysis
- paper-to-paper comparison for decision-making

## Key Features
- Upload one or multiple research papers in PDF format
- Ask questions grounded in uploaded paper content
- Generate structured summaries
- Extract key contributions, methodology, and limitations
- Compare two papers side by side
- Audience-aware outputs for:
  - General users
  - Students
  - Researchers
  - Clinicians
  - Business/Product users
- Built with a modular RAG pipeline for maintainability and scalability

## Tech Stack
- **Frontend:** Streamlit
- **LLM:** Groq
- **Embeddings:** Sentence Transformers
- **Vector Store:** FAISS
- **PDF Parsing:** PyPDF
- **Language:** Python

## Project Structure
```bash
ai-research-paper-assistant/
│
├── app.py
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
├── data/
├── vectorstore/
│
└── src/
    ├── __init__.py
    ├── utils.py
    ├── loader.py
    ├── chunker.py
    ├── embeddings.py
    ├── vectorstore.py
    ├── retriever.py
    ├── llm_client.py
    ├── summarizer.py
    ├── paper_analyzer.py
    └── rag_pipeline.py
