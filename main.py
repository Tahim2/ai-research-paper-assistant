from dotenv import load_dotenv

from src.chunker import chunk_documents
from src.embeddings import EmbeddingModel
from src.loader import load_all_pdfs
from src.vectorstore import FaissVectorStore

load_dotenv()


def main() -> None:
    page_docs, pdf_paths = load_all_pdfs("data")

    if not pdf_paths:
        print("No PDFs found in the data/ folder.")
        print("Put your PDF files inside data/ and run again.")
        return

    chunks = chunk_documents(page_docs, chunk_size=1000, chunk_overlap=200)

    if not chunks:
        print("No chunks were created. Make sure your PDFs contain extractable text.")
        return

    embedder = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
    embeddings = embedder.encode([doc["content"] for doc in chunks])

    store = FaissVectorStore("vectorstore")
    store.build(chunks, embeddings)
    store.save()

    print(f"Indexed {len(pdf_paths)} PDFs into {len(chunks)} chunks.")
    print("FAISS index saved to vectorstore/")


if __name__ == "__main__":
    main()