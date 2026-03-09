from pathlib import Path
from typing import List, Dict, Any

from pypdf import PdfReader

from src.utils import ensure_dir, sanitize_filename


def save_uploaded_files(uploaded_files, data_dir: str = "data") -> List[str]:
    ensure_dir(data_dir)
    saved_paths = []

    for uploaded_file in uploaded_files:
        safe_name = sanitize_filename(uploaded_file.name)
        file_path = Path(data_dir) / safe_name

        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        saved_paths.append(str(file_path))

    return saved_paths


def load_pdf(pdf_path: str) -> List[Dict[str, Any]]:
    pdf_path = Path(pdf_path)
    reader = PdfReader(str(pdf_path))

    pages = []
    title = pdf_path.stem

    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""

        text = " ".join(text.split())
        if not text.strip():
            continue

        pages.append(
            {
                "content": text,
                "metadata": {
                    "source": pdf_path.name,
                    "paper_id": title,
                    "title": title,
                    "page": page_num,
                },
            }
        )

    return pages


def load_all_pdfs(data_dir: str = "data") -> tuple[list[dict], list[str]]:
    data_path = Path(data_dir)
    if not data_path.exists():
        return [], []

    pdf_files = sorted(data_path.glob("*.pdf"))
    all_pages = []

    for pdf_file in pdf_files:
        all_pages.extend(load_pdf(str(pdf_file)))

    return all_pages, [str(path) for path in pdf_files]