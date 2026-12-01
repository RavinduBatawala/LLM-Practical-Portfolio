
from pathlib import Path
import hashlib
import re

# pyrefly: ignore[missing-import]
from langchain_community.document_loaders import PyMuPDFLoader
# pyrefly: ignore[missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter
# pyrefly: ignore[missing-import]
from langchain_ollama import OllamaEmbeddings
# pyrefly: ignore[missing-import]
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = BASE_DIR / "chroma_db"
# Two collections are kept so the original (baseline) setup and the
# improved setup can be compared in evaluate.py
BASELINE_COLLECTION = "university_knowledge"           # original: plain chunks
COLLECTION = "university_knowledge_headers"            # improved: chunks with document headers

DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_vectorstore(collection=COLLECTION):
    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b"
    )

    return Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )


def document_title(filename):
    """'PUSL3205_Lab_Sheet_4.pdf' -> 'PUSL3205 Lab Sheet 4'"""
    return Path(filename).stem.replace("_", " ").strip()


def ingest_pdf(uploaded_file, collection=COLLECTION, add_headers=True):
    """Save and index a PDF uploaded through Streamlit.

    add_headers=True prepends the document title to every chunk
    ("contextual chunk headers"), so a chunk from Lab Sheet 4 can be
    found by a question that says "Lab 4" even if the chunk text itself
    never mentions it.
    """

    pdf_bytes = uploaded_file.getvalue()

    if not pdf_bytes.startswith(b"%PDF-"):
        raise ValueError("The uploaded file is not a valid PDF.")

    # Use a content hash to identify duplicate documents
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    # Clean the original filename
    filename = Path(uploaded_file.name).name
    filename = re.sub(r"[^a-zA-Z0-9._-]", "_", filename)

    # Unique filename avoids overwriting other PDFs
    saved_name = f"{file_hash[:12]}_{filename}"
    pdf_path = DATA_DIR / saved_name

    vectorstore = get_vectorstore(collection)

    # Check whether this exact PDF has already been indexed
    existing = vectorstore.get(
        where={"file_hash": file_hash},
        limit=1
    )

    if existing["ids"]:
        return f"Already indexed: {filename}"

    # Save PDF to data folder
    pdf_path.write_bytes(pdf_bytes)

    try:
        # Load PDF
        loader = PyMuPDFLoader(str(pdf_path))
        documents = loader.load()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = splitter.split_documents(documents)

        if not chunks:
            raise ValueError("No extractable text found in PDF.")

        # Attach source information to every chunk
        title = document_title(filename)
        for chunk in chunks:
            if add_headers:
                chunk.page_content = f"Document: {title}\n\n{chunk.page_content}"
            chunk.metadata["file_hash"] = file_hash
            chunk.metadata["filename"] = filename
            chunk.metadata["source"] = saved_name

        # Stable IDs prevent duplicate entries
        chunk_ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        vectorstore.add_documents(
            documents=chunks,
            ids=chunk_ids
        )

        return (
            f"Successfully indexed {filename} "
            f"({len(chunks)} chunks)"
        )

    except Exception:
        # Remove any partially indexed chunks
        partial = vectorstore.get(
            where={"file_hash": file_hash}
        )
        if partial["ids"]:
            vectorstore.delete(ids=partial["ids"])

        # Remove PDF if ingestion failed
        pdf_path.unlink(missing_ok=True)
        raise


def list_documents():
    """Return the PDFs stored in the data folder."""
    return sorted(DATA_DIR.glob("*.pdf"))
