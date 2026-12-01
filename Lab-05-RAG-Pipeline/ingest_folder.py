"""
Index every PDF in the docs/ folder into the ChromaDB knowledge base.

Usage (from the Lab-05-RAG-Pipeline folder, with Ollama running):
    python ingest_folder.py

Re-running is safe: PDFs that are already indexed are skipped
(ingest_pdf() checks each file's SHA-256 hash).
"""
from pathlib import Path

from ingest import ingest_pdf, get_vectorstore, BASELINE_COLLECTION, COLLECTION

DOCS_DIR = Path(__file__).resolve().parent / "docs"


class LocalPDF:
    """Gives a file on disk the same interface as a Streamlit upload
    (.name and .getvalue()), so ingest_pdf() can be reused unchanged."""

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name

    def getvalue(self):
        return self.path.read_bytes()


def main():
    pdfs = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {DOCS_DIR}")
        return

    print(f"Found {len(pdfs)} PDF(s) in {DOCS_DIR}")

    # Index into both collections: baseline (plain chunks) and improved (with headers)
    for collection, headers in [(BASELINE_COLLECTION, False), (COLLECTION, True)]:
        print(f"\nCollection '{collection}' (document headers: {headers})")
        for pdf in pdfs:
            try:
                print(" -", ingest_pdf(LocalPDF(pdf), collection=collection, add_headers=headers))
            except Exception as e:
                print(f" - FAILED: {pdf.name} -> {e}")
        total = len(get_vectorstore(collection).get()["ids"])
        print(f"Total chunks: {total}")


if __name__ == "__main__":
    main()
