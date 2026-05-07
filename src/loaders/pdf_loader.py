from pathlib import Path
import fitz  # PyMuPDF


def load_pdf_files(folder_path: str = "data/pdfs") -> list[dict]:
    documents = []

    for pdf_path in list(Path(folder_path).glob("*.pdf"))[:2]:
        doc = fitz.open(pdf_path)

        for page_index, page in enumerate(doc):
            text = page.get_text()

            if text.strip():
                documents.append({
                    "source": pdf_path.name,
                    "page": page_index + 1,
                    "text": text,
                })

    return documents


if __name__ == "__main__":
    docs = load_pdf_files()

    for doc in docs:
        print("=" * 80)
        print(f"Source: {doc['source']} | Page: {doc['page']}")
        print(doc["text"][:1000])