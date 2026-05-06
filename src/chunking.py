from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_text_files(folder_path: str = "data/txt") -> list[dict]:
    documents = []

    for file_path in Path(folder_path).glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        documents.append({
            "source": file_path.name,
            "text": text,
        })

    return documents


def normalize_text(text: str) -> str:
    return text.replace("\n\n", " ").replace("\n", " ").strip()


def chunk_documents(documents: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=20,
        separators=["\n\n", "\n", " ", ""],
        strip_whitespace=True,
    )

    chunks = []

    for doc in documents:
        clean_text = normalize_text(doc["text"])
        split_texts = splitter.split_text(clean_text)

        for idx, chunk_text in enumerate(split_texts):
            chunks.append({
                "source": doc["source"],
                "chunk_id": idx,
                "text": chunk_text,
            })

    return chunks


if __name__ == "__main__":
    docs = load_text_files()
    chunks = chunk_documents(docs)

    for chunk in chunks:
        print("=" * 50)
        print(f"Source: {chunk['source']} | Chunk: {chunk['chunk_id']}")
        print(chunk["text"])