from langchain_text_splitters import RecursiveCharacterTextSplitter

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
                "page": doc.get("page"),
                "chunk_id": idx,
                "text": chunk_text,
            })

    return chunks