import re
from rank_bm25 import BM25Okapi
from nltk.corpus import stopwords
import nltk
from chunking import chunk_documents
from loaders.text_loader import load_text_files
from loaders.pdf_loader import load_pdf_files


try:
    STOP_WORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords")
    STOP_WORDS = set(stopwords.words("english"))


def tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"\b\w+\b", text)

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]

class BM25Retriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.tokenized_chunks = [tokenize(chunk["text"]) for chunk in chunks]
        self.index = BM25Okapi(self.tokenized_chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        tokenized_query = tokenize(query)
        scores = self.index.get_scores(tokenized_query)

        ranked_results = sorted(
            zip(self.chunks, scores),
            key=lambda item: item[1],
            reverse=True,
        )

        results = []

        for chunk, score in ranked_results[:top_k]:
            results.append({
                "source": chunk["source"],
                "page": chunk.get("page"),
                "chunk_id": chunk["chunk_id"],
                "score": float(score),
                "text": chunk["text"],
            })

        return results

if __name__ == "__main__":
    text_docs = load_text_files()
    pdf_docs = load_pdf_files()
    docs = text_docs + pdf_docs

    chunks = chunk_documents(docs)

    retriever = BM25Retriever(chunks)

    while True:
        query = input("\nSearch query, or type 'exit': ")

        if query.lower() == "exit":
            break

        results = retriever.search(query)

        for result in results:
            print("=" * 80)
            print(
                f"Source: {result['source']} | "
                f"Page: {result.get('page')} | "
                f"Chunk: {result['chunk_id']} | "
                f"Score: {result['score']:.4f}"
            )
            print(result["text"])