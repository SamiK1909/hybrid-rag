from chunking import load_text_files, chunk_documents
from bm25_retriever import BM25Retriever
from qdrant_retriever import QdrantRetriever


class HybridRetriever:
    def __init__(self, chunks: list[dict]):
        self.bm25 = BM25Retriever(chunks)
        self.qdrant = QdrantRetriever(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:

        bm25_results = self.bm25.search(query, top_k=top_k)
        qdrant_results = self.qdrant.search(query, top_k=top_k)

        combined = {}

        for result in bm25_results:
            key = (result["source"], result["chunk_id"])

            combined[key] = {
                "source": result["source"],
                "chunk_id": result["chunk_id"],
                "text": result["text"],
                "bm25_score": result["score"],
                "qdrant_score": 0.0,
            }

        for result in qdrant_results:
            key = (result["source"], result["chunk_id"])

            if key not in combined:
                combined[key] = {
                    "source": result["source"],
                    "chunk_id": result["chunk_id"],
                    "text": result["text"],
                    "bm25_score": 0.0,
                    "qdrant_score": result["score"],
                }
            else:
                combined[key]["qdrant_score"] = result["score"]

        final_results = []

        for item in combined.values():

            hybrid_score = (
                0.4 * item["bm25_score"]
                + 0.6 * item["qdrant_score"]
            )

            item["hybrid_score"] = hybrid_score

            final_results.append(item)

        final_results = sorted(
            final_results,
            key=lambda x: x["hybrid_score"],
            reverse=True,
        )

        return final_results[:top_k]


if __name__ == "__main__":
    docs = load_text_files()
    chunks = chunk_documents(docs)

    retriever = HybridRetriever(chunks)

    while True:
        query = input("\nHybrid query, or type 'exit': ")

        if query.lower() == "exit":
            break

        results = retriever.search(query)

        for result in results:
            print("=" * 80)
            print(
                f"Source: {result['source']} | "
                f"Chunk: {result['chunk_id']}"
            )

            print(
                f"BM25: {result['bm25_score']:.4f} | "
                f"Qdrant: {result['qdrant_score']:.4f} | "
                f"Hybrid: {result['hybrid_score']:.4f}"
            )

            print(result["text"])