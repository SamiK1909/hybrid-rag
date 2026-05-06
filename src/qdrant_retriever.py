from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer

from chunking import load_text_files, chunk_documents


class QdrantRetriever:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.client = QdrantClient(":memory:")
        self.collection_name = "documents"

        self._create_collection()
        self._index_chunks()

    def _create_collection(self):
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=384,
                distance=Distance.COSINE,
            ),
        )

    def _index_chunks(self):
        texts = [chunk["text"] for chunk in self.chunks]
        embeddings = self.model.encode(texts)

        points = []

        for idx, (chunk, embedding) in enumerate(zip(self.chunks, embeddings)):
            points.append(
                PointStruct(
                    id=idx,
                    vector=embedding.tolist(),
                    payload={
                        "source": chunk["source"],
                        "chunk_id": chunk["chunk_id"],
                        "text": chunk["text"],
                    },
                )
            )

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_embedding = self.model.encode(query)

        results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_embedding.tolist(),
            limit=top_k,
        ).points

        return [
            {
                "source": hit.payload["source"],
                "chunk_id": hit.payload["chunk_id"],
                "score": float(hit.score),
                "text": hit.payload["text"],
            }
            for hit in results
        ]

if __name__ == "__main__":
    docs = load_text_files()
    chunks = chunk_documents(docs)

    retriever = QdrantRetriever(chunks)

    while True:
        query = input("\nSemantic search query, or type 'exit': ")

        if query.lower() == "exit":
            break

        results = retriever.search(query)

        for result in results:
            print("=" * 80)
            print(
                f"Source: {result['source']} | "
                f"Chunk: {result['chunk_id']} | "
                f"Score: {result['score']:.4f}"
            )
            print(result["text"])