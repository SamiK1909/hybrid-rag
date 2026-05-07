from dotenv import load_dotenv
from openai import OpenAI

from chunking import load_text_files, chunk_documents
from hybrid_retriever import HybridRetriever


load_dotenv()


def build_context(results: list[dict]) -> str:
    context_blocks = []

    for result in results:
        block = (
            f"Source: {result['source']} | Chunk: {result['chunk_id']}\n"
            f"{result['text']}"
        )
        context_blocks.append(block)

    return "\n\n---\n\n".join(context_blocks)


def build_prompt(query: str, context: str) -> str:
    return f"""
You are a grounded RAG assistant.

Answer the user's question using ONLY the provided context.

If the answer is not present in the context, say:
"I don't know based on the provided context."

Cite sources using this format:
[source: filename, chunk: chunk_id]

Context:
{context}

Question:
{query}

Answer:
""".strip()


class RAGPipeline:
    def __init__(self):
        docs = load_text_files()
        chunks = chunk_documents(docs)
        self.retriever = HybridRetriever(chunks)
        self.client = OpenAI()

    def answer(self, query: str) -> str:
        retrieved_chunks = self.retriever.search(query, top_k=3)

        if not retrieved_chunks:
            return "I don't know based on the provided context."

        context = build_context(retrieved_chunks)
        prompt = build_prompt(query, context)

        response = self.client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0,
        )

        return response.choices[0].message.content


if __name__ == "__main__":
    rag = RAGPipeline()

    while True:
        query = input("\nAsk a question, or type 'exit': ")

        if query.lower() == "exit":
            break

        answer = rag.answer(query)
        print("\nANSWER:")
        print(answer)