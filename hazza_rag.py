"""Hazza — Gemini configuration, embeddings, retrieval, and answer generation."""

from __future__ import annotations

import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


class RAGAssistant:
    """Handles Gemini embeddings and PDF-grounded question answering."""

    def __init__(self):
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("QWEN8B_API_KEY")

        if not api_key or api_key == "PASTE_YOUR_API_KEY_HERE":
            raise RuntimeError(
                "Google API key missing. Add GOOGLE_API_KEY to your .env file."
            )

        self.client = genai.Client(api_key=api_key)

        self.chat_model = os.getenv("GOOGLE_MODEL", "gemini-2.5-flash")
        self.embedding_model = os.getenv(
            "GOOGLE_EMBEDDING_MODEL", "gemini-embedding-001"
        )

        self.max_attempts = 3

    def _call_with_retry(self, function, *args, **kwargs):
        """Retry temporary Gemini service errors with increasing delays."""

        for attempt in range(self.max_attempts):
            try:
                return function(*args, **kwargs)

            except Exception as error:
                status = getattr(error, "code", None)

                if callable(status):
                    status = status()

                message = str(error).lower()

                temporary = (
                    status in (429, 500, 502, 503, 504)
                    or any(
                        word in message
                        for word in (
                            "503",
                            "429",
                            "unavailable",
                            "high demand",
                            "overloaded",
                            "rate limit",
                            "deadline exceeded",
                            "timed out",
                        )
                    )
                )

                if not temporary or attempt == self.max_attempts - 1:
                    raise

                delay = 2 ** (attempt + 1)
                print(
                    f"Temporary Gemini error. "
                    f"Retrying in {delay} seconds "
                    f"({attempt + 1}/{self.max_attempts - 1})..."
                )
                time.sleep(delay)

    def embed_text(self, text: str, task_type: str) -> list[float]:
        """Convert document text or a query into a Gemini embedding."""

        result = self._call_with_retry(
            self.client.models.embed_content,
            model=self.embedding_model,
            contents=text,
            config=types.EmbedContentConfig(task_type=task_type),
        )

        if not result.embeddings:
            raise RuntimeError("Gemini returned no embedding.")

        return result.embeddings[0].values

    def retrieve_context(self, collection, question: str, top_k: int = 4):
        """Retrieve relevant PDF chunks and their page metadata."""

        if collection is None:
            raise ValueError("Upload and process a PDF before asking a question.")

        query_vector = self.embed_text(question, "RETRIEVAL_QUERY")

        results = collection.query(
            query_embeddings=[query_vector],
            n_results=max(1, top_k),
            include=["documents", "metadatas", "distances"],
        )

        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]

        context = []

        for document, metadata in zip(documents, metadatas):
            page = metadata.get("page", "?") if metadata else "?"
            context.append(f"[PDF page {page}]\n{document}")

        return "\n\n".join(context)

    def answer_question(
        self, collection, question: str, language: str = "English"
    ):
        """Generate an answer using retrieved PDF context only."""

        context = self.retrieve_context(collection, question)

        if not context:
            context = "No relevant text was found in the PDF."

        prompt = f"""You are a helpful PDF question-answering assistant.

Answer using only the PDF context below.
If the answer is not present, clearly say that the PDF does not provide it.
Do not invent facts.

Respond in {language}.

PDF CONTEXT:
{context}

QUESTION:
{question}
"""

        response = self._call_with_retry(
            self.client.models.generate_content,
            model=self.chat_model,
            contents=prompt,
        )

        answer = (response.text or "").strip()

        return answer or "Sorry, I could not generate an answer."


if __name__ == "__main__":
    print("Hazza RAG module self-test")

    try:
        assistant = RAGAssistant()

        vector = assistant.embed_text(
            "RAG retrieves relevant document passages.",
            "RETRIEVAL_QUERY",
        )

        print(
            f"Gemini connection successful; "
            f"embedding dimensions: {len(vector)}"
        )

    except Exception as error:
        print(f"Configuration/API test could not complete: {error}")
        print("Check your .env settings, API access, and internet connection.")
