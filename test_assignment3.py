"""
SE3002 Assignment 3 - Python-only tests for the RAG PDF Chatbot.

Run from the project folder:
    python -m unittest -v test_assignment3

These tests use the real PDF-processing functions and mocked ChromaDB/Gemini
boundaries. They do NOT call the live Gemini API or test the Streamlit browser UI.
"""

import unittest
from unittest.mock import Mock, patch
import fitz

from zia_pdf_processing import (
    extract_pdf_pages,
    split_text,
    build_knowledge_base,
)
from hazza_rag import RAGAssistant


# ---------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------

def make_pdf(text="This is a sample PDF document for testing."):
    """Create a small real PDF in memory using PyMuPDF."""
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((72, 72), text)
    data = pdf.tobytes()
    pdf.close()
    return data


class FakeCollection:
    def __init__(self):
        self.added = None
        self.query_result = {
            "documents": [["Relevant PDF passage"]],
            "metadatas": [[{"page": 1}]],
            "distances": [[0.1]],
        }

    def add(self, **kwargs):
        self.added = kwargs

    def query(self, **kwargs):
        self.last_query = kwargs
        return self.query_result


class FakeDatabase:
    def __init__(self):
        self.collection = FakeCollection()

    def create_collection(self, name):
        self.collection_name = name
        return self.collection


# ---------------------------------------------------------------------
# Task 1 and Task 2 - Black-box and white-box tests for split_text()
# ---------------------------------------------------------------------

class TestSplitText(unittest.TestCase):

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(split_text(""), [])

    def test_text_shorter_than_chunk_size(self):
        self.assertEqual(split_text("hello world", 1200, 150), ["hello world"])

    def test_boundary_1199_characters(self):
        text = "a" * 1199
        chunks = split_text(text, 1200, 150)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 1199)

    def test_boundary_1200_characters(self):
        chunks = split_text('a' * 1200)
        self.assertEqual(len(chunks), 2)
    def test_boundary_1201_characters_creates_overlap(self):
        text = "a" * 1201
        chunks = split_text(text, 1200, 150)
        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 1200)
        self.assertEqual(len(chunks[1]), 151)

    def test_chunks_use_requested_overlap(self):
        text = "0123456789" * 3
        chunks = split_text(text, chunk_size=12, overlap=3)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0][-3:], chunks[1][:3])

    def test_whitespace_is_normalized(self):
        self.assertEqual(split_text("hello\n   world\tagain"), ["hello world again"])

    def test_zero_chunk_size_is_rejected(self):
        with self.assertRaises(ValueError):
            split_text("abc", chunk_size=0, overlap=0)

    def test_negative_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            split_text("abc", chunk_size=3, overlap=-1)

    def test_overlap_equal_to_chunk_size_is_rejected(self):
        with self.assertRaises(ValueError):
            split_text("abc", chunk_size=3, overlap=3)


# ---------------------------------------------------------------------
# PDF extraction tests
# ---------------------------------------------------------------------

class TestPDFExtraction(unittest.TestCase):

    def test_empty_pdf_bytes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "uploaded PDF is empty"):
            extract_pdf_pages(b"")

    def test_valid_pdf_text_is_extracted(self):
        pages = extract_pdf_pages(make_pdf("RAG extracts text from PDF."))
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0][0], 1)
        self.assertIn("RAG extracts text", pages[0][1])

    def test_page_numbers_are_one_based(self):
        pdf = fitz.open()
        pdf.new_page()
        page = pdf.new_page()
        page.insert_text((72, 72), "Text on second page")
        data = pdf.tobytes()
        pdf.close()

        pages = extract_pdf_pages(data)
        self.assertEqual(pages[0][0], 2)

    def test_corrupted_pdf_is_rejected(self):
        with self.assertRaises(Exception):
            extract_pdf_pages(b"this is not a real PDF")


# ---------------------------------------------------------------------
# Knowledge-base tests (ChromaDB is mocked; PDF extraction is real)
# ---------------------------------------------------------------------

class TestKnowledgeBase(unittest.TestCase):

    @patch("zia_pdf_processing.chromadb.Client")
    def test_valid_pdf_is_added_to_chromadb(self, client_mock):
        database = FakeDatabase()
        client_mock.return_value = database
        embed = Mock(return_value=[0.1, 0.2, 0.3])

        collection, count = build_knowledge_base(make_pdf("Knowledge base test."), embed)

        self.assertIs(collection, database.collection)
        self.assertGreaterEqual(count, 1)
        self.assertIsNotNone(database.collection.added)
        self.assertEqual(len(database.collection.added["ids"]), count)

    @patch("zia_pdf_processing.chromadb.Client")
    def test_image_only_or_no_text_pdf_is_rejected(self, client_mock):
        pdf = fitz.open()
        pdf.new_page()  # blank page has no selectable text
        data = pdf.tobytes()
        pdf.close()

        with self.assertRaisesRegex(ValueError, "No selectable text"):
            build_knowledge_base(data, Mock())

        client_mock.assert_not_called()

    @patch("zia_pdf_processing.chromadb.Client")
    def test_embedding_function_is_called_for_document_chunks(self, client_mock):
        database = FakeDatabase()
        client_mock.return_value = database
        embed = Mock(return_value=[0.4, 0.5])

        build_knowledge_base(make_pdf("Embedding call verification."), embed)

        self.assertGreaterEqual(embed.call_count, 1)
        self.assertEqual(embed.call_args.args[1], "RETRIEVAL_DOCUMENT")


# ---------------------------------------------------------------------
# RAGAssistant tests (Gemini client is mocked; no live API call)
# ---------------------------------------------------------------------

class TestRAGAssistant(unittest.TestCase):

    def make_assistant(self):
        assistant = RAGAssistant.__new__(RAGAssistant)
        assistant.chat_model = 'gemini-test-model'
        assistant.embedding_model = 'embedding-test-model'
        assistant.max_attempts = 3
        assistant.client = Mock()
        return assistant
    def test_retrieve_context_without_collection_is_rejected(self):
        assistant = self.make_assistant()
        with self.assertRaisesRegex(ValueError, "Upload and process a PDF"):
            assistant.retrieve_context(None, "What is this PDF about?")

    def test_retrieve_context_returns_page_and_document(self):
        assistant = self.make_assistant()
        assistant.embed_text = Mock(return_value=[0.1, 0.2])
        collection = FakeCollection()

        context = assistant.retrieve_context(collection, "What is RAG?")

        self.assertIn("[PDF page 1]", context)
        self.assertIn("Relevant PDF passage", context)

    def test_retrieve_context_calls_embedding_with_query_task(self):
        assistant = self.make_assistant()
        assistant.embed_text = Mock(return_value=[0.1, 0.2])
        collection = FakeCollection()

        assistant.retrieve_context(collection, "question")

        assistant.embed_text.assert_called_once_with("question", "RETRIEVAL_QUERY")

    def test_embed_text_returns_embedding_values(self):
        assistant = self.make_assistant()
        embedding = Mock()
        embedding.values = [0.11, 0.22]
        response = Mock()
        response.embeddings = [embedding]
        assistant.client.models.embed_content.return_value = response

        values = assistant.embed_text("test text", "RETRIEVAL_QUERY")

        self.assertEqual(values, [0.11, 0.22])

    def test_embed_text_rejects_empty_embedding_response(self):
        assistant = self.make_assistant()
        response = Mock()
        response.embeddings = []
        assistant.client.models.embed_content.return_value = response

        with self.assertRaisesRegex(RuntimeError, "no embedding"):
            assistant.embed_text("test text", "RETRIEVAL_QUERY")

    def test_answer_question_uses_requested_language_and_context(self):
        assistant = self.make_assistant()
        assistant.retrieve_context = Mock(return_value="PDF says testing checks quality.")
        response = Mock()
        response.text = "Testing checks software quality."
        assistant.client.models.generate_content.return_value = response

        answer = assistant.answer_question(
            FakeCollection(), "What does testing check?", "English"
        )

        self.assertEqual(answer, "Testing checks software quality.")
        prompt = assistant.client.models.generate_content.call_args.kwargs["contents"]
        self.assertIn("Respond in English", prompt)
        self.assertIn("PDF says testing checks quality", prompt)

    def test_answer_question_uses_fallback_for_empty_model_answer(self):
        assistant = self.make_assistant()
        assistant.retrieve_context = Mock(return_value="Some PDF context")
        response = Mock()
        response.text = ""
        assistant.client.models.generate_content.return_value = response

        answer = assistant.answer_question(FakeCollection(), "question")

        self.assertEqual(answer, "Sorry, I could not generate an answer.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
