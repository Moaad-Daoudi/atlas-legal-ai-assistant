import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document
from legal_references import INSUFFICIENT_CONTEXT
from rag import LegalRAGPipeline


class AnswerCitationIntegrationTests(unittest.TestCase):
    def setUp(self):
        # Bypass initialization: no credentials, network calls or model downloads.
        self.pipeline = LegalRAGPipeline.__new__(LegalRAGPipeline)
        self.pipeline.documents = []
        self.pipeline.vector_store = Mock()
        self.pipeline.bm25_index = Mock()
        self.pipeline.groq_model = "test-model"
        self.pipeline.client = Mock()
        self.doc = Document(
            page_content="passage: This is the supporting legal provision for the answer.",
            metadata={"source": "law.pdf", "page": 8, "article": "12"},
        )
        self.pipeline._hybrid_search = Mock(return_value=[self.doc])
        self.pipeline._rerank = Mock(return_value=[self.doc])

    def complete(self, chunk_id, verdict=None, retry=None):
        payload = {"paragraphs": [{"text": "The legal rule applies.", "citations": [{
            "chunk_id": chunk_id,
            "quote": "This is the supporting legal provision for the answer.",
        }]}]}
        if verdict is None:
            verdict = {"approved": True}
        def response(content):
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=content)
            )])
        self.pipeline.client.chat.completions.create.side_effect = [
            response(json.dumps(payload)), response(json.dumps(verdict)),
            response(json.dumps(retry)),
        ]
        return self.pipeline.generate_answer("Question")

    def test_generation_formats_verified_metadata(self):
        with self.assertLogs("uvicorn.error.rag", level="INFO") as logs:
            self.assertEqual(self.complete("C1"),
                             "The legal rule applies. (Article 12, law.pdf, page 8)")
        self.assertIn("Answer outcome: draft_approved", logs.output[0])
        request = self.pipeline.client.chat.completions.create.call_args_list[0].kwargs
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertIn('"page": 8', request["messages"][0]["content"])
        self.assertEqual(self.pipeline.client.chat.completions.create.call_count, 2)

    def test_generation_never_returns_unverified_reference(self):
        self.assertEqual(self.complete("C88"), INSUFFICIENT_CONTEXT)
        self.assertEqual(self.pipeline.client.chat.completions.create.call_count, 2)

    def test_exact_quote_with_unsupported_claim_is_rejected_by_review(self):
        with self.assertLogs("uvicorn.error.rag", level="WARNING") as logs:
            self.assertEqual(self.complete("C1", {"approved": False}), INSUFFICIENT_CONTEXT)
        self.assertIn("Answer outcome: refused reason=no_correction", logs.output[0])
        request = self.pipeline.client.chat.completions.create.call_args_list[1].kwargs
        evidence = json.loads(request["messages"][1]["content"])
        self.assertEqual(evidence["question"], "Question")
        self.assertIn("CHUNK C1", evidence["context"])
        self.assertIn("The legal rule applies.", evidence["draft"])

    def test_review_requires_explicit_boolean_approval(self):
        for verdict in ({}, {"approved": "true"}, {"approved": 1}, []):
            self.assertEqual(self.complete("C1", verdict), INSUFFICIENT_CONTEXT)

    def test_hybrid_search_preserves_identical_text_on_different_pages(self):
        other = Document(page_content=self.doc.page_content,
                         metadata={"source": "law.pdf", "page": 9, "article": "13"})
        self.pipeline.documents = [self.doc, other]
        self.pipeline.vector_store.similarity_search.return_value = [self.doc, other]
        self.pipeline.bm25_index.get_top_n.return_value = [self.doc, other]
        docs = LegalRAGPipeline._hybrid_search(self.pipeline, "Question")
        self.assertEqual([d.metadata["page"] for d in docs], [8, 9])

    def test_reviewer_can_repair_rejected_draft(self):
        correction = {"paragraphs": [{"text": "Corrected rule.", "citations": [{
            "chunk_id": "C1", "quote": self.doc.page_content.removeprefix("passage: ")
        }]}]}
        with self.assertLogs("uvicorn.error.rag", level="INFO") as logs:
            result = self.complete("C1", {"approved": False, "corrected_answer": correction})
        self.assertEqual(result, "Corrected rule. (Article 12, law.pdf, page 8)")
        self.assertIn("Answer outcome: correction_validated", logs.output[0])

    def test_rejected_correction_logs_the_failed_citation(self):
        correction = {"paragraphs": [{"text": "Corrected rule.", "citations": [{
            "chunk_id": "C1", "quote": "This excerpt does not appear in the cited chunk."
        }]}]}
        with self.assertLogs("uvicorn.error.rag", level="WARNING") as logs:
            result = self.complete("C1", {"approved": False, "corrected_answer": correction}, correction)
        self.assertEqual(result, INSUFFICIENT_CONTEXT)
        self.assertIn("stage=correction paragraph=1 citation=1 reason=Quote not found", logs.output[0])
        self.assertIn("stage=correction_retry paragraph=1 citation=1 reason=Quote not found", logs.output[1])
        self.assertIn("reason=correction_validation_failed", logs.output[2])

    def test_correction_normalizes_verified_inline_article(self):
        citation = {"chunk_id": "C1", "quote": self.doc.page_content.removeprefix("passage: ")}
        correction = {"paragraphs": [{"text": "Selon l’article 12, la règle s’applique.", "citations": [citation]}]}
        result = self.complete("C1", {"approved": False, "corrected_answer": correction})
        self.assertEqual(result, "Selon l’article, la règle s’applique. (Article 12, law.pdf, page 8)")
        self.assertEqual(self.pipeline.client.chat.completions.create.call_count, 2)

    def test_correction_with_unverified_inline_article_is_retried(self):
        citation = {"chunk_id": "C1", "quote": self.doc.page_content.removeprefix("passage: ")}
        correction = {"paragraphs": [{"text": "Corrected rule per Article 99.", "citations": [citation]}]}
        retry = {"paragraphs": [{"text": "Corrected rule.", "citations": [citation]}]}
        result = self.complete("C1", {"approved": False, "corrected_answer": correction}, retry)
        self.assertEqual(result, "Corrected rule. (Article 12, law.pdf, page 8)")
        self.assertEqual(self.pipeline.client.chat.completions.create.call_count, 3)

    def test_groq_json_validation_error_retries_without_response_format(self):
        import httpx
        from groq import BadRequestError
        error = BadRequestError("Failed to validate JSON", response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.groq.com")),
            body={"code": "json_validate_failed"})
        self.pipeline.client.chat.completions.create.side_effect = [error, SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"approved": true}'))]
        )]
        result = self.pipeline._json_completion([], 500)
        self.assertTrue(json.loads(result)["approved"])
        self.assertNotIn("response_format",
            self.pipeline.client.chat.completions.create.call_args_list[1].kwargs)

    def test_repeated_invalid_json_returns_controlled_failure(self):
        self.pipeline.client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="not json"))])
        self.assertIsNone(self.pipeline._json_completion([], 500))
        self.assertEqual(self.pipeline.client.chat.completions.create.call_count, 2)


if __name__ == "__main__":
    unittest.main()
