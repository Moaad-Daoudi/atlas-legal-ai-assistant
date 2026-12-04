import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from langchain_core.documents import Document
from legal_references import (
    INSUFFICIENT_CONTEXT, build_context, expand_legal_context, render_verified_answer, split_preserving_articles,
)


def page(text, number):
    return Document(page_content=text, metadata={"page": number})


class ChunkProvenanceTests(unittest.TestCase):
    def test_chiqaq_provisions_in_project_pdf_keep_their_actual_identity(self):
        from pypdf import PdfReader
        source = Path(__file__).resolve().parents[2] / "data/pdfs/code de la famille.pdf"
        reader = PdfReader(source)
        chunks = split_preserving_articles([
            page(reader.pages[i].extract_text() or "", i) for i in range(38, 41)
        ], source.name)
        article_94 = [doc for doc in chunks if doc.metadata["article"] == "94"]
        self.assertEqual([doc.metadata["page"] for doc in article_94], [39, 40])
        self.assertIn("les deux époux ou l'un d'eux", article_94[0].page_content)
        article_98 = [doc for doc in chunks if doc.metadata["article"] == "98"]
        self.assertNotIn("procédure", " ".join(doc.page_content for doc in article_98))
        article_100 = [doc for doc in chunks if doc.metadata["article"] == "100"]
        self.assertEqual(article_100[0].metadata["page"], 41)
        self.assertIn("prouver le préjudice", article_100[0].page_content)
        heading = next(doc for doc in chunks if "DISCORDE (CHIQAQ)" in doc.page_content)
        expanded = expand_legal_context([heading], chunks)
        self.assertEqual([doc.metadata["page"] for doc in expanded
                          if doc.metadata["article"] == "94"], [39, 40])

    def test_reference_expansion_is_same_source_bounded_and_deduplicated(self):
        selected = Document(page_content="Voir les Articles 94 à 97 ci-dessous.",
                            metadata={"source": "a.pdf", "article": "45", "page": 24})
        corpus = [selected] + [Document(page_content=f"Article {n}\nLegal provision.",
                  metadata={"source": source, "article": str(n), "page": 40})
                  for source in ("a.pdf", "b.pdf") for n in range(94, 99)]
        expanded = expand_legal_context([selected], corpus)
        self.assertEqual([doc.metadata["article"] for doc in expanded],
                         ["45", "94", "95", "96", "97"])
        self.assertTrue(all(doc.metadata["source"] == "a.pdf" for doc in expanded))
        self.assertEqual(len(expand_legal_context([selected], corpus, max_extra=2)), 3)

    def test_articles_and_pages_never_merge(self):
        chunks = split_preserving_articles([
            page("Article 1\nFirst rule.\nArticle 2\nSecond rule.", 0),
            page("Article 3\nThird rule.", 1),
        ], "law.pdf")
        self.assertEqual([(d.metadata["article"], d.metadata["page"]) for d in chunks],
                         [("1", 1), ("2", 1), ("3", 2)])
        self.assertNotIn("Second rule", chunks[0].page_content)

    def test_continuation_retains_heading_provenance_and_own_page(self):
        chunks = split_preserving_articles([
            page("Article 7\nBeginning of the legal provision.", 3),
            page("Continuation of the same provision.\nArticle 8\nNew provision.", 4),
        ], "law.pdf")
        continuation = chunks[1].metadata
        self.assertEqual(continuation["article"], "7")
        self.assertEqual(continuation["page"], 5)
        self.assertEqual(continuation["article_start_page"], 4)
        self.assertTrue(continuation["article_continuation"])
        self.assertEqual(chunks[2].metadata["article"], "8")

    def test_long_article_subchunks_retain_metadata(self):
        chunks = split_preserving_articles([page("Article 42\n" + "Long legal text. " * 40, 2)],
                                           "law.pdf", max_chars=100)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk.page_content), 100)
            self.assertEqual(chunk.metadata["article"], "42")
            self.assertEqual(chunk.metadata["page"], 3)

    def test_multilingual_headings(self):
        chunks = split_preserving_articles([page(
            "ARTICLE PREMIER\nFirst.\nArt. 2\nSecond.\nالمادة ٣\nThird.\nالفصل 4\nFourth.", 0
        )], "law.pdf")
        self.assertEqual([d.metadata["article"] for d in chunks], ["1", "2", "3", "4"])

    def test_section_heading_ends_previous_article(self):
        chunks = split_preserving_articles([
            page("Article 1\nA provision.", 0),
            page("CHAPITRE II\nIntroduction.\nArticle 2\nAnother provision.", 1),
        ], "law.pdf")
        self.assertIsNone(chunks[1].metadata["article"])

    def test_missing_blank_or_nonconsecutive_page_breaks_continuation(self):
        for intervening in (page("", 1), page("Unknown.", 5), Document(page_content="Unknown.")):
            with self.subTest(intervening=intervening):
                chunks = split_preserving_articles([
                    page("Article 1\nFirst provision.", 0), intervening,
                    page("Text without a verified heading.", 2),
                ], "law.pdf")
                self.assertIsNone(chunks[-1].metadata["article"])

    def test_missing_page_is_not_fabricated(self):
        chunks = split_preserving_articles([Document(page_content="Article 1\nLegal text.")], "law.pdf")
        self.assertIsNone(chunks[0].metadata["page"])


class CitationVerificationTests(unittest.TestCase):
    def setUp(self):
        self.docs = split_preserving_articles([
            page("Article 7\nThis is the actual supporting legal provision.", 2),
            page("Article 8\nThis is a different legal provision entirely.", 3),
        ], "original.pdf")

    def answer(self, chunk_id="C1", quote="This is the actual supporting legal provision.", text="The rule applies."):
        return json.dumps({"paragraphs": [{"text": text, "citations": [
            {"chunk_id": chunk_id, "quote": quote}
        ]}]})

    def test_context_exposes_metadata_and_chunk_ids(self):
        context = build_context(self.docs)
        self.assertIn("CHUNK C1", context)
        self.assertIn('"page": 3', context)
        self.assertIn('"article": "7"', context)

    def test_reference_is_rendered_from_supporting_chunk(self):
        result = render_verified_answer(self.answer(), self.docs)
        self.assertEqual(result, "The rule applies. (Article 7, original.pdf, page 3)")

    def test_unknown_id_and_mismatched_quote_fail_closed(self):
        for raw in (self.answer("C99"), self.answer("C2"), self.answer(quote="Fabricated excerpt of legal text.")):
            self.assertEqual(render_verified_answer(raw, self.docs), INSUFFICIENT_CONTEXT)

    def test_manual_reference_is_rejected(self):
        for text in ("Article 99 applies.", "See page 900.", "Selon l'article 42.",
                     "المادة ٩٩", "Use invented.pdf."):
            self.assertEqual(render_verified_answer(self.answer(text=text), self.docs), INSUFFICIENT_CONTEXT)

    def test_missing_page_is_rejected(self):
        self.docs[0].metadata["page"] = None
        self.assertEqual(render_verified_answer(self.answer(), self.docs), INSUFFICIENT_CONTEXT)

    def test_no_article_renders_only_verified_source_and_page(self):
        self.docs[0].metadata["article"] = None
        self.assertEqual(render_verified_answer(self.answer(), self.docs),
                         "The rule applies. (original.pdf, page 3)")

    def test_malformed_or_truncated_output_fails_closed(self):
        for raw in ("not JSON", '{"paragraphs": [', '{}', '{"paragraphs": null}', None):
            self.assertEqual(render_verified_answer(raw, self.docs), INSUFFICIENT_CONTEXT)

    def test_greeting_without_citations(self):
        raw = json.dumps({"paragraphs": [{"text": "Bonjour !", "citations": []}]})
        self.assertEqual(render_verified_answer(raw, self.docs), "Bonjour !")


if __name__ == "__main__":
    unittest.main()
