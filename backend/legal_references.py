"""PDF provenance and citation validation, independent of model inference."""

import json
import logging
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


ARTICLE_HEADER_RE = re.compile(
    r"^[ \t]*(?:المادة|الفصل|Article|Art\.?)\s+"
    r"(?P<number>\d+(?:[-–]\d+)*(?:\s*(?:bis|ter))?|premier|1er|الأول|الاول)\b",
    re.IGNORECASE | re.MULTILINE,
)
SECTION_HEADER_RE = re.compile(
    r"^[ \t]*(?:livre|titre|chapitre|section|الباب|القسم|الكتاب)\s+",
    re.IGNORECASE | re.MULTILINE,
)
# References must be emitted through the structured citation field, never prose.
RAW_REFERENCE_RE = re.compile(
    r"\b(?:articles?|art\.?|pages?|p\.)\s*[:#]?\s*(?:\d|premier\b)|"
    r"(?:المادة|المواد|الفصل|الفصول|الصفحة|صفحة)\s+(?:\d|الأول|الاول)|"
    r"\.pdf\b|\[C\d+\]",
    re.IGNORECASE,
)
INLINE_ARTICLE_RE = re.compile(
    r"\b(article)\s+(\d+)(?![\w–-]|[./]\d|\s+(?:bis|ter|quater)\b)",
    re.IGNORECASE,
)
INSUFFICIENT_CONTEXT = (
    "The retrieved legal context does not contain enough verified information "
    "to answer this question accurately."
)


def normalize_article(value):
    value = str(value).casefold().strip()
    if value in {"premier", "1er", "الأول", "الاول"}:
        return "1"
    return "".join(str(int(c)) if c.isdecimal() else c for c in value).replace("–", "-")


def split_preserving_articles(pages, filename: str, max_chars: int = 1200):
    """Never mix pages or articles; retain provenance for article continuations."""
    if max_chars < 2:
        raise ValueError("max_chars must be at least 2")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars, chunk_overlap=min(150, max_chars // 4)
    )
    chunks = []
    active_article = None
    article_start_page = None
    previous_page = None
    for page in pages:
        raw_page = page.metadata.get("page")
        page_num = raw_page + 1 if type(raw_page) is int and raw_page >= 0 else None
        text = page.page_content.strip()
        if page_num is None or previous_page is None or page_num != previous_page + 1:
            active_article = article_start_page = None
        previous_page = page_num
        if not text:
            active_article = article_start_page = None
            continue

        # Section headings end the previous article, including on a new page.
        boundaries = sorted(
            [(m.start(), m) for m in ARTICLE_HEADER_RE.finditer(text)]
            + [(m.start(), None) for m in SECTION_HEADER_RE.finditer(text)],
            key=lambda item: item[0],
        )
        segments = [(0, None)] if not boundaries or boundaries[0][0] > 0 else []
        segments.extend(boundaries)
        for index, (start, heading) in enumerate(segments):
            end = segments[index + 1][0] if index + 1 < len(segments) else len(text)
            part = text[start:end].strip()
            if not part:
                continue
            if heading is not None:
                active_article = normalize_article(heading.group("number"))
                article_start_page = page_num
            elif SECTION_HEADER_RE.match(part):
                active_article = article_start_page = None
            for sub in splitter.split_text(part):
                chunks.append(Document(page_content=sub, metadata={
                    "source": filename,
                    "page": page_num,
                    "article": active_article,
                    "article_start_page": article_start_page,
                    "article_continuation": active_article is not None and (
                        article_start_page != page_num or sub != part and not ARTICLE_HEADER_RE.match(sub)
                    ),
                }))
    return chunks


def build_context(documents):
    parts = []
    for index, doc in enumerate(documents, 1):
        metadata = {key: doc.metadata.get(key) for key in (
            "source", "page", "article", "article_start_page", "article_continuation"
        )}
        parts.append(
            f"[CHUNK C{index} | METADATA: {json.dumps(metadata, ensure_ascii=False)}]\n"
            + doc.page_content.removeprefix("passage: ")
        )
    return "\n\nLEGAL CONTEXT:\n" + "\n\n---\n\n".join(parts)


def expand_legal_context(selected, corpus, max_extra=18):
    """Follow same-source article references and restore split provisions.

    Expansion is one hop and bounded; each added chunk retains its own page.
    """
    result = list(selected)
    if max_extra <= 0:
        return result
    def key(doc):
        return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)
    seen = {key(doc) for doc in result}
    targets = set()
    reference_re = re.compile(r"\bArticles?\s+(\d+)(?:\s*(?:à|a|-)\s*(\d+))?", re.I)
    for doc in selected:
        source = doc.metadata.get("source")
        if doc.metadata.get("article") is not None:
            targets.add((source, str(doc.metadata["article"])))
        for match in reference_re.finditer(doc.page_content):
            start = int(match[1])
            end = int(match[2]) if match[2] else start
            if 0 <= end - start <= 20:
                targets.update((source, str(n)) for n in range(start, end + 1))
        if doc.metadata.get("article") is None and SECTION_HEADER_RE.search(
            doc.page_content.removeprefix("passage: ")
        ):
            for index, candidate in enumerate(corpus):
                if key(candidate) == key(doc):
                    following = next((d for d in corpus[index + 1:]
                                      if d.metadata.get("source") == source
                                      and d.metadata.get("article") is not None), None)
                    if following is not None:
                        targets.add((source, str(following.metadata["article"])))
                    break
    for doc in corpus:
        if (doc.metadata.get("source"), str(doc.metadata.get("article"))) in targets:
            if key(doc) not in seen:
                result.append(doc)
                seen.add(key(doc))
                if len(result) >= len(selected) + max_extra:
                    break
    return result


def render_verified_answer(raw_answer: str, documents, *, stage="answer"):
    """Fail closed on invalid references; render valid citations from source metadata.

    Quotes establish traceability to a chunk, not semantic entailment of a claim.
    """
    paragraph_number = citation_number = None
    try:
        payload = json.loads(raw_answer)
        paragraphs = payload["paragraphs"]
        if not isinstance(paragraphs, list) or not paragraphs:
            raise ValueError("Missing paragraphs")
        rendered = []
        for paragraph_number, paragraph in enumerate(paragraphs, start=1):
            citation_number = None
            text = paragraph["text"]
            citations = paragraph["citations"]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Paragraph text is empty or invalid")
            repair_inline_articles = stage in {"correction", "correction_retry"}
            if not repair_inline_articles and RAW_REFERENCE_RE.search(text):
                raise ValueError("Reference written directly in paragraph text")
            if not isinstance(citations, list):
                raise ValueError("Invalid citations")
            references = []
            verified_articles = set()
            for citation_number, citation in enumerate(citations, start=1):
                chunk_id, quote = citation["chunk_id"], citation["quote"]
                if not isinstance(chunk_id, str) or not re.fullmatch(r"C[1-9]\d*", chunk_id):
                    raise ValueError("Invalid chunk ID")
                index = int(chunk_id[1:]) - 1
                if index >= len(documents):
                    raise ValueError("Unknown chunk")
                doc = documents[index]
                body = doc.page_content.removeprefix("passage: ")
                # Ignore extraction whitespace, while requiring a substantive exact excerpt.
                if not isinstance(quote, str):
                    raise ValueError("Quote must be a string")
                normalized_quote = " ".join(quote.split())
                if len(normalized_quote) < 20:
                    raise ValueError("Quote is shorter than 20 characters")
                if normalized_quote not in " ".join(body.split()):
                    raise ValueError("Quote not found in supporting chunk")
                source, page, article = (doc.metadata.get(k) for k in ("source", "page", "article"))
                if not isinstance(source, str) or not source or type(page) is not int or page < 1:
                    raise ValueError("Unverified source/page")
                if article is not None:
                    verified_articles.add(str(article))
                reference = (
                    f"(Article {article}, {source}, page {page})" if article is not None
                    else f"({source}, page {page})"
                )
                if reference not in references:
                    references.append(reference)
            if repair_inline_articles and len(verified_articles) == 1:
                text = INLINE_ARTICLE_RE.sub(
                    lambda match: (
                        match[1] if match[2] in verified_articles else match[0]
                    ),
                    text,
                )
            if repair_inline_articles and RAW_REFERENCE_RE.search(text):
                raise ValueError("Reference written directly in paragraph text")
            rendered.append(text.strip() + (" " + " ".join(references) if references else ""))
        return "\n\n".join(rendered)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
        logging.getLogger("uvicorn.error.rag").warning(
            "Answer validation failed: stage=%s paragraph=%s citation=%s reason=%s",
            stage, paragraph_number, citation_number, error,
        )
        return INSUFFICIENT_CONTEXT
