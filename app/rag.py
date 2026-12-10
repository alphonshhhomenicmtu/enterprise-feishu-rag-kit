"""Private Bilingual Hybrid BM25 + TF-IDF Cosine Citation RAG Engine.

Supports Markdown (.md), Plain Text (.txt), CSV (.csv), and JSON (.json) company SOPs.
- Bilingual CJK-bigram + ASCII tokenizer (zero third-party NLP deps).
- Strict [doc §section] citation binding.
- Fail-closed zero-hallucination refusal when confidence < threshold.
- Mandatory CN/EN PII redaction BEFORE any external LLM call.
"""

from __future__ import annotations

from collections import Counter
import csv
from dataclasses import dataclass, field
import io
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .pii import redact_pii

_ASCII_WORD_RE = re.compile(r"[a-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CN_STOPWORDS = frozenset("的了是在我和有这那也就都不为要会可与及或等把被让给从对向按及以请帮问吗呢吧啊么".split())


def tokenize_bilingual(text: str) -> List[str]:
    """Tokenize mixed Chinese/English text into lowercase ASCII words + CJK unigrams & bigrams."""
    low = text.lower()
    tokens: List[str] = []

    for m in _ASCII_WORD_RE.finditer(low):
        w = m.group(0)
        if len(w) >= 2:
            tokens.append(w)

    for m in _CJK_RUN_RE.finditer(low):
        run = m.group(0)
        # Emit overlapping bigrams (strongest Chinese phrase signal)
        for i in range(len(run) - 1):
            bg = run[i : i + 2]
            tokens.append(bg)
            tokens.append(bg)  # upweight bigrams vs single chars
        # Emit non-stopword unigrams for recall
        for ch in run:
            if ch not in _CN_STOPWORDS:
                tokens.append(ch)
    return tokens


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    doc_name: str
    section: str
    text: str
    tokens: Tuple[str, ...]
    tf: Dict[str, int]


@dataclass
class CitationHit:
    chunk_id: str
    doc_name: str
    section: str
    citation_label: str
    score: float
    bm25_norm: float
    cosine_sim: float
    excerpt: str


@dataclass
class RAGAnswer:
    query_redacted: str
    answer: str
    refused: bool
    confidence: float
    citations: List[CitationHit] = field(default_factory=list)
    pii_redacted_total: int = 0
    mode: str = "offline_extractive"


def _load_markdown_chunks(path: Path) -> List[Tuple[str, str]]:
    text = path.read_text(encoding="utf-8")
    sections: List[Tuple[str, str]] = []
    current_sec = "Overview"
    buf: List[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            if buf:
                body = "\n".join(buf).strip()
                if body:
                    sections.append((current_sec, body))
                buf = []
            current_sec = stripped.lstrip("#").strip() or "Overview"
        else:
            buf.append(line)
    if buf:
        body = "\n".join(buf).strip()
        if body:
            sections.append((current_sec, body))
    return sections


def _load_txt_chunks(path: Path) -> List[Tuple[str, str]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    title = blocks[0].splitlines()[0].strip() if blocks else "General"
    out: List[Tuple[str, str]] = []
    for idx, blk in enumerate(blocks, start=1):
        sec = title if idx == 1 else f"{title} #{idx}"
        out.append((sec, blk))
    return out


def _load_csv_chunks(path: Path) -> List[Tuple[str, str]]:
    raw = path.read_text(encoding="utf-8").lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(raw))
    out: List[Tuple[str, str]] = []
    for idx, row in enumerate(reader, start=1):
        clean_pairs = [f"{k.strip()}: {(v or '').strip()}" for k, v in row.items() if k]
        if not clean_pairs:
            continue
        first_val = next((str(v).strip() for v in row.values() if v and str(v).strip()), f"Row {idx}")
        out.append((first_val, " | ".join(clean_pairs)))
    return out


def _load_json_chunks(path: Path) -> List[Tuple[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: List[Tuple[str, str]] = []
    if isinstance(data, dict) and isinstance(data.get("sections"), list):
        for idx, item in enumerate(data["sections"], start=1):
            if isinstance(item, dict):
                sec = str(item.get("section") or f"Section {idx}")
                content = str(item.get("content") or "").strip()
                if content:
                    out.append((sec, content))
    elif isinstance(data, list):
        for idx, item in enumerate(data, start=1):
            out.append((f"Item {idx}", json.dumps(item, ensure_ascii=False)))
    else:
        out.append(("Document", json.dumps(data, ensure_ascii=False)))
    return out


class PrivateCitationRAG:
    """Offline hybrid BM25 + TF-IDF cosine retriever with strict citations and refusal."""

    def __init__(self, knowledge_dir: Path, min_confidence: float = 0.22) -> None:
        self.knowledge_dir = Path(knowledge_dir)
        self.min_confidence = min_confidence
        self.chunks: List[DocumentChunk] = []
        self._idf: Dict[str, float] = {}
        self._chunk_norms: List[float] = []
        self._avg_dl: float = 1.0
        self.reload()

    def reload(self) -> int:
        chunks: List[DocumentChunk] = []
        if self.knowledge_dir.exists():
            for path in sorted(self.knowledge_dir.iterdir()):
                if not path.is_file():
                    continue
                suffix = path.suffix.lower()
                if suffix == ".md":
                    pairs = _load_markdown_chunks(path)
                elif suffix == ".txt":
                    pairs = _load_txt_chunks(path)
                elif suffix == ".csv":
                    pairs = _load_csv_chunks(path)
                elif suffix == ".json":
                    pairs = _load_json_chunks(path)
                else:
                    continue
                for idx, (sec, body) in enumerate(pairs, start=1):
                    combined = f"{sec}\n{body}"
                    toks = tuple(tokenize_bilingual(combined))
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{path.stem}#{idx}",
                            doc_name=path.name,
                            section=sec,
                            text=body,
                            tokens=toks,
                            tf=dict(Counter(toks)),
                        )
                    )

        self.chunks = chunks
        n_docs = len(chunks)
        if n_docs == 0:
            self._idf = {}
            self._chunk_norms = []
            self._avg_dl = 1.0
            return 0

        self._avg_dl = sum(len(c.tokens) for c in chunks) / float(n_docs) or 1.0
        df: Counter[str] = Counter()
        for c in chunks:
            for term in c.tf:
                df[term] += 1

        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        norms: List[float] = []
        for c in chunks:
            sq = 0.0
            for term, count in c.tf.items():
                w = (1.0 + math.log(count)) * self._idf.get(term, 0.0)
                sq += w * w
            norms.append(math.sqrt(sq) or 1.0)
        self._chunk_norms = norms
        return n_docs

    def retrieve(self, query: str, top_k: int = 3) -> List[CitationHit]:
        q_tokens = tokenize_bilingual(query)
        if not q_tokens or not self.chunks:
            return []

        q_tf = Counter(q_tokens)
        q_vec: Dict[str, float] = {}
        q_sq = 0.0
        for term, count in q_tf.items():
            idf = self._idf.get(term, 0.0)
            if idf <= 0.0:
                continue
            w = (1.0 + math.log(count)) * idf
            q_vec[term] = w
            q_sq += w * w
        if q_sq <= 0.0:
            return []
        q_norm = math.sqrt(q_sq)

        k1 = 1.5
        b = 0.75
        raw_bm25: List[float] = []
        cos_scores: List[float] = []
        matched_q_cov: List[float] = []
        strong_hits: List[bool] = []

        # Include OOV penalty: assign corpus max_idf to unknown query terms so 1 accidental char
        # collision in an out-of-domain query cannot inflate normalized BM25 or query coverage.
        max_idf = max(self._idf.values()) if self._idf else 1.0
        # Penalize query length in cosine norm as well by including OOV terms in q_sq
        oov_sq = sum(((1.0 + math.log(cnt)) * max_idf) ** 2 for t, cnt in q_tf.items() if t not in self._idf)
        q_norm_full = math.sqrt(q_sq + oov_sq) or 1.0

        max_possible_bm25 = sum(
            self._idf.get(t, max_idf) * (k1 + 1.0) for t in q_tf
        ) or 1.0
        denom_all_q_terms = float(len(q_tf)) or 1.0

        for idx, chunk in enumerate(self.chunks):
            dl = float(len(chunk.tokens)) or 1.0
            bm25 = 0.0
            dot = 0.0
            overlap = 0
            has_multi_char = False
            for term, q_w in q_vec.items():
                tf = chunk.tf.get(term, 0)
                if tf > 0:
                    overlap += 1
                    if len(term) >= 2:
                        has_multi_char = True
                    idf = self._idf[term]
                    bm25 += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / self._avg_dl)))
                    d_w = (1.0 + math.log(tf)) * idf
                    dot += q_w * d_w
            raw_bm25.append(bm25)
            cos_scores.append(dot / (q_norm_full * self._chunk_norms[idx]))
            matched_q_cov.append(overlap / denom_all_q_terms)
            strong_hits.append(has_multi_char or overlap >= 3)

        hits: List[CitationHit] = []
        for idx, chunk in enumerate(self.chunks):
            if raw_bm25[idx] <= 0.0 or not strong_hits[idx]:
                continue
            # Calibrated absolute score combining OOV-aware BM25 ratio, OOV-aware cosine, and full query coverage
            bm25_norm = min(1.0, raw_bm25[idx] / (max_possible_bm25 * 0.45))
            cos = max(0.0, min(1.0, cos_scores[idx] * 1.4))
            cov = min(1.0, matched_q_cov[idx] * 1.5)
            hybrid = round(0.45 * bm25_norm + 0.35 * cos + 0.20 * cov, 4)
            excerpt_redacted, _ = redact_pii(chunk.text)
            hits.append(
                CitationHit(
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    section=chunk.section,
                    citation_label=f"[{chunk.doc_name} §{chunk.section}]",
                    score=hybrid,
                    bm25_norm=round(bm25_norm, 4),
                    cosine_sim=round(cos, 4),
                    excerpt=excerpt_redacted,
                )
            )

        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:top_k]

    def answer(
        self,
        query: str,
        *,
        llm_client: Optional[object] = None,
        top_k: int = 3,
    ) -> RAGAnswer:
        query_redacted, q_pii = redact_pii(query)
        hits = self.retrieve(query_redacted, top_k=top_k)

        pii_total = q_pii["total"]
        for h in hits:
            # Count any PII that existed in raw chunk before redaction
            raw_chunk = next((c.text for c in self.chunks if c.chunk_id == h.chunk_id), "")
            _, c_pii = redact_pii(raw_chunk)
            pii_total += c_pii["total"]

        top_score = hits[0].score if hits else 0.0
        if not hits or top_score < self.min_confidence:
            return RAGAnswer(
                query_redacted=query_redacted,
                answer=(
                    "未在企业私有知识库中检索到充分依据（置信度低于阈值），已按零幻觉策略拒答。"
                    "请补充具体制度关键词或联系对应部门确认。"
                ),
                refused=True,
                confidence=round(top_score, 4),
                citations=[],
                pii_redacted_total=pii_total,
                mode="refusal_low_confidence",
            )

        # Keep only strong supporting citations
        supporting = [h for h in hits if h.score >= max(self.min_confidence * 0.75, top_score * 0.55)]
        if not supporting:
            supporting = hits[:1]

        # All text handed to LLM is ALREADY PII-redacted
        if llm_client is not None and getattr(llm_client, "is_configured", False):
            context_blocks = [f"{h.citation_label}\n{h.excerpt}" for h in supporting]
            synthesized = llm_client.synthesize_answer(query_redacted, context_blocks)
            return RAGAnswer(
                query_redacted=query_redacted,
                answer=synthesized,
                refused=False,
                confidence=round(top_score, 4),
                citations=supporting,
                pii_redacted_total=pii_total,
                mode="openai_compatible_llm",
            )

        lines = [f"{h.excerpt} {h.citation_label}" for h in supporting]
        return RAGAnswer(
            query_redacted=query_redacted,
            answer="\n".join(lines),
            refused=False,
            confidence=round(top_score, 4),
            citations=supporting,
            pii_redacted_total=pii_total,
            mode="offline_extractive",
        )
