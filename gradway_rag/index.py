"""Load admission documents, embed them and search them."""

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .config import Settings

log = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64

# Questions about admission round 1 (portfolio round)
ROUND1_PATTERN = re.compile(r"\bround\s*1\b|รอบ(?:ที่)?\s*1(?!\d)|แฟ้มสะสมผลงาน|portfolio", re.I)


@dataclass(frozen=True)
class Chunk:
    text: str
    university: str


def split_words(text: str, size: int, stride: int) -> list[str]:
    """Split text into overlapping windows of `size` words."""
    words = text.split()
    chunks = []
    for start in range(0, len(words), stride):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break  # the rest is already inside this window
    return chunks


def load_chunks(settings: Settings) -> list[Chunk]:
    """Read data/<university>/*.txt. The folder name is the university name."""
    chunks = []
    for path in sorted(settings.docs_folder.rglob("*.txt")):
        text = path.read_text(encoding="utf-8-sig", errors="ignore")
        for piece in split_words(text, settings.chunk_words, settings.chunk_stride):
            chunks.append(Chunk(piece, path.parent.name))
    if not chunks:
        raise FileNotFoundError(
            f"No text found in {settings.docs_folder}. "
            "Expected data/<university name>/<file>.txt"
        )
    return chunks


def embed(client, model: str, texts: list[str]) -> np.ndarray:
    """Embed texts in batches and return unit-length row vectors."""
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]
        response = client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        log.info("Embedded %d/%d chunks", len(vectors), len(texts))
    matrix = np.asarray(vectors, dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)


class DocumentIndex:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors
        # Longest first, so a full name wins over a shorter name inside it
        self.universities = sorted({c.university for c in chunks}, key=lambda n: (-len(n), n))

    @classmethod
    def build(cls, client, settings: Settings) -> "DocumentIndex":
        """Embed the documents, or reuse the cache if nothing has changed."""
        chunks = load_chunks(settings)
        cache_file = settings.cache_folder / f"{_fingerprint(chunks, settings)}.npy"
        if cache_file.exists():
            log.info("Loaded %d chunks from cache", len(chunks))
            return cls(chunks, np.load(cache_file, allow_pickle=False))

        vectors = embed(client, settings.embed_model, [c.text for c in chunks])
        settings.cache_folder.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, vectors)
        return cls(chunks, vectors)

    def search(self, query: str, query_vector: np.ndarray, top_k: int) -> list[Chunk]:
        """Return the closest chunks, keeping to the university that was asked about."""
        candidates = self._candidates(query)
        scores = self.vectors[candidates] @ query_vector
        best = np.argsort(scores)[::-1][:top_k]
        return [self.chunks[candidates[i]] for i in best]

    def _candidates(self, query: str) -> np.ndarray:
        everything = np.arange(len(self.chunks))
        lowered = query.lower()

        name = next((u for u in self.universities if u.lower() in lowered), None)
        in_scope = everything
        if name:
            in_scope = np.array([i for i in everything if self.chunks[i].university == name])

        if ROUND1_PATTERN.search(query):
            round1 = [i for i in in_scope if ROUND1_PATTERN.search(self.chunks[i].text)]
            if round1:
                return np.array(round1)
        return in_scope


def _fingerprint(chunks: list[Chunk], settings: Settings) -> str:
    """Changes when a document, the chunking or the embedding model changes."""
    payload = json.dumps([settings.embed_model, [asdict(c) for c in chunks]], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
