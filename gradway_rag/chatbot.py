"""Answer questions with the retrieved documents as context."""

import logging

from openai import OpenAIError

from .config import SYSTEM_PROMPT, Settings
from .index import Chunk, DocumentIndex, embed

log = logging.getLogger(__name__)

ERROR_MESSAGE = "ขออภัย เกิดปัญหาในการประมวลผล กรุณาลองใหม่ภายหลัง"


class AdmissionChatbot:
    def __init__(self, client, settings: Settings):
        self.client = client
        self.settings = settings
        self.index = DocumentIndex.build(client, settings)

    def answer(self, question: str) -> str:
        try:
            query_vector = embed(self.client, self.settings.embed_model, [question])[0]
        except OpenAIError:
            log.exception("Could not embed the question")
            return ERROR_MESSAGE
        chunks = self.index.search(question, query_vector, self.settings.top_k)
        return self._generate(question, chunks)

    def _generate(self, question: str, chunks: list[Chunk]) -> str:
        """Try each chat model in order and return the first answer."""
        context = "\n---\n".join(f"[{c.university}] {c.text}" for c in chunks)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": f"Context:\n{context}"},
            {"role": "user", "content": question},
        ]
        for model in self.settings.chat_models:
            try:
                return self.client.responses.create(model=model, input=messages).output_text
            except OpenAIError as error:
                log.warning("%s failed: %s", model, error)
        return ERROR_MESSAGE
