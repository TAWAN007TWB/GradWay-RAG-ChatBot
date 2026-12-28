# GradWay RAG Chatbot

A chatbot that answers questions about Thai university admissions from a folder of admission documents. GradWay was built by a team of three; this repository holds the RAG chatbot, which I designed and wrote.

## How it works

1. Admission documents (`.txt`) are split into overlapping 300-word chunks and embedded with `text-embedding-3-large`.
2. If the question names a university or asks about round 1 (portfolio), the search is limited to matching chunks.
3. The five closest chunks by cosine similarity are sent to the chat model as context.
4. If a chat model fails, the next one in the list is tried.

Embeddings are cached in `.cache/` and rebuilt when a document or the embedding model changes.

## Run it

Requires Python 3.10+ and an OpenAI API key.

```bash
pip install -r requirements.txt
```

Add your documents as `data/<university name>/<file>.txt`, then set the key and start the app:

```bash
# macOS / Linux
export OPENAI_API_KEY="your-key"
# Windows PowerShell
$env:OPENAI_API_KEY="your-key"

python app.py
```

## Settings

All optional, set as environment variables.

| Variable | Default |
| --- | --- |
| `DOCS_FOLDER` | `data` in this project |
| `CACHE_FOLDER` | `.cache` in this project |
| `EMBED_MODEL` | `text-embedding-3-large` |
| `CHAT_MODELS` | `gpt-5,gpt-5-mini,gpt-5-nano` |

## Tests

The tests use a fake client, so they need no API key.

```bash
pip install pytest
pytest
```

## Limitations

- Each question is answered on its own; earlier messages are not sent to the model.
- Chunks are split on spaces. Thai does not put spaces between words, so chunk sizes vary.
