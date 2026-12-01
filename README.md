# Nadia AI Workspace (v2.5)

A desktop AI chat workspace: local models through **Ollama**, or cloud models with your own API key
(OpenAI, Anthropic, Gemini, DeepSeek, Groq, OpenRouter, any OpenAI-compatible endpoint).
Chats, notebooks, a file/URL library, scheduled prompts and custom instructions are stored locally.

```
backend/   FastAPI server (main.py) — serves the API and the built frontend on 127.0.0.1:8000
frontend/  Next.js 16 static app (src/app/page.tsx), exported to frontend/out
```

## Requirements

- Python 3.10+
- Node 20+ and pnpm 12 (`npx pnpm@12.6.0 …` works if your local pnpm is older)
- [Ollama](https://ollama.com) installed and running, with at least one model pulled
  (e.g. `ollama pull gemma4:e2b`; use a vision model such as `minicpm-v` for image questions).
  Without Ollama, only the Cloud engine works.

## Local AI features (v2.5)

**Response details ("i").** Every answer has an ⓘ button showing model, prompt/output/total tokens,
generation speed (tokens/s), prompt-processing speed, time to first token, total time, model load
time, context window, knowledge sources used and whether thinking was on. A short "92 tok/s · 852 tokens"
line sits next to it. Local numbers come from Ollama's own timings; cloud numbers from the provider's
usage report (marked ≈ when a provider doesn't report counts, or when an answer was stopped).

**Knowledge (RAG).** Every PDF, text file, web page and notebook you add is split into chunks and
indexed in `knowledge.db` (SQLite):
- keyword search (SQLite FTS5 / BM25) works instantly with no extra model;
- if an Ollama embedding model is installed (`ollama pull nomic-embed-text`), chunks are embedded in
  the background and searched by meaning too; both are merged (hybrid, reciprocal-rank fusion);
- weak matches are dropped (cosine < 0.62 for meaning-only matches, < 0.55 for keyword matches), so
  off-topic questions don't get irrelevant sources.

Attached documents small enough for the context window are given to the model whole; larger ones are
searched for the most relevant chunks. Turn on **Knowledge** to search the whole library. Answers cite
sources as [1], [2]… with clickable source chips. Typical retrieval time: 20–40 ms.

**Vision mode.** Models report their capabilities (vision / thinking / tools / embedding), shown as
badges in the model picker. Attach, paste (Ctrl/Cmd+V) or pick up to 4 images from the Images page.
If the selected model can't see images, the request is routed automatically to a vision model
(preferring one already in memory, then the smallest general-purpose one) — the ⓘ panel shows this.
Vision mode tells the model to transcribe text and read tables/charts precisely.

**Efficiency.**
- *Keep model loaded* (default 30 min) avoids reloading between messages (first token drops from
  seconds to a few hundred ms); saving settings pre-loads the chosen model.
- *Context window* is set explicitly (default 8,192) so retrieved context isn't silently truncated.
- *Thinking* is off by default for reasoning models (much faster); toggle **Think** per message.
  Reasoning is shown in a collapsible panel.
- **Stop** ends generation immediately (Ollama stops computing) and keeps the partial answer.
- Embeddings are computed once per document, in batches, in the background.

New endpoints: `GET/PUT /api/settings`, `POST /api/models/warm`, `GET /api/knowledge`,
`GET /api/knowledge/search?q=`, `POST /api/knowledge/reindex`, `POST /api/chat/stop/{request_id}`.

**OCR for scanned PDFs.** When a PDF page has no selectable text, Nadia renders it with PDFium
(`pypdfium2`, bundled, offline) and reads it with a local vision model in the background — one page at
a time, so the app stays responsive. Mixed PDFs keep their real text and only the scanned pages are
OCR'd. Progress shows on the attachment chip ("OCR 3/12") and in the Library; a question asked while
OCR is running waits for it ("Reading scanned PDF… page 3 of 12") and then answers from the full text.
The result is indexed for Knowledge search, and the original PDF is kept ("Open PDF"); unfinished OCR
resumes after a restart. Model choice (Settings → OCR for scanned PDFs): *Auto* uses a vision model
already in memory, else the smallest OCR model (e.g. `cap-ocr-1-0.8B`, ~3 s/page here); pick a model
explicitly or turn OCR off. Limit: 300 OCR pages per PDF.

## Run from source

```bash
cd frontend
npx pnpm@12.6.0 install --frozen-lockfile
npx pnpm@12.6.0 build            # writes frontend/out

cd ../backend
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip
.venv/bin/python main.py                      # opens http://127.0.0.1:8000
```

Environment options: `NADIA_PORT` (default 8000), `NADIA_NO_BROWSER=1` (don't open a window),
`NADIA_DATA_DIR` (where data is stored).

Frontend hot-reload: run the backend, then `npx pnpm@12.6.0 dev` in `frontend/` and open
http://localhost:3000 (`.env.development` points it at the backend on :8000).

## Build the Windows app

On Windows, after building the frontend:

```bat
cd backend
.venv\Scripts\pyinstaller NadiaAI.spec
```

The output is the **folder** `backend\dist\NadiaAI\` (ship the whole folder; `NadiaAI.exe` is inside).
The end user still needs Ollama installed for local models. The exe is not code-signed, so Windows
SmartScreen will warn on first launch until it is signed.

## Where data lives

| Mode | Location |
|---|---|
| From source | `backend/workspace_data.json`, `backend/knowledge.db`, `backend/library_assets/` |
| Packaged exe (Windows) | `%APPDATA%\NadiaAI\` |
| Packaged (macOS) | `~/Library/Application Support/NadiaAI/` |

A data file left next to an older exe is copied over automatically on first run. If the file is
ever unreadable it is kept as `workspace_data.corrupt-<timestamp>.json` instead of being wiped.

## Scheduled prompts

Hourly / Daily / Weekly prompts run automatically **while Nadia AI is open**, using the local Ollama
model chosen when the prompt was saved. Each run's answer is added to a chat named
"Scheduled: <title>". "Run Now" sends the prompt through whichever engine is currently selected.
Cloud keys stay in the browser, so scheduled runs are local-only.

## Security model

Single-user, local-only app. The server listens on 127.0.0.1 only and:
- rejects requests whose `Host` isn't `127.0.0.1`/`localhost` (DNS-rebinding protection);
- requires an `X-Nadia-Client` header and a matching `Origin` on every state-changing API call
  (blocks other websites from posting to it);
- URL import only fetches public http(s) addresses — loopback, LAN, link-local/cloud-metadata
  addresses are refused, every redirect is re-checked, pages are capped at 5 MB;
- uploads are limited to 25 MB and to PDF, images (PNG/JPG/WEBP/GIF) and text files.

Cloud API keys are stored in the browser's localStorage on this machine, in plain text, and sent
only to the provider you configure. Don't use this on a shared computer account.

## Changes in 2.4 (from the 2.3.2 delivery)

- Streaming: SSE lines split across network chunks are buffered (no more dropped words).
- Errors stay on screen (and a failed first message no longer leaves an empty chat).
- Workspace storage: one lock around every read-modify-write, atomic file writes, corrupt-file backup.
- Images stored as files instead of base64 inside the JSON; correct MIME type sent to providers;
  images now work with Anthropic too.
- Scheduled prompts actually run (Hourly/Daily/Weekly), with next/last run and "View Results".
- Library items can be deleted; more file types accepted; same file can be re-attached.
- Replies rendered as Markdown (tables, code, lists) instead of having symbols stripped.
- Security fixes listed above; packaged data moved to the per-user app-data folder.
- `requirements.txt`, README, macOS/Chrome support for the app window, Anthropic preset updated
  to `claude-sonnet-5-5`.
