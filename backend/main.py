import base64
import ipaddress
import json
import multiprocessing
import queue
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import ollama
import pypdf
import requests
import uvicorn
from bs4 import BeautifulSoup
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import ocr
import rag

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None


# ---------------------------------------------------------------------------
# Paths & configuration
# ---------------------------------------------------------------------------

def resolve_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def resolve_frontend_dir() -> Path:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "frontend_out"
    return Path(__file__).resolve().parent.parent / "frontend" / "out"


def resolve_data_dir() -> Path:
    """Where chats/notebooks/assets live. The packaged exe must not write next to itself
    (fails under C:\\Program Files), so use the per-user app-data folder instead."""
    override = os.environ.get("NADIA_DATA_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if not getattr(sys, "frozen", False):
        return resolve_app_dir()  # dev: keep data beside main.py
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "NadiaAI"


APP_DIR = resolve_data_dir()
APP_DIR.mkdir(parents=True, exist_ok=True)
DATA_FILE = APP_DIR / "workspace_data.json"
ASSETS_DIR = APP_DIR / "library_assets"


def _adopt_legacy_data() -> None:
    """Copy a workspace file left next to an older exe into the new data folder (once)."""
    legacy = resolve_app_dir() / "workspace_data.json"
    if legacy != DATA_FILE and legacy.exists() and not DATA_FILE.exists():
        try:
            DATA_FILE.write_bytes(legacy.read_bytes())
        except OSError:
            pass


_adopt_legacy_data()
PORT = int(os.environ.get("NADIA_PORT", "8000"))

MAX_UPLOAD_BYTES = 25 * 1024 * 1024        # 25 MB per upload
MAX_URL_FETCH_BYTES = 5 * 1024 * 1024      # 5 MB per fetched web page
MAX_REDIRECTS = 5
CLIENT_HEADER = "x-nadia-client"           # custom header => forces CORS preflight

ALLOWED_HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
ALLOWED_ORIGINS = [
    f"http://127.0.0.1:{PORT}",
    f"http://localhost:{PORT}",
    # Next.js dev server (pnpm dev) talking to this backend
    "http://127.0.0.1:3000",
    "http://localhost:3000",
]

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
TEXT_TYPES = (".txt", ".md", ".csv", ".json", ".log")

CADENCE_INTERVALS = {
    "Hourly": timedelta(hours=1),
    "Daily": timedelta(days=1),
    "Weekly": timedelta(weeks=1),
}

DEFAULT_STYLE_PROMPT = (
    "You are Nadia AI, a sharp, executive-grade AI assistant. "
    "Always deliver short, crisp, high-signal answers. "
    "Lead directly with the answer in the first sentence—no filler or meta-introductions. "
    "Use clean formatting (short paragraphs, bold key terms, and concise bullet points) "
    "and keep responses brief unless detailed depth is explicitly requested."
)


def log(msg: str) -> None:
    print(f"[NadiaAI] {msg}", flush=True)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def now_iso() -> str:
    return now_utc().isoformat()


# ---------------------------------------------------------------------------
# Workspace storage (JSON file, guarded by a lock, written atomically)
# ---------------------------------------------------------------------------

STATE_LOCK = threading.RLock()


DEFAULT_SETTINGS: Dict[str, Any] = {
    "num_ctx": 8192,          # context window sent to Ollama (its own default silently truncates RAG context)
    "keep_alive": "30m",      # keep the model in memory between messages -> no reload delay
    "temperature": 0.6,
    "think": False,           # reasoning models answer much faster with thinking off
    "embed_model": "auto",    # Ollama embedding model for semantic RAG ("auto" = first installed)
    "vision_model": "auto",   # used automatically when an image is attached to a text-only model
    "rag_top_k": 6,
    "ocr_model": "auto",      # vision model that reads scanned PDF pages ("off" disables OCR)
}


def default_state() -> Dict[str, Any]:
    return {
        "chats": [],
        "notebooks": [],
        "library": [],
        "scheduled": [],
        "custom_instructions": DEFAULT_STYLE_PROMPT,
        "settings": dict(DEFAULT_SETTINGS),
    }


def get_settings(state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    s = dict(DEFAULT_SETTINGS)
    s.update((state or load_state()).get("settings") or {})
    return s


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _migrate_inline_images(state: Dict[str, Any]) -> bool:
    """Older versions stored every image as base64 inside the JSON file. Move them to disk."""
    changed = False
    for item in state.get("library", []):
        b64 = item.pop("image_base64", None)
        if b64 is None:
            continue
        changed = True
        try:
            raw = base64.b64decode(b64)
            ext = Path(item.get("title") or "").suffix.lower()
            if ext not in IMAGE_TYPES:
                ext = ".png"
            ASSETS_DIR.mkdir(parents=True, exist_ok=True)
            fname = f"{item['id']}{ext}"
            (ASSETS_DIR / fname).write_bytes(raw)
            item["asset"] = fname
            item["mime"] = IMAGE_TYPES[ext]
        except Exception as exc:
            log(f"Could not migrate image {item.get('id')}: {exc}")
    return changed


def _read_state_unlocked() -> Dict[str, Any]:
    if not DATA_FILE.exists():
        state = default_state()
        _atomic_write(DATA_FILE, json.dumps(state, indent=2))
        return state
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("workspace file is not a JSON object")
    except Exception as exc:
        # Never silently wipe the user's data: keep the broken file for recovery.
        backup = DATA_FILE.with_name(
            f"workspace_data.corrupt-{now_utc().strftime('%Y%m%d-%H%M%S')}.json"
        )
        try:
            DATA_FILE.replace(backup)
            log(f"Workspace file was unreadable ({exc}). Saved a copy to {backup.name}.")
        except OSError:
            log(f"Workspace file was unreadable ({exc}) and could not be backed up.")
        data = default_state()
        _atomic_write(DATA_FILE, json.dumps(data, indent=2))
        return data

    for k, v in default_state().items():
        data.setdefault(k, v)
    if _migrate_inline_images(data):
        _atomic_write(DATA_FILE, json.dumps(data, indent=2))
    return data


def load_state() -> Dict[str, Any]:
    with STATE_LOCK:
        return _read_state_unlocked()


@contextmanager
def state_txn() -> Iterator[Dict[str, Any]]:
    """Read-modify-write the workspace under one lock so concurrent requests can't lose writes."""
    with STATE_LOCK:
        state = _read_state_unlocked()
        yield state
        _atomic_write(DATA_FILE, json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# Models & web helpers
# ---------------------------------------------------------------------------

def get_installed_ollama_models() -> List[str]:
    """Models that can chat (embedding-only models such as nomic-embed-text are excluded)."""
    return chat_models(get_model_catalog())


_SHOW_CACHE: Dict[str, Dict[str, Any]] = {}   # keyed by model digest -> capability info
_CATALOG_CACHE: Dict[str, Any] = {"at": 0.0, "models": []}


def _model_info(name: str, digest: str) -> Dict[str, Any]:
    key = f"{name}@{digest}"
    if key in _SHOW_CACHE:
        return _SHOW_CACHE[key]
    caps: List[str] = []
    ctx = None
    family = None
    try:
        shown = ollama.show(name)
        caps = list(getattr(shown, "capabilities", None) or [])
        info = getattr(shown, "modelinfo", None) or {}
        family = info.get("general.architecture")
        ctx = next((v for k, v in info.items() if k.endswith(".context_length")), None)
    except Exception:
        pass
    result = {"capabilities": caps, "context_length": ctx, "family": family}
    _SHOW_CACHE[key] = result
    return result


def get_model_catalog(max_age: float = 30.0) -> List[Dict[str, Any]]:
    """Installed Ollama models with their capabilities (vision / thinking / embedding / tools)."""
    if time.time() - _CATALOG_CACHE["at"] < max_age and _CATALOG_CACHE["models"]:
        return _CATALOG_CACHE["models"]
    models: List[Dict[str, Any]] = []
    try:
        for m in getattr(ollama.list(), "models", None) or []:
            name = getattr(m, "model", None) or getattr(m, "name", None)
            if not name:
                continue
            details = getattr(m, "details", None)
            info = _model_info(name, getattr(m, "digest", "") or "")
            models.append({
                "name": name,
                "size_gb": round((getattr(m, "size", 0) or 0) / 1e9, 2),
                "parameters": getattr(details, "parameter_size", None) if details else None,
                "quantization": getattr(details, "quantization_level", None) if details else None,
                **info,
            })
    except Exception:
        models = []
    _CATALOG_CACHE.update(at=time.time(), models=models)
    return models


def chat_models(catalog: List[Dict[str, Any]]) -> List[str]:
    return [m["name"] for m in catalog if "embedding" not in m["capabilities"] or "completion" in m["capabilities"]]


def model_caps(catalog: List[Dict[str, Any]], name: str) -> List[str]:
    return next((m["capabilities"] for m in catalog if m["name"] == name), [])


def resolve_embed_model() -> Optional[str]:
    setting = get_settings().get("embed_model") or "auto"
    embedders = [m["name"] for m in get_model_catalog() if "embedding" in m["capabilities"]]
    if setting == "off":
        return None
    if setting != "auto":
        return setting if setting in embedders else None
    return embedders[0] if embedders else None


def resolve_vision_model(catalog: List[Dict[str, Any]], settings: Dict[str, Any]) -> Optional[str]:
    vision_models = [m for m in catalog if "vision" in m["capabilities"]]
    names = [m["name"] for m in vision_models]
    preferred = settings.get("vision_model") or "auto"
    if preferred != "auto" and preferred in names:
        return preferred
    if not vision_models:
        return None
    # Efficient default: a vision model already in memory (no load time), otherwise the smallest
    # general-purpose one (OCR-specialised models are poor at describing photos/charts).
    try:
        loaded = {getattr(m, "model", None) for m in (getattr(ollama.ps(), "models", None) or [])}
    except Exception:
        loaded = set()
    ranked = sorted(vision_models, key=lambda m: (m["name"] not in loaded, "ocr" in m["name"].lower(),
                                                   m.get("size_gb") or 99))
    return ranked[0]["name"]


def run_live_web_search(query: str, max_results: int = 4) -> str:
    if not query.strip():
        return ""
    snippets: List[str] = []
    if DDGS is not None:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=max_results))
                for idx, r in enumerate(results, start=1):
                    title = r.get("title", "")
                    body = r.get("body", "")
                    href = r.get("href", "")
                    snippets.append(f"[{idx}] {title} ({href})\n{body}")
        except Exception:
            pass

    if not snippets:
        try:
            resp = requests.get(
                "https://html.duckduckgo.com/html/",
                params={"q": query},
                headers={"User-Agent": "Mozilla/5.0 NadiaAI/2.5"},
                timeout=8,
            )
            soup = BeautifulSoup(resp.text, "html.parser")
            for idx, res in enumerate(soup.select(".result")[:max_results], start=1):
                title_el = res.select_one(".result__a")
                snip_el = res.select_one(".result__snippet")
                if title_el and snip_el:
                    snippets.append(
                        f"[{idx}] {title_el.get_text(' ', strip=True)}\n{snip_el.get_text(' ', strip=True)}"
                    )
        except Exception:
            pass

    return "\n\n".join(snippets)[:3500]


def _assert_public_host(hostname: str, port: int) -> None:
    """Block requests to loopback, private LAN, link-local (cloud metadata) and other non-public IPs."""
    try:
        infos = socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)
    except socket.gaierror:
        raise ValueError(f"Could not resolve host '{hostname}'")
    if not infos:
        raise ValueError(f"Could not resolve host '{hostname}'")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise ValueError("Links to local or private network addresses are not allowed")


def safe_fetch_url(url: str) -> Tuple[str, str]:
    """Fetch a public http(s) page with redirect re-validation and a size cap. Returns (final_url, text)."""
    current = url
    for _ in range(MAX_REDIRECTS + 1):
        parsed = urlparse(current)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("Only http:// and https:// links are supported")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        _assert_public_host(parsed.hostname, port)

        resp = requests.get(
            current,
            timeout=10,
            headers={"User-Agent": "Mozilla/5.0 NadiaAI/2.5"},
            allow_redirects=False,
            stream=True,
        )
        try:
            if resp.is_redirect or resp.status_code in (301, 302, 303, 307, 308):
                location = resp.headers.get("location")
                if not location:
                    raise ValueError("Redirect without a location")
                current = urljoin(current, location)
                continue
            resp.raise_for_status()
            chunks: List[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=65536):
                total += len(chunk)
                if total > MAX_URL_FETCH_BYTES:
                    raise ValueError("Page is too large to import (limit 5 MB)")
                chunks.append(chunk)
            encoding = resp.encoding or "utf-8"
            return current, b"".join(chunks).decode(encoding, errors="ignore")
        finally:
            resp.close()
    raise ValueError("Too many redirects")


# ---------------------------------------------------------------------------
# App, security middleware
# ---------------------------------------------------------------------------

KB = rag.KnowledgeBase(APP_DIR / "knowledge.db", resolve_embed_model, log)

# ---------------------------------------------------------------------------
# OCR of scanned PDFs (background, one page at a time, local vision model)
# ---------------------------------------------------------------------------

OCR_QUEUE: "queue.Queue[str]" = queue.Queue()


def _loaded_model_names() -> set:
    try:
        return {getattr(m, "model", None) for m in (getattr(ollama.ps(), "models", None) or [])}
    except Exception:
        return set()


def resolve_ocr_model(settings: Optional[Dict[str, Any]] = None) -> Optional[str]:
    settings = settings or get_settings()
    return ocr.pick_ocr_model(get_model_catalog(), settings.get("ocr_model") or "auto", _loaded_model_names())


def _set_ocr_status(item_id: str, **fields: Any) -> Optional[Dict[str, Any]]:
    with state_txn() as state:
        for item in state["library"]:
            if item.get("id") == item_id:
                item.setdefault("ocr", {}).update(fields)
                return dict(item)
    return None


def run_ocr_job(item_id: str) -> None:
    item = next((i for i in load_state()["library"] if i.get("id") == item_id), None)
    if not item or not item.get("asset") or (item.get("ocr") or {}).get("status") == "done":
        return
    path = ASSETS_DIR / Path(item["asset"]).name
    if not path.exists():
        _set_ocr_status(item_id, status="error", error="Original PDF file is missing")
        return
    settings = get_settings()
    model = resolve_ocr_model(settings)
    if not model:
        _set_ocr_status(item_id, status="error", error="No vision model installed for OCR")
        return

    pdf_bytes = path.read_bytes()
    reader = pypdf.PdfReader(BytesIO(pdf_bytes))
    page_texts = [(pg.extract_text() or "") for pg in reader.pages]
    todo = ocr.pages_needing_ocr(page_texts)
    caps = model_caps(get_model_catalog(), model)
    _set_ocr_status(item_id, status="running", done=0, total=len(todo), model=model, started_at=now_iso())
    t0 = time.perf_counter()
    failed: List[int] = []
    for n, idx in enumerate(todo, start=1):
        try:
            image = ocr.render_page_jpeg(pdf_bytes, idx)
            result = ocr.transcribe(model, image, caps, _keep_alive(settings["keep_alive"]), int(settings["num_ctx"]))
            page_texts[idx] = result["text"]
        except Exception as exc:
            failed.append(idx + 1)
            log(f"OCR failed on page {idx + 1} of {item.get('title')}: {exc}")
        _set_ocr_status(item_id, done=n)

    text = "\n\n".join(f"[Page {i + 1}]\n{t}" for i, t in enumerate(page_texts) if t.strip())
    seconds = round(time.perf_counter() - t0, 1)
    if text.strip():
        KB.add_document(item_id, item["title"], "PDF", text[:MAX_DOC_CHARS])
    with state_txn() as state:
        for it in state["library"]:
            if it.get("id") == item_id:
                it["preview"] = text[:220] if text.strip() else "(OCR found no text)"
                it["ocr"].update(status="done" if text.strip() else "error", seconds=seconds,
                                 failed_pages=failed or None,
                                 error=None if text.strip() else "No text could be read from the scanned pages")
    log(f"OCR finished for {item.get('title')}: {len(todo)} page(s) in {seconds}s with {model}")


def ocr_worker() -> None:
    while True:
        item_id = OCR_QUEUE.get()
        try:
            run_ocr_job(item_id)
        except Exception as exc:
            log(f"OCR job crashed for {item_id}: {exc}")
            _set_ocr_status(item_id, status="error", error=str(exc))


def requeue_unfinished_ocr() -> None:
    for item in load_state()["library"]:
        if (item.get("ocr") or {}).get("status") in ("queued", "running"):
            OCR_QUEUE.put(item["id"])


@asynccontextmanager
async def lifespan(_app: FastAPI):
    threading.Thread(target=KB.queue_missing, daemon=True).start()
    threading.Thread(target=ocr_worker, daemon=True, name="nadia-ocr").start()
    requeue_unfinished_ocr()
    stop = threading.Event()
    worker = threading.Thread(target=scheduler_loop, args=(stop,), daemon=True, name="nadia-scheduler")
    worker.start()
    try:
        yield
    finally:
        stop.set()


app = FastAPI(title="Nadia AI Backend", version="2.5.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-Nadia-Client"],
)


@app.middleware("http")
async def local_only_guard(request: Request, call_next):
    # 1) DNS-rebinding protection: only answer requests addressed to our own host name.
    host = (request.headers.get("host") or "").lower()
    if host not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Host not allowed"}, status_code=403)

    # 2) CSRF protection: state-changing API calls must carry our custom header (which a
    #    foreign web page can't send without a CORS preflight we reject) and, if the browser
    #    sends an Origin, it must be one of ours.
    if request.url.path.startswith("/api/") and request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if origin and origin not in ALLOWED_ORIGINS:
            return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        if request.headers.get(CLIENT_HEADER) != "1":
            return JSONResponse({"detail": "Missing client header"}, status_code=403)

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class CreateChatRequest(BaseModel):
    title: Optional[str] = "New chat"
    mode: str = "Chat"


class RenameChatRequest(BaseModel):
    title: str


class NotebookRequest(BaseModel):
    title: str
    content: str = ""


class ScheduledTaskRequest(BaseModel):
    title: str
    prompt: str
    cadence: str = "Daily"
    model: str = ""


class CustomInstructionsRequest(BaseModel):
    custom_instructions: str


class SettingsRequest(BaseModel):
    num_ctx: Optional[int] = None
    keep_alive: Optional[str] = None
    temperature: Optional[float] = None
    think: Optional[bool] = None
    embed_model: Optional[str] = None
    vision_model: Optional[str] = None
    rag_top_k: Optional[int] = None
    ocr_model: Optional[str] = None


class WarmRequest(BaseModel):
    model: str


class ChatStreamRequest(BaseModel):
    request_id: Optional[str] = None
    chat_id: Optional[str] = None
    prompt: str
    engine: str = "local"
    model: str = ""
    cloud_provider: str = "openai"
    cloud_api_key: str = ""
    cloud_base_url: str = ""
    mode: str = "Chat"            # Chat | Task | Vision
    web_search: bool = False
    use_knowledge: bool = False   # search the whole knowledge base (RAG)
    think: Optional[bool] = None  # override the settings default for reasoning models
    context_text: str = ""        # ad-hoc context (e.g. a notebook's text)
    doc_ids: List[str] = []       # attached documents (full text, or retrieved chunks if large)
    image_ids: List[str] = []     # attached images from the library
    history: List[Dict[str, str]] = []


# ---------------------------------------------------------------------------
# Basic endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health() -> Dict[str, Any]:
    installed = get_installed_ollama_models()
    return {
        "status": "ok",
        "ollama_connected": len(installed) > 0,
        "installed_models": installed,
    }


def _loaded_models() -> List[Dict[str, Any]]:
    try:
        out = []
        for m in getattr(ollama.ps(), "models", None) or []:
            out.append({
                "name": getattr(m, "model", None) or getattr(m, "name", None),
                "vram_gb": round((getattr(m, "size_vram", 0) or 0) / 1e9, 2),
                "context_length": getattr(m, "context_length", None),
                "expires_at": str(getattr(m, "expires_at", "") or ""),
            })
        return out
    except Exception:
        return []


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    catalog = get_model_catalog(max_age=5)
    settings = get_settings()
    return {
        "models": chat_models(catalog),
        "catalog": catalog,
        "loaded": _loaded_models(),
        "embed_model": resolve_embed_model(),
        "vision_model": resolve_vision_model(catalog, settings),
        "ocr_model": resolve_ocr_model(settings),
        "live": len(catalog) > 0,
    }


def _keep_alive(value: Any) -> Any:
    return -1 if str(value) in ("forever", "-1") else value


@app.post("/api/models/warm")
def warm_model(req: WarmRequest) -> Dict[str, Any]:
    """Load a model into memory ahead of the first message (same num_ctx, so no reload later)."""
    settings = get_settings()
    if req.model not in get_installed_ollama_models():
        raise HTTPException(status_code=404, detail="Model not installed")

    def _load() -> None:
        try:
            ollama.generate(model=req.model, prompt="", keep_alive=_keep_alive(settings["keep_alive"]),
                            options={"num_ctx": settings["num_ctx"]})
        except Exception as exc:
            log(f"Warm-up of {req.model} failed: {exc}")

    threading.Thread(target=_load, daemon=True).start()
    return {"warming": req.model}


@app.get("/api/settings")
def read_settings() -> Dict[str, Any]:
    return get_settings()


@app.put("/api/settings")
def update_settings(req: SettingsRequest) -> Dict[str, Any]:
    changes = {k: v for k, v in req.model_dump().items() if v is not None}
    if "num_ctx" in changes:
        changes["num_ctx"] = max(2048, min(int(changes["num_ctx"]), 262144))
    if "temperature" in changes:
        changes["temperature"] = max(0.0, min(float(changes["temperature"]), 2.0))
    if "rag_top_k" in changes:
        changes["rag_top_k"] = max(1, min(int(changes["rag_top_k"]), 20))
    with state_txn() as state:
        merged = get_settings(state)
        embed_changed = "embed_model" in changes and changes["embed_model"] != merged.get("embed_model")
        merged.update(changes)
        state["settings"] = merged
    if embed_changed:
        threading.Thread(target=KB.queue_missing, daemon=True).start()
    return merged


@app.get("/api/workspace")
def get_workspace() -> Dict[str, Any]:
    state = load_state()
    status = KB.doc_status()
    for item in state["library"]:
        info = status.get(item.get("id"))
        if info:
            item["kb"] = {"chunks": info["chunks"], "chars": info["chars"],
                          "embed_status": info["embed_status"], "embed_model": info["embed_model"]}
    state["default_instructions"] = DEFAULT_STYLE_PROMPT
    state["knowledge"] = KB.stats()
    return state


@app.post("/api/chats")
def create_chat(req: CreateChatRequest) -> Dict[str, Any]:
    chat = {
        "id": str(uuid.uuid4()),
        "title": (req.title or "New chat").strip() or "New chat",
        "mode": req.mode,
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "messages": [],
    }
    with state_txn() as state:
        state["chats"].insert(0, chat)
    return chat


@app.patch("/api/chats/{chat_id}")
def rename_chat(chat_id: str, req: RenameChatRequest) -> Dict[str, Any]:
    with state_txn() as state:
        for chat in state["chats"]:
            if chat["id"] == chat_id:
                chat["title"] = req.title.strip() or chat["title"]
                chat["updated_at"] = now_iso()
                return chat
    raise HTTPException(status_code=404, detail="Chat not found")


@app.delete("/api/chats/{chat_id}")
def delete_chat(chat_id: str) -> Dict[str, Any]:
    with state_txn() as state:
        state["chats"] = [c for c in state["chats"] if c["id"] != chat_id]
    return {"deleted": True, "id": chat_id}


def _index_notebook(nb: Dict[str, Any]) -> None:
    text = f"{nb['title']}\n\n{nb.get('content') or ''}".strip()
    KB.add_document(nb["id"], nb["title"], "Notebook", text)


@app.post("/api/notebooks")
def create_notebook(req: NotebookRequest) -> Dict[str, Any]:
    nb = {
        "id": str(uuid.uuid4()),
        "title": req.title.strip() or "Untitled Notebook",
        "content": req.content,
        "created_at": now_iso(),
        "updated_at": now_iso(),
    }
    with state_txn() as state:
        state["notebooks"].insert(0, nb)
    _index_notebook(nb)
    return nb


@app.put("/api/notebooks/{nb_id}")
def update_notebook(nb_id: str, req: NotebookRequest) -> Dict[str, Any]:
    with state_txn() as state:
        for nb in state["notebooks"]:
            if nb["id"] == nb_id:
                nb["title"] = req.title.strip() or nb["title"]
                nb["content"] = req.content
                nb["updated_at"] = now_iso()
                saved = dict(nb)
                break
        else:
            raise HTTPException(status_code=404, detail="Notebook not found")
    _index_notebook(saved)
    return saved


@app.delete("/api/notebooks/{nb_id}")
def delete_notebook(nb_id: str) -> Dict[str, Any]:
    with state_txn() as state:
        state["notebooks"] = [n for n in state["notebooks"] if n["id"] != nb_id]
    KB.delete_document(nb_id)
    return {"deleted": True}


@app.post("/api/customize")
def save_customize(req: CustomInstructionsRequest) -> Dict[str, Any]:
    with state_txn() as state:
        state["custom_instructions"] = req.custom_instructions.strip()
        value = state["custom_instructions"]
    return {"custom_instructions": value}


# ---------------------------------------------------------------------------
# Library: uploads, URLs, image assets, knowledge base
# ---------------------------------------------------------------------------

MAX_DOC_CHARS = 2_000_000


async def read_upload_capped(file: UploadFile) -> bytes:
    chunks: List[bytes] = []
    total = 0
    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="File is too large (limit 25 MB)")
        chunks.append(chunk)
    return b"".join(chunks)


@app.post("/api/context/extract")
async def extract_context(
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    new_items: List[Dict[str, Any]] = []
    to_index: List[Tuple[str, str, str, str]] = []
    doc_ids: List[str] = []
    image_ids: List[str] = []
    sources: List[str] = []

    if file is not None:
        raw_bytes = await read_upload_capped(file)
        display_name = file.filename or "upload"
        ext = Path(display_name).suffix.lower()
        sources.append(display_name)
        item_id = str(uuid.uuid4())

        if ext == ".pdf":
            try:
                reader = pypdf.PdfReader(BytesIO(raw_bytes))
                pages = [(page.extract_text() or "") for page in reader.pages]
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Could not read this PDF: {exc}")
            extracted = "\n\n".join(f"[Page {i + 1}]\n{t}" for i, t in enumerate(pages) if t.strip())
            scanned = ocr.pages_needing_ocr(pages)
            item: Dict[str, Any] = {"id": item_id, "type": "PDF", "title": display_name,
                                    "preview": extracted[:220], "pages": len(pages), "created_at": now_iso()}
            # Keep the original so it can be OCR'd (and re-OCR'd after a restart).
            ASSETS_DIR.mkdir(parents=True, exist_ok=True)
            (ASSETS_DIR / f"{item_id}.pdf").write_bytes(raw_bytes)
            item.update(asset=f"{item_id}.pdf", mime="application/pdf")
            if scanned:
                if not resolve_ocr_model():
                    if not extracted.strip():
                        (ASSETS_DIR / f"{item_id}.pdf").unlink(missing_ok=True)
                        raise HTTPException(
                            status_code=422,
                            detail="This PDF is scanned and OCR is unavailable: install a vision model "
                                   "(e.g. `ollama pull qwen3-vl:2b`) or turn OCR on in Settings.",
                        )
                else:
                    item["ocr"] = {"status": "queued", "done": 0, "total": len(scanned)}
                    if not extracted.strip():
                        item["preview"] = f"Scanned PDF · reading {len(scanned)} page(s) with OCR…"
            if extracted.strip() and not item.get("ocr"):
                to_index.append((item_id, display_name, "PDF", extracted))
            new_items.append(item)
            doc_ids.append(item_id)
        elif ext in IMAGE_TYPES:
            ASSETS_DIR.mkdir(parents=True, exist_ok=True)
            fname = f"{item_id}{ext}"
            (ASSETS_DIR / fname).write_bytes(raw_bytes)
            new_items.append({"id": item_id, "type": "Image", "title": display_name,
                              "preview": "Image asset attached to workspace",
                              "asset": fname, "mime": IMAGE_TYPES[ext], "created_at": now_iso()})
            image_ids.append(item_id)
        elif ext in TEXT_TYPES or not ext:
            decoded = raw_bytes.decode("utf-8", errors="ignore")
            to_index.append((item_id, display_name, "Document", decoded))
            new_items.append({"id": item_id, "type": "Document", "title": display_name,
                              "preview": decoded[:220], "created_at": now_iso()})
            doc_ids.append(item_id)
        else:
            raise HTTPException(
                status_code=415,
                detail="Unsupported file type. Use PDF, PNG/JPG/WEBP/GIF, or TXT/MD/CSV/JSON.",
            )

    if url and url.strip():
        clean_url = url.strip()
        try:
            final_url, html = safe_fetch_url(clean_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except requests.RequestException as exc:
            raise HTTPException(status_code=400, detail=f"Could not fetch that link: {exc}")
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "noscript", "nav", "footer"]):
            tag.decompose()
        title = (soup.title.get_text(" ", strip=True) if soup.title else "") or final_url
        blocks = [p.get_text(" ", strip=True) for p in soup.find_all(["p", "h1", "h2", "h3", "h4", "li", "td"])]
        page_text = "\n".join([line for line in blocks if line])
        if not page_text:
            raise HTTPException(status_code=422, detail="No readable text found on that page.")
        item_id = str(uuid.uuid4())
        to_index.append((item_id, title[:200], "Web URL", f"{title}\n{final_url}\n\n{page_text}"))
        new_items.append({"id": item_id, "type": "Web URL", "title": title[:200], "url": final_url,
                          "preview": page_text[:220], "created_at": now_iso()})
        doc_ids.append(item_id)
        sources.append(final_url)

    for item_id, title, kind, text in to_index:
        KB.add_document(item_id, title, kind, text[:MAX_DOC_CHARS])

    if new_items:
        with state_txn() as state:
            for it in reversed(new_items):
                state["library"].insert(0, it)
        for it in new_items:
            if (it.get("ocr") or {}).get("status") == "queued":
                OCR_QUEUE.put(it["id"])

    return {"doc_ids": doc_ids, "image_ids": image_ids, "items": new_items, "sources": sources}


@app.get("/api/library/{item_id}/file")
def get_library_file(item_id: str):
    state = load_state()
    for item in state["library"]:
        if item.get("id") == item_id and item.get("asset"):
            path = (ASSETS_DIR / item["asset"]).resolve()
            if path.parent != ASSETS_DIR.resolve() or not path.exists():
                break
            return FileResponse(path, media_type=item.get("mime") or "application/octet-stream")
    raise HTTPException(status_code=404, detail="File not found")


@app.delete("/api/library/{item_id}")
def delete_library_item(item_id: str) -> Dict[str, Any]:
    removed_asset: Optional[str] = None
    with state_txn() as state:
        keep = []
        for item in state["library"]:
            if item.get("id") == item_id:
                removed_asset = item.get("asset")
            else:
                keep.append(item)
        state["library"] = keep
    KB.delete_document(item_id)
    if removed_asset:
        try:
            (ASSETS_DIR / Path(removed_asset).name).unlink(missing_ok=True)
        except OSError:
            pass
    return {"deleted": True}


@app.get("/api/knowledge")
def knowledge_stats() -> Dict[str, Any]:
    return KB.stats()


@app.get("/api/knowledge/search")
def knowledge_search(q: str, k: int = 6) -> Dict[str, Any]:
    t0 = time.perf_counter()
    hits = KB.search(q, k=max(1, min(k, 20)))
    return {"results": hits, "ms": round((time.perf_counter() - t0) * 1000, 1)}


@app.post("/api/knowledge/reindex")
def knowledge_reindex() -> Dict[str, Any]:
    return {"queued": KB.reembed_all()}


def library_images(state: Dict[str, Any], image_ids: List[str]) -> List[Tuple[bytes, str]]:
    out: List[Tuple[bytes, str]] = []
    wanted = list(dict.fromkeys(image_ids))[:4]
    by_id = {i.get("id"): i for i in state.get("library", [])}
    for iid in wanted:
        item = by_id.get(iid)
        if item and item.get("type") == "Image" and item.get("asset"):
            path = ASSETS_DIR / Path(item["asset"]).name
            if path.exists():
                out.append((path.read_bytes(), item.get("mime") or "image/png"))
    return out


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------

def build_instructions(state: Dict[str, Any], mode: str, web_context: str = "",
                       context_block: str = "") -> str:
    today_str = datetime.now().strftime("%B %d, %Y")
    custom = (state.get("custom_instructions") or "").strip()
    text = (
        f"{custom or DEFAULT_STYLE_PROMPT}\n"
        f"Today's date is {today_str}. "
        "Keep every response short, crisp, elegant, and direct (3–6 concise bullet points or "
        "2 short paragraphs max unless the user asks for a long output). "
        "Write maths and formulas in plain text (e.g. 165 × 2,500 = 412,500), never LaTeX."
    )
    if mode == "Task":
        text += "\nTask mode: provide a tight, numbered action checklist."
    elif mode == "Vision":
        text += ("\nVision mode: study the attached image(s) carefully. Describe what matters, transcribe "
                 "any visible text exactly, read tables and charts precisely, and answer the user's question.")
    if web_context:
        text += "\n\nLive Web Context:\n" + web_context
    if context_block:
        text += "\n\n" + context_block
    return text


def build_rag_context(req: "ChatStreamRequest", settings: Dict[str, Any]) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any]]:
    """Assemble attached documents / knowledge-base chunks into a numbered, citable context block."""
    t0 = time.perf_counter()
    # Rough budget: ~3 chars per token, use at most ~55% of the context window for reference material.
    budget = max(4000, int(settings["num_ctx"] * 3 * 0.55))
    top_k = int(settings.get("rag_top_k", 6))
    entries: List[Dict[str, Any]] = []
    full_docs: set = set()
    seen_chunks: set = set()
    method = None

    docs = KB.get_documents(req.doc_ids) if req.doc_ids else []
    if docs:
        if sum(d["chars"] for d in docs) <= budget * 0.8:
            for d in docs:  # small enough: give the model the whole document
                entries.append({"doc_id": d["id"], "title": d["title"], "type": d["type"],
                                "text": d["text"], "part": None})
                full_docs.add(d["id"])
            method = "full document"
        else:  # too big: retrieve the most relevant chunks from just these documents
            for hit in KB.search(req.prompt, doc_ids=[d["id"] for d in docs], k=top_k):
                seen_chunks.add(hit["id"])
                entries.append({"doc_id": hit["doc_id"], "title": hit["title"], "type": hit["type"],
                                "text": hit["text"], "part": hit["ord"] + 1, "score": hit["score"]})
                method = hit["method"]

    # An image question in Vision mode is about the picture, not the document library.
    if req.use_knowledge and not (req.mode == "Vision" and req.image_ids):
        for hit in KB.search(req.prompt, k=top_k):
            if hit["id"] in seen_chunks or hit["doc_id"] in full_docs:
                continue
            entries.append({"doc_id": hit["doc_id"], "title": hit["title"], "type": hit["type"],
                            "text": hit["text"], "part": hit["ord"] + 1, "score": hit["score"]})
            method = hit["method"]

    blocks: List[str] = []
    sources: List[Dict[str, Any]] = []
    used = 0
    for e in entries:
        remaining = budget - used
        if remaining < 300:
            break
        text = e["text"][:remaining]
        n = len(sources) + 1
        label = f"{e['title']}" + (f" (part {e['part']})" if e["part"] else "")
        blocks.append(f"[{n}] {label}\n{text}")
        used += len(text)
        sources.append({"n": n, "doc_id": e["doc_id"], "title": e["title"], "type": e["type"],
                        "part": e["part"], "snippet": e["text"][:260], "score": e.get("score")})

    extra = (req.context_text or "").strip()
    if extra and budget - used > 300:
        blocks.append(f"[Reference]\n{extra[:budget - used]}")

    block = ""
    if sources:
        block = ("Sources (use them when relevant and cite like [1]; if they don't contain the answer, say so):\n\n"
                 + "\n\n".join(blocks))
    elif blocks:
        block = "Reference Context:\n" + "\n\n".join(blocks)
    rag_info = {"chunks": len(sources), "method": method,
                "ms": round((time.perf_counter() - t0) * 1000, 1)} if (req.doc_ids or req.use_knowledge) else {}
    return block, sources, rag_info


def clean_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    msgs = [
        {"role": m["role"], "content": m["content"]}
        for m in history[-8:]
        if m.get("role") in ("user", "assistant") and m.get("content")
    ]
    # Providers such as Anthropic require the conversation to start with a user turn.
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def persist_turn(chat_id: Optional[str], prompt: str, final_text: str, mode: str,
                 title: Optional[str] = None, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    with state_txn() as state:
        target_chat = None
        if chat_id:
            target_chat = next((c for c in state["chats"] if c["id"] == chat_id), None)

        if target_chat is None:
            target_chat = {
                "id": chat_id or str(uuid.uuid4()),
                "title": title or prompt.strip()[:36] or "New chat",
                "mode": mode,
                "created_at": now_iso(),
                "updated_at": now_iso(),
                "messages": [],
            }
            state["chats"].insert(0, target_chat)
        elif not title and (not target_chat.get("messages") or target_chat.get("title") == "New chat"):
            target_chat["title"] = prompt.strip()[:36] or target_chat["title"]

        target_chat["messages"].append({"role": "user", "content": prompt, "ts": now_iso()})
        assistant = {"role": "assistant", "content": final_text, "ts": now_iso()}
        assistant.update({k: v for k, v in (meta or {}).items() if v})
        target_chat["messages"].append(assistant)
        target_chat["updated_at"] = now_iso()
        state["chats"].sort(key=lambda c: c.get("updated_at", ""), reverse=True)
        return dict(target_chat)


# Each streamer yields ("token" | "thinking" | "usage", payload) events.

def stream_cloud_openai_compatible(base_url: str, api_key: str, model: str,
                                   messages: List[Dict[str, Any]], temperature: float):
    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload: Dict[str, Any] = {"model": model, "messages": messages, "stream": True,
                               "temperature": temperature, "stream_options": {"include_usage": True}}

    resp = requests.post(endpoint, headers=headers, json=payload, stream=True, timeout=60)
    if resp.status_code == 400 and "stream_options" in resp.text:
        resp.close()  # some OpenAI-compatible servers don't support usage reporting
        payload.pop("stream_options")
        resp = requests.post(endpoint, headers=headers, json=payload, stream=True, timeout=60)
    with resp:
        if resp.status_code >= 400:
            raise RuntimeError(f"Provider returned {resp.status_code}: {resp.text[:300]}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data: "):
                continue
            data_str = raw_line[6:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except Exception:
                continue
            usage = chunk.get("usage")
            if usage:
                yield "usage", {"prompt_tokens": usage.get("prompt_tokens"),
                                "output_tokens": usage.get("completion_tokens")}
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta", {}) or {}
                if delta.get("reasoning_content"):
                    yield "thinking", delta["reasoning_content"]
                if delta.get("content"):
                    yield "token", delta["content"]


def stream_cloud_anthropic(api_key: str, model: str, system_prompt: str,
                           messages: List[Dict[str, Any]], temperature: float):
    headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01", "Content-Type": "application/json"}
    payload = {"model": model, "max_tokens": 4096, "system": system_prompt, "messages": messages,
               "stream": True, "temperature": min(temperature, 1.0)}
    usage: Dict[str, Any] = {}
    with requests.post("https://api.anthropic.com/v1/messages", headers=headers,
                       json=payload, stream=True, timeout=60) as resp:
        if resp.status_code >= 400:
            raise RuntimeError(f"Anthropic returned {resp.status_code}: {resp.text[:300]}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or not raw_line.startswith("data: "):
                continue
            try:
                evt = json.loads(raw_line[6:])
            except Exception:
                continue
            etype = evt.get("type")
            if etype == "message_start":
                u = (evt.get("message") or {}).get("usage") or {}
                usage["prompt_tokens"] = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
            elif etype == "content_block_delta":
                delta = evt.get("delta", {})
                if delta.get("type") == "thinking_delta" and delta.get("thinking"):
                    yield "thinking", delta["thinking"]
                elif delta.get("text"):
                    yield "token", delta["text"]
            elif etype == "message_delta":
                u = evt.get("usage") or {}
                if u.get("output_tokens") is not None:
                    usage["output_tokens"] = u["output_tokens"]
            elif etype == "error":
                raise RuntimeError(evt.get("error", {}).get("message", "Anthropic stream error"))
    if usage:
        yield "usage", usage


def stream_ollama(model: str, messages: List[Dict[str, Any]], settings: Dict[str, Any],
                  think: Optional[bool], caps: List[str]):
    kwargs: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": _keep_alive(settings["keep_alive"]),
        "options": {"num_ctx": int(settings["num_ctx"]), "temperature": float(settings["temperature"])},
    }
    if "thinking" in caps:
        kwargs["think"] = bool(settings["think"] if think is None else think)
    for chunk in ollama.chat(**kwargs):
        msg = getattr(chunk, "message", None)
        if msg is not None:
            if getattr(msg, "thinking", None):
                yield "thinking", msg.thinking
            if getattr(msg, "content", None):
                yield "token", msg.content
        if getattr(chunk, "done", False):
            ns = 1e9
            yield "usage", {
                "prompt_tokens": getattr(chunk, "prompt_eval_count", None),
                "output_tokens": getattr(chunk, "eval_count", None),
                "gen_seconds": (getattr(chunk, "eval_duration", 0) or 0) / ns or None,
                "prompt_seconds": (getattr(chunk, "prompt_eval_duration", 0) or 0) / ns or None,
                "load_seconds": (getattr(chunk, "load_duration", 0) or 0) / ns or None,
            }


def ollama_messages(instructions: str, history: List[Dict[str, str]], prompt: str,
                    images: List[Tuple[bytes, str]]) -> List[Dict[str, Any]]:
    user_msg: Dict[str, Any] = {"role": "user", "content": prompt}
    if images:
        user_msg["images"] = [img[0] for img in images]
    return [{"role": "system", "content": instructions}, *history, user_msg]


def pick_local_model(requested: str) -> str:
    installed = get_installed_ollama_models()
    if not installed:
        raise RuntimeError("No local Ollama models found. Make sure Ollama is running.")
    requested = (requested or "").strip()
    return requested if requested in installed else installed[0]


def build_stats(usage: Dict[str, Any], t0: float, t_first: Optional[float], t_end: float,
                out_chars: int, base: Dict[str, Any]) -> Dict[str, Any]:
    out_tokens = usage.get("output_tokens")
    estimated = out_tokens is None
    if estimated:
        out_tokens = max(1, round(out_chars / 4)) if out_chars else 0
    prompt_tokens = usage.get("prompt_tokens")
    gen_s = usage.get("gen_seconds") or ((t_end - t_first) if t_first else None)
    stats = dict(base)
    stats.update({
        "prompt_tokens": prompt_tokens,
        "output_tokens": out_tokens,
        "total_tokens": (prompt_tokens or 0) + (out_tokens or 0),
        "tokens_per_second": round(out_tokens / gen_s, 1) if gen_s and out_tokens else None,
        "prompt_tokens_per_second": (round(prompt_tokens / usage["prompt_seconds"], 1)
                                     if prompt_tokens and usage.get("prompt_seconds") else None),
        "ttft_ms": round((t_first - t0) * 1000) if t_first else None,
        "total_ms": round((t_end - t0) * 1000),
        "load_ms": round(usage["load_seconds"] * 1000) if usage.get("load_seconds") else None,
        "estimated": estimated,
    })
    return stats


def sse(payload: Dict[str, Any]) -> str:
    return f"data: {json.dumps(payload)}\n\n"


CANCELLED: set = set()


@app.post("/api/chat/stop/{request_id}")
def stop_chat(request_id: str) -> Dict[str, Any]:
    CANCELLED.add(request_id)
    return {"stopping": True}


@app.post("/api/chat/stream")
def stream_chat(req: ChatStreamRequest) -> StreamingResponse:
    t0 = time.perf_counter()
    state = load_state()
    settings = get_settings(state)
    history = clean_history(req.history)
    images = library_images(state, req.image_ids)
    rid = req.request_id or str(uuid.uuid4())

    def event_generator():
        collected: List[str] = []
        thinking: List[str] = []
        usage: Dict[str, Any] = {}
        t_first: Optional[float] = None
        token_iter = None
        stopped = False
        sources: List[Dict[str, Any]] = []
        base: Dict[str, Any] = {"engine": req.engine, "mode": req.mode}

        def finish_meta() -> Dict[str, Any]:
            stats = build_stats(usage, t0, t_first, time.perf_counter(), len("".join(collected)), base)
            stats["stopped"] = stopped
            return {"stats": stats, "sources": sources, "thinking": "".join(thinking)[:20000]}

        try:
            web_context = ""
            if req.web_search:
                yield sse({"status": "Searching live web...", "done": False})
                web_context = run_live_web_search(req.prompt, max_results=4)
                base["web_search"] = True

            if req.doc_ids:
                waited = time.perf_counter()
                while time.perf_counter() - waited < 900:
                    pending = [i for i in load_state()["library"]
                               if i.get("id") in req.doc_ids
                               and (i.get("ocr") or {}).get("status") in ("queued", "running")]
                    if not pending or rid in CANCELLED:
                        break
                    o = pending[0]["ocr"]
                    yield sse({"status": f"Reading scanned PDF “{pending[0]['title']}” — page "
                                         f"{min(o.get('done', 0) + 1, o.get('total', 1))} of {o.get('total', '?')}…",
                               "done": False})
                    time.sleep(1.0)
                if rid in CANCELLED:
                    raise RuntimeError("Stopped while reading the scanned PDF.")

            if req.doc_ids or req.use_knowledge:
                yield sse({"status": "Searching your knowledge base...", "done": False})
            context_block, sources, rag_info = build_rag_context(req, settings)
            if rag_info:
                base["rag"] = rag_info
            if sources:
                yield sse({"sources": sources, "done": False})

            instructions = build_instructions(state, req.mode, web_context, context_block)

            if req.engine == "cloud":
                if not req.cloud_api_key.strip():
                    raise RuntimeError("Please enter your Cloud API Key in the model selector first.")
                if not req.model.strip():
                    raise RuntimeError("Please specify a Cloud Model name.")
                base.update(model=req.model.strip(), provider=req.cloud_provider)
                temp = float(settings["temperature"])

                if req.cloud_provider == "anthropic":
                    content: Any = req.prompt
                    if images:
                        content = [{"type": "image", "source": {
                            "type": "base64", "media_type": mime,
                            "data": base64.b64encode(raw).decode("ascii")}} for raw, mime in images]
                        content.append({"type": "text", "text": req.prompt})
                    token_iter = stream_cloud_anthropic(
                        req.cloud_api_key.strip(), req.model.strip(), instructions,
                        history + [{"role": "user", "content": content}], temp)
                else:
                    msgs: List[Dict[str, Any]] = [{"role": "system", "content": instructions}, *history]
                    if images:
                        parts: List[Dict[str, Any]] = [{"type": "text", "text": req.prompt}]
                        parts += [{"type": "image_url", "image_url": {
                            "url": f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"}}
                            for raw, mime in images]
                        msgs.append({"role": "user", "content": parts})
                    else:
                        msgs.append({"role": "user", "content": req.prompt})
                    token_iter = stream_cloud_openai_compatible(
                        req.cloud_base_url.strip() or "https://api.openai.com/v1",
                        req.cloud_api_key.strip(), req.model.strip(), msgs, temp)
            else:
                catalog = get_model_catalog()
                chosen = pick_local_model(req.model)
                if (images or req.mode == "Vision") and "vision" not in model_caps(catalog, chosen):
                    vision = resolve_vision_model(catalog, settings)
                    if not vision:
                        raise RuntimeError("This needs a vision model. Install one, e.g. `ollama pull qwen3-vl:2b`.")
                    base["routed_from"] = chosen
                    chosen = vision
                    yield sse({"status": f"Using vision model {chosen}…", "done": False})
                caps = model_caps(catalog, chosen)
                base.update(model=chosen, provider="ollama", context_window=int(settings["num_ctx"]),
                            images=len(images) or None)
                if "thinking" in caps:
                    base["thinking"] = bool(settings["think"] if req.think is None else req.think)
                token_iter = stream_ollama(chosen, ollama_messages(instructions, history, req.prompt, images),
                                           settings, req.think, caps)

            for kind, payload in token_iter:
                if rid in CANCELLED:
                    stopped = True
                    break
                if kind == "usage":
                    usage.update({k: v for k, v in payload.items() if v is not None})
                    continue
                if t_first is None:
                    t_first = time.perf_counter()
                if kind == "thinking":
                    thinking.append(payload)
                    yield sse({"thinking": payload, "done": False})
                else:
                    collected.append(payload)
                    yield sse({"token": payload, "done": False})

            final_text = "".join(collected) or ("(Stopped.)" if stopped else "(No response returned.)")
            meta = finish_meta()
            saved_chat = persist_turn(req.chat_id, req.prompt, final_text, req.mode, meta=meta)
            yield sse({"token": "", "done": True, "chat_id": saved_chat["id"],
                       "chat_title": saved_chat["title"], "stats": meta["stats"]})

        except GeneratorExit:
            # Client went away mid-answer: keep what was generated so far.
            if collected:
                stopped = True
                persist_turn(req.chat_id, req.prompt, "".join(collected), req.mode, meta=finish_meta())
            raise
        except Exception as exc:
            yield sse({"error": str(exc), "done": True})
        finally:
            CANCELLED.discard(rid)
            if token_iter is not None and hasattr(token_iter, "close"):
                try:
                    token_iter.close()  # closes the HTTP stream so Ollama/provider stops generating
                except Exception:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------------------
# Scheduled prompts (run automatically with the local Ollama model)
# ---------------------------------------------------------------------------

def compute_next_run(cadence: str, from_time: Optional[datetime] = None) -> Optional[str]:
    interval = CADENCE_INTERVALS.get(cadence)
    if not interval:
        return None
    return ((from_time or now_utc()) + interval).isoformat()


RUNNING_TASKS: set = set()
RUNNING_LOCK = threading.Lock()


def run_scheduled_task(task_id: str) -> None:
    with RUNNING_LOCK:
        if task_id in RUNNING_TASKS:
            return
        RUNNING_TASKS.add(task_id)
    try:
        state = load_state()
        settings = get_settings(state)
        task = next((t for t in state["scheduled"] if t["id"] == task_id), None)
        if task is None:
            return
        status = "ok"
        chat_id = task.get("chat_id")
        try:
            t0 = time.perf_counter()
            model = pick_local_model(task.get("model", ""))
            caps = model_caps(get_model_catalog(), model)
            usage: Dict[str, Any] = {}
            parts: List[str] = []
            t_first = None
            for kind, payload in stream_ollama(model, ollama_messages(build_instructions(state, "Chat"), [],
                                                                      task["prompt"], []), settings, None, caps):
                if kind == "usage":
                    usage.update({k: v for k, v in payload.items() if v is not None})
                elif kind == "token":
                    t_first = t_first or time.perf_counter()
                    parts.append(payload)
            stats = build_stats(usage, t0, t_first, time.perf_counter(), len("".join(parts)),
                                {"engine": "local", "provider": "ollama", "model": model, "scheduled": True,
                                 "context_window": int(settings["num_ctx"])})
            saved = persist_turn(chat_id, task["prompt"], "".join(parts) or "(No response returned.)", "Chat",
                                 title=f"Scheduled: {task['title']}"[:60], meta={"stats": stats})
            chat_id = saved["id"]
        except Exception as exc:
            status = f"error: {exc}"
            log(f"Scheduled task '{task.get('title')}' failed: {exc}")

        with state_txn() as st:
            for t in st["scheduled"]:
                if t["id"] == task_id:
                    t["last_run"] = now_iso()
                    t["last_status"] = status
                    t["chat_id"] = chat_id
                    t["next_run"] = compute_next_run(t.get("cadence", ""))
    finally:
        with RUNNING_LOCK:
            RUNNING_TASKS.discard(task_id)


def scheduler_loop(stop: threading.Event) -> None:
    log("Scheduler started (checks every 60s).")
    delay = 5  # first check shortly after startup, then once a minute
    while not stop.wait(timeout=delay):
        delay = 60
        try:
            due: List[str] = []
            now = now_utc()
            for t in load_state().get("scheduled", []):
                nr = t.get("next_run")
                if not nr:
                    continue
                try:
                    if datetime.fromisoformat(nr) <= now:
                        due.append(t["id"])
                except ValueError:
                    continue
            for task_id in due:
                run_scheduled_task(task_id)
        except Exception as exc:
            log(f"Scheduler error: {exc}")


@app.post("/api/scheduled")
def create_scheduled(req: ScheduledTaskRequest) -> Dict[str, Any]:
    item = {
        "id": str(uuid.uuid4()),
        "title": req.title.strip() or "Scheduled Prompt",
        "prompt": req.prompt.strip(),
        "cadence": req.cadence,
        "model": req.model.strip(),
        "created_at": now_iso(),
        "next_run": compute_next_run(req.cadence),
        "last_run": None,
        "last_status": None,
        "chat_id": None,
    }
    with state_txn() as state:
        state["scheduled"].insert(0, item)
    return item


@app.post("/api/scheduled/{task_id}/run")
def run_scheduled_now(task_id: str) -> Dict[str, Any]:
    if not any(t["id"] == task_id for t in load_state()["scheduled"]):
        raise HTTPException(status_code=404, detail="Scheduled prompt not found")
    threading.Thread(target=run_scheduled_task, args=(task_id,), daemon=True).start()
    return {"started": True}


@app.delete("/api/scheduled/{task_id}")
def delete_scheduled(task_id: str) -> Dict[str, Any]:
    with state_txn() as state:
        state["scheduled"] = [t for t in state["scheduled"] if t["id"] != task_id]
    return {"deleted": True}


# ---------------------------------------------------------------------------
# Static frontend + launcher
# ---------------------------------------------------------------------------

frontend_dir = resolve_frontend_dir()
log(f"Frontend directory: {frontend_dir} (exists={frontend_dir.exists()})")
log(f"Workspace data file: {DATA_FILE}")
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


def open_app_window() -> None:
    url = f"http://127.0.0.1:{PORT}"
    candidates: List[str] = []
    if sys.platform.startswith("win"):
        candidates = [
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        ]
    elif sys.platform == "darwin":
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ]
    browser = next((p for p in candidates if Path(p).exists()), None)
    if browser:
        subprocess.Popen([browser, f"--app={url}", "--window-size=1280,820"])
    else:
        webbrowser.open(url)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    log(f"Starting server at http://127.0.0.1:{PORT} ...")
    if os.environ.get("NADIA_NO_BROWSER") != "1":
        threading.Timer(2.0, open_app_window).start()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
