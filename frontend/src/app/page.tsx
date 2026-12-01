"use client";

import React, { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  BookOpen,
  CalendarClock,
  Check,
  ChevronDown,
  Cloud,
  Copy,
  Cpu,
  FileText,
  FolderKanban,
  Globe,
  Image as ImageIcon,
  KeyRound,
  LayoutGrid,
  Lightbulb,
  Menu,
  Mic,
  MicOff,
  Moon,
  Plus,
  Search,
  Send,
  Settings,
  SlidersHorizontal,
  Sparkles,
  SquarePen,
  Sun,
  Trash2,
  Video,
  X,
  Brain,
  Database,
  ScanText,
  Eye,
  Square,
} from "lucide-react";
import {
  Attachment,
  AttachmentChips,
  Message,
  MsgSource,
  NadiaLogo,
  Reasoning,
  SourcesList,
  StatsInfo,
} from "./components";

// Empty = same origin (packaged app). For `pnpm dev`, set NEXT_PUBLIC_API_BASE=http://127.0.0.1:8000
const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";

// Every call carries X-Nadia-Client so the backend can reject cross-site (CSRF) requests.
function apiFetch(path: string, init: RequestInit = {}) {
  const headers = new Headers(init.headers);
  headers.set("X-Nadia-Client", "1");
  return fetch(`${API_BASE}${path}`, { ...init, headers });
}

async function errorMessage(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (body?.detail) return String(body.detail);
  } catch {}
  return `Request failed (${res.status})`;
}

function MarkdownMessage({ text }: { text: string }) {
  return (
    <div className="md-body">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          a: ({ node: _node, ...props }) => (
            <a {...props} target="_blank" rel="noopener noreferrer" />
          ),
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}

type CatalogModel = {
  name: string;
  capabilities: string[];
  context_length?: number | null;
  size_gb?: number;
  parameters?: string | null;
  quantization?: string | null;
};

type LoadedModel = { name: string; vram_gb: number; context_length?: number | null };

type AppSettings = {
  num_ctx: number;
  keep_alive: string;
  temperature: number;
  think: boolean;
  embed_model: string;
  vision_model: string;
  rag_top_k: number;
  ocr_model: string;
};

type KnowledgeStats = {
  documents: number;
  chunks: number;
  embedded_chunks: number;
  embed_model: string | null;
  pending: number;
};

type ChatThread = {
  id: string;
  title: string;
  mode: string;
  created_at: string;
  updated_at: string;
  messages: Message[];
};

type NotebookItem = {
  id: string;
  title: string;
  content: string;
  created_at: string;
  updated_at: string;
};

type LibraryItem = {
  id: string;
  type: string;
  title: string;
  preview: string;
  asset?: string;
  mime?: string;
  url?: string;
  kb?: { chunks: number; chars: number; embed_status: string; embed_model: string | null };
  pages?: number;
  ocr?: {
    status: "queued" | "running" | "done" | "error";
    done?: number;
    total?: number;
    model?: string;
    seconds?: number;
    error?: string | null;
    failed_pages?: number[] | null;
  };
  created_at: string;
};

type ScheduledTask = {
  id: string;
  title: string;
  prompt: string;
  cadence: string;
  created_at: string;
  next_run?: string | null;
  last_run?: string | null;
  last_status?: string | null;
  chat_id?: string | null;
};

type CloudPreset = {
  id: string;
  name: string;
  baseUrl: string;
  defaultModel: string;
  placeholderKey: string;
};

const CLOUD_PRESETS: CloudPreset[] = [
  {
    id: "openai",
    name: "OpenAI",
    baseUrl: "https://api.openai.com/v1",
    defaultModel: "gpt-4o-mini",
    placeholderKey: "sk-...",
  },
  {
    id: "deepseek",
    name: "DeepSeek",
    baseUrl: "https://api.deepseek.com/v1",
    defaultModel: "deepseek-chat",
    placeholderKey: "sk-...",
  },
  {
    id: "gemini",
    name: "Google Gemini",
    baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai",
    defaultModel: "gemini-2.5-flash",
    placeholderKey: "AIza...",
  },
  {
    id: "anthropic",
    name: "Anthropic Claude",
    baseUrl: "https://api.anthropic.com/v1",
    defaultModel: "claude-sonnet-5-5",
    placeholderKey: "sk-ant-...",
  },
  {
    id: "openrouter",
    name: "OpenRouter (Any Model)",
    baseUrl: "https://openrouter.ai/api/v1",
    defaultModel: "openai/gpt-4o-mini",
    placeholderKey: "sk-or-...",
  },
  {
    id: "groq",
    name: "Groq",
    baseUrl: "https://api.groq.com/openai/v1",
    defaultModel: "llama-3.3-70b-versatile",
    placeholderKey: "gsk_...",
  },
  {
    id: "custom",
    name: "Custom OpenAI-Compatible",
    baseUrl: "https://api.example.com/v1",
    defaultModel: "model-name",
    placeholderKey: "Enter API key...",
  },
];

function cleanDisplayText(raw: string): string {
  return raw
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/\*\*+/g, "")
    .replace(/^\s*[\*\-]\s+/gm, "• ")
    .replace(/`{1,3}/g, "")
    .trim();
}

export default function NadiaWorkspace() {
  const [darkMode, setDarkMode] = useState(true);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [activeNav, setActiveNav] = useState<string>("chat");
  const [searchQuery, setSearchQuery] = useState("");
  const [showSearch, setShowSearch] = useState(false);

  const [ollamaOnline, setOllamaOnline] = useState(false);
  const [localModels, setLocalModels] = useState<string[]>([]);

  const [engine, setEngine] = useState<"local" | "cloud">("local");
  const [selectedLocalModel, setSelectedLocalModel] = useState<string>("Auto");
  const [cloudProvider, setCloudProvider] = useState<string>("openai");
  const [cloudBaseUrl, setCloudBaseUrl] = useState<string>(CLOUD_PRESETS[0].baseUrl);
  const [cloudModel, setCloudModel] = useState<string>(CLOUD_PRESETS[0].defaultModel);
  const [cloudApiKey, setCloudApiKey] = useState<string>("");
  const [engineModalOpen, setEngineModalOpen] = useState(false);

  const [chats, setChats] = useState<ChatThread[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [notebooks, setNotebooks] = useState<NotebookItem[]>([]);
  const [activeNotebook, setActiveNotebook] = useState<NotebookItem | null>(null);
  const [library, setLibrary] = useState<LibraryItem[]>([]);
  const [scheduled, setScheduled] = useState<ScheduledTask[]>([]);
  const [customInstructions, setCustomInstructions] = useState<string>("");
  const [defaultInstructions, setDefaultInstructions] = useState<string>("");
  const [customSavedToast, setCustomSavedToast] = useState(false);

  const [chatMode, setChatMode] = useState<"Chat" | "Task" | "Vision">("Chat");
  const [useKnowledge, setUseKnowledge] = useState<boolean>(false);
  const [thinkOn, setThinkOn] = useState<boolean>(false);
  const [catalog, setCatalog] = useState<CatalogModel[]>([]);
  const [loadedModels, setLoadedModels] = useState<LoadedModel[]>([]);
  const [autoVisionModel, setAutoVisionModel] = useState<string>("");
  const [autoOcrModel, setAutoOcrModel] = useState<string>("");
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [knowledge, setKnowledge] = useState<KnowledgeStats | null>(null);
  const [streamingThinking, setStreamingThinking] = useState("");
  const [streamingStatus, setStreamingStatus] = useState("");
  const [streamingSources, setStreamingSources] = useState<MsgSource[]>([]);
  const requestIdRef = useRef<string | null>(null);
  const [webSearch, setWebSearch] = useState<boolean>(false);
  const [prompt, setPrompt] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [streamingText, setStreamingText] = useState("");
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [attachments, setAttachments] = useState<Attachment[]>([]);
  const [errorText, setErrorText] = useState<string>("");
  const [attachBusy, setAttachBusy] = useState(false);
  const [urlInput, setUrlInput] = useState<string>("");
  const [showAttachMenu, setShowAttachMenu] = useState(false);
  const [listening, setListening] = useState(false);

  const [showNotebookModal, setShowNotebookModal] = useState(false);
  const [nbTitle, setNbTitle] = useState("");
  const [nbContent, setNbContent] = useState("");
  const [schedTitle, setSchedTitle] = useState("");
  const [schedPrompt, setSchedPrompt] = useState("");
  const [schedCadence, setSchedCadence] = useState("Daily");
  const [videoUrl, setVideoUrl] = useState("");

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);

  const activeChat = chats.find((c) => c.id === activeChatId) || null;
  const resolvedLocalModel =
    selectedLocalModel === "Auto"
      ? localModels[0] || ""
      : selectedLocalModel;
  const capsOf = (name: string) => catalog.find((m) => m.name === name)?.capabilities || [];
  const selectedCaps = engine === "local" ? capsOf(resolvedLocalModel) : [];
  const canThink = selectedCaps.includes("thinking");
  const hasImages = attachments.some((a) => a.kind === "image");
  const visionTarget =
    engine === "local" && (hasImages || chatMode === "Vision") && !selectedCaps.includes("vision")
      ? autoVisionModel
      : "";
  const addAttachments = (items: Attachment[]) =>
    setAttachments((prev) => [...prev, ...items.filter((i) => !prev.some((p) => p.id === i.id))]);
  const removeAttachment = (id: string) => setAttachments((prev) => prev.filter((a) => a.id !== id));

  useEffect(() => {
    try {
      const savedTheme = localStorage.getItem("nadia_theme");
      if (savedTheme === "light" || savedTheme === "dark") setDarkMode(savedTheme === "dark");
      else setDarkMode(!window.matchMedia("(prefers-color-scheme: light)").matches);

      const savedEngine = localStorage.getItem("nadia_engine");
      if (savedEngine === "cloud" || savedEngine === "local") setEngine(savedEngine);

      const savedProvider = localStorage.getItem("nadia_cloud_provider");
      if (savedProvider) setCloudProvider(savedProvider);

      const savedUrl = localStorage.getItem("nadia_cloud_url");
      if (savedUrl) setCloudBaseUrl(savedUrl);

      const savedModel = localStorage.getItem("nadia_cloud_model");
      if (savedModel) setCloudModel(savedModel);

      if (localStorage.getItem("nadia_use_knowledge") === "1") setUseKnowledge(true);

      const savedLocal = localStorage.getItem("nadia_local_model");
      if (savedLocal) setSelectedLocalModel(savedLocal);

      const savedKey = localStorage.getItem("nadia_cloud_key");
      if (savedKey) setCloudApiKey(savedKey);
    } catch {}
  }, []);

  const setTheme = (mode: "light" | "dark") => {
    setDarkMode(mode === "dark");
    try {
      localStorage.setItem("nadia_theme", mode);
    } catch {}
  };

  // Let the browser draw native controls (dropdowns, scrollbars) and placeholders in the same theme.
  useEffect(() => {
    const root = document.documentElement;
    root.dataset.theme = darkMode ? "dark" : "light";
    root.style.colorScheme = darkMode ? "dark" : "light";
  }, [darkMode]);

  const handleCopyResponse = async (rawContent: string, id: string) => {
    const text = cleanDisplayText(rawContent);
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      document.body.removeChild(textarea);
    }
    setCopiedId(id);
    setTimeout(() => {
      setCopiedId((prev) => (prev === id ? null : prev));
    }, 2000);
  };

  const saveCloudSettings = async () => {
    try {
      localStorage.setItem("nadia_engine", engine);
      localStorage.setItem("nadia_local_model", selectedLocalModel);
      localStorage.setItem("nadia_cloud_provider", cloudProvider);
      localStorage.setItem("nadia_cloud_url", cloudBaseUrl);
      localStorage.setItem("nadia_cloud_model", cloudModel);
      localStorage.setItem("nadia_cloud_key", cloudApiKey);
    } catch {}
    setEngineModalOpen(false);
    if (settings) {
      const res = await apiFetch(`/api/settings`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(settings),
      });
      if (res.ok) {
        const saved: AppSettings = await res.json();
        setSettings(saved);
        setThinkOn(saved.think);
      }
    }
    // Load the chosen local model now so the first answer doesn't wait for it.
    if (engine === "local" && resolvedLocalModel) {
      apiFetch(`/api/models/warm`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: resolvedLocalModel }),
      }).catch(() => {});
    }
    await loadWorkspace();
  };

  const loadWorkspace = async () => {
    try {
      const [healthRes, modelsRes, wsRes] = await Promise.all([
        apiFetch(`/api/health`),
        apiFetch(`/api/models`),
        apiFetch(`/api/workspace`),
      ]);
      if (healthRes.ok) {
        const h = await healthRes.json();
        setOllamaOnline(Boolean(h.ollama_connected));
      }
      if (modelsRes.ok) {
        const m = await modelsRes.json();
        setLocalModels(Array.isArray(m.models) ? m.models : []);
        setCatalog(Array.isArray(m.catalog) ? m.catalog : []);
        setLoadedModels(Array.isArray(m.loaded) ? m.loaded : []);
        setAutoVisionModel(m.vision_model || "");
        setAutoOcrModel(m.ocr_model || "");
      }
      if (wsRes.ok) {
        const ws = await wsRes.json();
        setChats(ws.chats || []);
        if (ws.knowledge) setKnowledge(ws.knowledge);
        setNotebooks(ws.notebooks || []);
        setLibrary(ws.library || []);
        setScheduled(ws.scheduled || []);
        if (ws.default_instructions) setDefaultInstructions(ws.default_instructions);
        setCustomInstructions(ws.custom_instructions || ws.default_instructions || "");
      }
    } catch {
      setOllamaOnline(false);
    }
  };

  useEffect(() => {
    loadWorkspace();
    apiFetch(`/api/settings`)
      .then((r) => (r.ok ? r.json() : null))
      .then((st: AppSettings | null) => {
        if (st) {
          setSettings(st);
          setThinkOn(st.think);
        }
      })
      .catch(() => {});
  }, []);

  // While documents are still being embedded, refresh so the Library shows when they're ready.
  const ocrBusy = (i: LibraryItem) => i.ocr?.status === "queued" || i.ocr?.status === "running";
  const indexing = library.some((i) => i.kb?.embed_status === "pending" || ocrBusy(i));
  const ocrLabel = (i?: LibraryItem) =>
    i && ocrBusy(i) ? `OCR ${Math.min((i.ocr?.done ?? 0) + 1, i.ocr?.total ?? 1)}/${i.ocr?.total ?? "?"}` : "";
  const attachmentView = attachments.map((a) => {
    const note = ocrLabel(library.find((l) => l.id === a.id));
    return note ? { ...a, title: `${a.title} · ${note}` } : a;
  });
  useEffect(() => {
    if (!indexing || streaming) return;
    const id = setTimeout(() => loadWorkspace(), 3000);
    return () => clearTimeout(id);
  }, [indexing, library, streaming]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeChat?.messages.length, streamingText]);

  const handleNewChat = () => {
    setActiveChatId(null);
    setActiveNav("chat");
    setPrompt("");
    setStreamingText("");
    setErrorText("");
  };

  const handleDeleteChat = async (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    await apiFetch(`/api/chats/${id}`, { method: "DELETE" });
    if (activeChatId === id) setActiveChatId(null);
    await loadWorkspace();
  };

  const handleFileUpload = async (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    setAttachBusy(true);
    setErrorText("");
    try {
      const res = await apiFetch(`/api/context/extract`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        setErrorText(`Could not attach ${file.name}: ${await errorMessage(res)}`);
        return;
      }
      const data = await res.json();
      const items: Attachment[] = (data.items || []).map((it: LibraryItem) => ({
        id: it.id,
        title: it.title,
        kind: it.type === "Image" ? "image" : "doc",
      }));
      addAttachments(items);
      setShowAttachMenu(false);
      await loadWorkspace();
    } catch (err) {
      setErrorText(`Could not attach ${file.name}: ${String(err)}`);
    } finally {
      setAttachBusy(false);
    }
  };

  const handleUrlAttach = async (targetUrl?: string) => {
    const u = (targetUrl ?? urlInput).trim();
    if (!u) return [] as string[];
    const formData = new FormData();
    formData.append("url", u);
    setAttachBusy(true);
    setErrorText("");
    try {
      const res = await apiFetch(`/api/context/extract`, {
        method: "POST",
        body: formData,
      });
      if (!res.ok) {
        setErrorText(`Could not fetch ${u}: ${await errorMessage(res)}`);
        return [] as string[];
      }
      const data = await res.json();
      addAttachments(
        (data.items || []).map((it: LibraryItem) => ({ id: it.id, title: it.title, kind: "doc" as const }))
      );
      setUrlInput("");
      setShowAttachMenu(false);
      await loadWorkspace();
      return (data.doc_ids || []) as string[];
    } catch (err) {
      setErrorText(`Could not fetch ${u}: ${String(err)}`);
      return [] as string[];
    } finally {
      setAttachBusy(false);
    }
  };

  const handleVoiceInput = () => {
    const SpeechRecognition =
      (window as unknown as { SpeechRecognition?: new () => any; webkitSpeechRecognition?: new () => any })
        .SpeechRecognition ||
      (window as unknown as { webkitSpeechRecognition?: new () => any })
        .webkitSpeechRecognition;
    if (!SpeechRecognition) {
      alert("Voice dictation is not supported in this browser. Try Chrome or Edge.");
      return;
    }
    const recognition = new SpeechRecognition();
    recognition.lang = "en-US";
    recognition.onstart = () => setListening(true);
    recognition.onend = () => setListening(false);
    recognition.onresult = (event: any) => {
      const transcript = event.results?.[0]?.[0]?.transcript || "";
      setPrompt((prev) => (prev ? `${prev} ${transcript}` : transcript));
    };
    recognition.start();
  };

  const handleCreateNotebook = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!nbTitle.trim()) return;
    const res = await apiFetch(`/api/notebooks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: nbTitle.trim(), content: nbContent }),
    });
    if (res.ok) {
      const created: NotebookItem = await res.json();
      setNbTitle("");
      setNbContent("");
      setShowNotebookModal(false);
      setActiveNotebook(created);
      setActiveNav("notebook");
      await loadWorkspace();
    }
  };

  const handleSaveActiveNotebook = async () => {
    if (!activeNotebook) return;
    await apiFetch(`/api/notebooks/${activeNotebook.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: activeNotebook.title,
        content: activeNotebook.content,
      }),
    });
    await loadWorkspace();
  };

  const handleCreateScheduled = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!schedTitle.trim() || !schedPrompt.trim()) return;
    await apiFetch(`/api/scheduled`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: schedTitle.trim(),
        prompt: schedPrompt.trim(),
        cadence: schedCadence,
        model: resolvedLocalModel,
      }),
    });
    setSchedTitle("");
    setSchedPrompt("");
    await loadWorkspace();
  };

  const handleSaveCustomInstructions = async () => {
    await apiFetch(`/api/customize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ custom_instructions: customInstructions }),
    });
    setCustomSavedToast(true);
    setTimeout(() => setCustomSavedToast(false), 2000);
  };

  const toggleKnowledge = () =>
    setUseKnowledge((v) => {
      try {
        localStorage.setItem("nadia_use_knowledge", v ? "0" : "1");
      } catch {}
      return !v;
    });

  const handlePaste = (e: React.ClipboardEvent) => {
    const files = Array.from(e.clipboardData?.files || []).filter((f) => f.type.startsWith("image/"));
    if (!files.length) return;
    e.preventDefault();
    files.forEach((f, i) => {
      const ext = f.type.split("/")[1] || "png";
      handleFileUpload(new File([f], `pasted-image-${Date.now()}-${i}.${ext}`, { type: f.type }));
    });
  };

  const stopGeneration = async () => {
    const rid = requestIdRef.current;
    if (rid) await apiFetch(`/api/chat/stop/${rid}`, { method: "POST" }).catch(() => {});
  };

  const sendPrompt = async (customPrompt?: string, extraContext?: string, docIdsOverride?: string[]) => {
    const textToSend = (customPrompt ?? prompt).trim();
    if (!textToSend || streaming) return;

    if (engine === "cloud" && !cloudApiKey.trim()) {
      setEngineModalOpen(true);
      return;
    }

    setPrompt("");
    setActiveNav("chat");
    setStreaming(true);
    setStreamingText("");
    setStreamingThinking("");
    setStreamingStatus("");
    setStreamingSources([]);
    setErrorText("");
    const requestId = crypto.randomUUID(); // localhost is a secure context, so this is always available
    requestIdRef.current = requestId;

    const priorMessages = activeChat?.messages || [];
    const optimisticUser: Message = { role: "user", content: textToSend };

    let workingChatId = activeChatId;
    let createdChatId: string | null = null;
    let failed = false;
    if (!workingChatId) {
      const created = await apiFetch(`/api/chats`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          title: textToSend.slice(0, 36),
          mode: chatMode,
        }),
      });
      if (created.ok) {
        const newChat: ChatThread = await created.json();
        workingChatId = newChat.id;
        createdChatId = newChat.id;
        setActiveChatId(newChat.id);
        setChats((prev) => [{ ...newChat, messages: [optimisticUser] }, ...prev]);
      }
    } else {
      setChats((prev) =>
        prev.map((c) =>
          c.id === workingChatId
            ? { ...c, messages: [...c.messages, optimisticUser] }
            : c
        )
      );
    }

    try {
      const response = await apiFetch(`/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          request_id: requestId,
          chat_id: workingChatId,
          prompt: textToSend,
          engine,
          model: engine === "local" ? resolvedLocalModel : cloudModel,
          cloud_provider: cloudProvider,
          cloud_api_key: cloudApiKey,
          cloud_base_url: cloudBaseUrl,
          mode: chatMode,
          web_search: webSearch,
          context_text: extraContext ?? "",
          doc_ids: docIdsOverride ?? attachments.filter((a) => a.kind === "doc").map((a) => a.id),
          image_ids: attachments.filter((a) => a.kind === "image").map((a) => a.id),
          use_knowledge: useKnowledge,
          think: canThink ? thinkOn : undefined,
          history: priorMessages.map((m) => ({
            role: m.role,
            content: m.content,
          })),
        }),
      });

      if (!response.ok) {
        failed = true;
        setErrorText(`Error (${response.status}): ${await errorMessage(response)}`);
        return;
      }

      const reader = response.body?.getReader();
      const decoder = new TextDecoder();
      let accumulated = "";
      // Network chunks can split an SSE line in two; keep the unfinished tail for the next read.
      let buffer = "";
      let thinkingAcc = "";

      const handleLine = (line: string) => {
        if (!line.startsWith("data: ")) return;
        let evt: { error?: string; status?: string; token?: string; thinking?: string; sources?: MsgSource[] };
        try {
          evt = JSON.parse(line.slice(6));
        } catch {
          return;
        }
        if (evt.error) {
          failed = true;
          setErrorText(evt.error);
        } else if (evt.sources) {
          setStreamingSources(evt.sources);
        } else if (evt.thinking) {
          thinkingAcc += evt.thinking;
          setStreamingThinking(thinkingAcc);
        } else if (evt.status) {
          setStreamingStatus(evt.status);
        } else if (evt.token) {
          accumulated += evt.token;
          setStreamingText(accumulated);
        }
      };

      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() ?? "";
          lines.forEach(handleLine);
        }
        buffer += decoder.decode();
        if (buffer) handleLine(buffer);
      }
    } catch (err) {
      failed = true;
      setErrorText(`Connection error: ${String(err)}. Is the Nadia AI backend running?`);
    } finally {
      // Don't leave an empty chat behind when the very first message of a new chat failed.
      if (failed && createdChatId) {
        try {
          await apiFetch(`/api/chats/${createdChatId}`, { method: "DELETE" });
        } catch {}
        setActiveChatId(null);
        setPrompt(textToSend);
      }
      setStreaming(false);
      setStreamingText("");
      setStreamingThinking("");
      setStreamingStatus("");
      setStreamingSources([]);
      requestIdRef.current = null;
      await loadWorkspace();
    }
  };

  const filteredChats = chats.filter((c) =>
    c.title.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const starterSuggestions = [
    {
      icon: FileText,
      text: "Summarize a document, article, or pasted notes into key takeaways",
    },
    {
      icon: Lightbulb,
      text: "Brainstorm ideas and build a clear step-by-step action plan",
    },
    {
      icon: Sparkles,
      text: "Draft and polish a professional email, proposal, or report",
    },
    {
      icon: BookOpen,
      text: "Explain a complex concept simply with practical examples",
    },
  ];

  const t = darkMode
    ? {
        bgMain: "bg-[#0b0e17]",
        bgSidebar: "bg-[#131620]",
        bgCard: "bg-[#161a26]",
        bgPill: "bg-[#1a1e29]",
        bgActive: "bg-[#1e2333]",
        bgHover: "hover:bg-white/[0.06]",
        border: "border-white/[0.08]",
        textPrimary: "text-[#f1f3f4]",
        textSecondary: "text-[#c4c7c5]",
        textMuted: "text-[#8e918f]",
        accentText: "text-[#8ab4f8]",
        accentBg: "bg-[#8ab4f8] text-[#0b0e17]",
        userBubble: "bg-[#1c2232] text-white",
      }
    : {
        bgMain: "bg-[#f8fafc]",
        bgSidebar: "bg-[#eef2f6]",
        bgCard: "bg-white",
        bgPill: "bg-white",
        bgActive: "bg-[#dce4f0]",
        bgHover: "hover:bg-black/[0.05]",
        border: "border-slate-200",
        textPrimary: "text-slate-900",
        textSecondary: "text-slate-700",
        textMuted: "text-slate-500",
        accentText: "text-blue-600",
        accentBg: "bg-blue-600 text-white",
        userBubble: "bg-blue-600 text-white",
      };

  const activeEngineLabel =
    engine === "local"
      ? resolvedLocalModel || "Ollama (Local)"
      : `${CLOUD_PRESETS.find((p) => p.id === cloudProvider)?.name || "Cloud"} • ${cloudModel}`;

  return (
    <div
      className={`flex h-screen w-screen overflow-hidden ${t.bgMain} ${t.textPrimary} font-sans antialiased transition-colors duration-200`}
    >
      {/* LEFT SIDEBAR */}
      <aside
        className={`${
          sidebarOpen ? "w-64" : "w-0 overflow-hidden"
        } flex flex-col justify-between ${t.bgSidebar} border-r ${t.border} transition-all duration-200 shrink-0`}
      >
        <div className="flex flex-col h-full overflow-hidden">
          <div className="flex items-center justify-between px-4 pt-4 pb-3">
            <button
              onClick={handleNewChat}
              className="flex items-center gap-2.5 text-left group"
            >
              <NadiaLogo size={28} className="group-hover:scale-105 transition-transform" />
              <span className={`text-[17px] font-medium tracking-tight ${t.textPrimary}`}>
                Nadia AI
              </span>
            </button>

            <div className={`flex items-center gap-1 ${t.textMuted}`}>
              <button
                onClick={() => setShowSearch((s) => !s)}
                title="Search chats"
                className={`p-1.5 rounded-lg ${t.bgHover} transition`}
              >
                <Search className="w-4 h-4" />
              </button>
              <button
                onClick={() => setSidebarOpen(false)}
                title="Collapse sidebar"
                className={`p-1.5 rounded-lg ${t.bgHover} transition`}
              >
                <LayoutGrid className="w-4 h-4" />
              </button>
            </div>
          </div>

          {showSearch && (
            <div className="px-3 pb-2">
              <input
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search conversations..."
                className={`w-full rounded-lg ${t.bgPill} px-3 py-1.5 text-xs ${t.textPrimary} outline-none border ${t.border}`}
              />
            </div>
          )}

          <nav className="px-2.5 space-y-0.5 text-[13.5px]">
            <button
              onClick={handleNewChat}
              className={`w-full flex items-center gap-3 px-3 py-2 rounded-full transition ${
                activeNav === "chat" && !activeChatId
                  ? `${t.bgActive} font-medium`
                  : `${t.textSecondary} ${t.bgHover}`
              }`}
            >
              <SquarePen className={`w-4 h-4 ${t.textMuted}`} />
              <span>New chat</span>
            </button>

            {[
              { id: "library", label: "Library", icon: FolderKanban },
              { id: "images", label: "Images", icon: ImageIcon },
              { id: "scheduled", label: "Scheduled", icon: CalendarClock },
              { id: "customize", label: "Customize", icon: SlidersHorizontal },
              { id: "videos", label: "Videos", icon: Video },
            ].map((item) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveNav(item.id)}
                  className={`w-full flex items-center gap-3 px-3 py-2 rounded-full transition ${
                    activeNav === item.id
                      ? `${t.bgActive} font-medium`
                      : `${t.textSecondary} ${t.bgHover}`
                  }`}
                >
                  <Icon className={`w-4 h-4 ${t.textMuted}`} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="flex-1 overflow-y-auto px-3 mt-5 space-y-5">
            <div>
              <div className="flex items-center justify-between px-2 mb-1.5">
                <span className={`text-xs font-medium ${t.textMuted}`}>
                  Notebooks
                </span>
              </div>

              <button
                onClick={() => setShowNotebookModal(true)}
                className={`w-full flex items-center gap-3 px-2.5 py-2 rounded-xl text-[13.5px] ${t.textSecondary} ${t.bgHover} transition`}
              >
                <Plus className={`w-4 h-4 ${t.textMuted}`} />
                <span>New notebook</span>
              </button>

              {notebooks.map((nb) => (
                <button
                  key={nb.id}
                  onClick={() => {
                    setActiveNotebook(nb);
                    setActiveNav("notebook");
                  }}
                  className={`w-full flex items-center gap-2.5 px-2.5 py-1.5 rounded-xl text-left text-[13px] ${t.textSecondary} ${t.bgHover} truncate`}
                >
                  <BookOpen className={`w-3.5 h-3.5 ${t.accentText} shrink-0`} />
                  <span className="truncate">{nb.title}</span>
                </button>
              ))}
            </div>

            {filteredChats.length > 0 && (
              <div>
                <div className="px-2 mb-1.5">
                  <span className={`text-xs font-medium ${t.textMuted}`}>
                    Recent
                  </span>
                </div>

                <div className="space-y-0.5">
                  {filteredChats.map((chat) => (
                    <div
                      key={chat.id}
                      onClick={() => {
                        setActiveChatId(chat.id);
                        setActiveNav("chat");
                      }}
                      className={`group flex items-center justify-between px-2.5 py-2 rounded-xl text-[13px] cursor-pointer transition ${
                        activeChatId === chat.id
                          ? `${t.bgActive} font-medium`
                          : `${t.textSecondary} ${t.bgHover}`
                      }`}
                    >
                      <span className="truncate pr-2">{chat.title}</span>
                      <button
                        onClick={(e) => handleDeleteChat(chat.id, e)}
                        className={`opacity-0 group-hover:opacity-100 ${t.textMuted} hover:text-red-400 transition`}
                        title="Delete chat"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          <div className={`p-3 border-t ${t.border}`}>
            <button
              onClick={() => setEngineModalOpen(true)}
              className={`w-full flex items-center justify-between px-2.5 py-2 rounded-xl ${t.bgHover} transition text-left`}
              title="Configure Local Ollama or Cloud API Keys"
            >
              <div className="flex items-center gap-2.5 min-w-0">
                <div className="w-7 h-7 rounded-full bg-gradient-to-br from-blue-500 to-indigo-600 flex items-center justify-center text-white shrink-0">
                  {engine === "local" ? (
                    <Cpu className="w-3.5 h-3.5" />
                  ) : (
                    <Cloud className="w-3.5 h-3.5" />
                  )}
                </div>
                <div className="min-w-0">
                  <p className={`text-[13px] font-medium ${t.textPrimary} truncate`}>
                    Local Workspace
                  </p>
                  <p className={`text-[11px] ${t.textMuted} flex items-center gap-1.5 truncate`}>
                    <span
                      className={`inline-block w-1.5 h-1.5 rounded-full shrink-0 ${
                        engine === "cloud"
                          ? cloudApiKey
                            ? "bg-emerald-400"
                            : "bg-amber-400"
                          : ollamaOnline
                          ? "bg-emerald-400"
                          : "bg-amber-400"
                      }`}
                    />
                    <span className="truncate">
                      {engine === "local" ? "Ollama Local" : "Cloud API"}
                    </span>
                  </p>
                </div>
              </div>
              <Settings className={`w-4 h-4 ${t.textMuted} shrink-0`} />
            </button>
          </div>
        </div>
      </aside>

      {/* MAIN WORKSPACE */}
      <main className={`flex-1 min-w-0 flex flex-col h-full relative ${t.bgMain}`}>
        <header className="flex items-center justify-between px-5 py-3.5">
          <div className="flex items-center gap-2">
            {!sidebarOpen && (
              <button
                onClick={() => setSidebarOpen(true)}
                className={`p-2 rounded-lg ${t.textMuted} ${t.bgHover} transition`}
                title="Open sidebar"
              >
                <Menu className="w-5 h-5" />
              </button>
            )}
          </div>

          <div className="flex items-center gap-2.5">
            <div
              role="group"
              aria-label="Theme"
              className={`flex items-center rounded-full ${t.bgCard} border ${t.border} p-0.5`}
            >
              {(
                [
                  ["light", Sun, "Light"],
                  ["dark", Moon, "Dark"],
                ] as const
              ).map(([mode, Icon, label]) => {
                const active = (mode === "dark") === darkMode;
                return (
                  <button
                    key={mode}
                    type="button"
                    onClick={() => setTheme(mode)}
                    aria-pressed={active}
                    title={`${label} theme`}
                    className={`flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium transition ${
                      active ? `${t.bgActive} ${t.textPrimary} shadow-sm` : `${t.textMuted} ${t.bgHover}`
                    }`}
                  >
                    <Icon
                      className={`w-3.5 h-3.5 ${
                        active ? (mode === "light" ? "text-amber-500" : "text-indigo-300") : ""
                      }`}
                    />
                    <span>{label}</span>
                  </button>
                );
              })}
            </div>

            <button
              onClick={() => setEngineModalOpen(true)}
              className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-full ${t.bgCard} border ${t.border} text-xs font-medium ${t.accentText} ${t.bgHover} transition`}
            >
              {engine === "local" ? (
                <Cpu className="w-3.5 h-3.5" />
              ) : (
                <KeyRound className="w-3.5 h-3.5" />
              )}
              <span className="max-w-[180px] truncate">{activeEngineLabel}</span>
            </button>
          </div>
        </header>

        {activeNav === "library" ? (
          <div className="flex-1 overflow-y-auto px-6 py-8 max-w-4xl w-full mx-auto">
            <div className="flex items-center justify-between mb-6">
              <div>
                <h2 className="text-xl font-medium">Library & Saved Assets</h2>
                <p className={`text-xs ${t.textMuted} mt-1`}>
                  Uploaded PDFs, images, and scraped URLs. Documents and notebooks are indexed for
                  Knowledge (RAG) answers; scanned PDFs are read with OCR automatically.
                </p>
                {knowledge && (
                  <p className={`text-[11px] ${t.textMuted} mt-1.5 flex items-center gap-1.5`}>
                    <Database className="w-3 h-3" />
                    {knowledge.documents} document(s) · {knowledge.chunks} chunks ·{" "}
                    {knowledge.embed_model
                      ? `semantic search via ${knowledge.embed_model} (${knowledge.embedded_chunks}/${knowledge.chunks} embedded)`
                      : "keyword search only (install an embedding model for semantic search)"}
                  </p>
                )}
              </div>
              <button
                onClick={() => fileInputRef.current?.click()}
                className={`shrink-0 whitespace-nowrap px-4 py-1.5 rounded-full text-xs font-medium ${t.accentBg}`}
              >
                + Upload Asset
              </button>
            </div>
            {library.length === 0 ? (
              <div className={`p-8 rounded-2xl ${t.bgCard} border ${t.border} text-center text-sm ${t.textMuted}`}>
                No files or URLs attached yet.
              </div>
            ) : (
              <div className="grid sm:grid-cols-2 gap-3">
                {library.map((item) => (
                  <div
                    key={item.id}
                    className={`p-4 rounded-2xl ${t.bgCard} border ${t.border} space-y-1.5`}
                  >
                    <div className="flex items-center justify-between">
                      <span className={`text-[11px] font-semibold uppercase ${t.accentText}`}>
                        {item.type}
                      </span>
                      <span className={`flex items-center gap-2 text-[11px] ${t.textMuted}`}>
                        {new Date(item.created_at).toLocaleDateString()}
                        <button
                          onClick={async () => {
                            await apiFetch(`/api/library/${item.id}`, { method: "DELETE" });
                            await loadWorkspace();
                          }}
                          className="hover:text-red-400"
                          title="Remove from library"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </span>
                    </div>
                    <p className="text-sm font-medium truncate">{item.title}</p>
                    <p className={`text-xs ${t.textMuted} line-clamp-2`}>{item.preview}</p>
                    {item.ocr && (
                      <p
                        className={`text-[11px] ${
                          item.ocr.status === "error" ? "text-red-400" : t.textMuted
                        } flex items-center gap-1`}
                      >
                        <ScanText className="w-3 h-3" />
                        {ocrBusy(item)
                          ? `Reading scanned pages… ${item.ocr.done ?? 0}/${item.ocr.total ?? "?"}`
                          : item.ocr.status === "done"
                          ? `OCR: ${item.ocr.total} page(s) in ${item.ocr.seconds}s · ${item.ocr.model}${
                              item.ocr.failed_pages ? ` · failed pages ${item.ocr.failed_pages.join(", ")}` : ""
                            }`
                          : `OCR failed: ${item.ocr.error}`}
                      </p>
                    )}
                    {item.type === "PDF" && item.asset && (
                      <a
                        href={`${API_BASE}/api/library/${item.id}/file`}
                        target="_blank"
                        rel="noopener noreferrer"
                        className={`text-[11px] ${t.accentText} hover:underline`}
                      >
                        Open PDF
                      </a>
                    )}
                    {item.kb && (
                      <p className={`text-[11px] ${t.textMuted}`}>
                        {item.kb.chunks} chunks ·{" "}
                        {item.kb.embed_status === "ready"
                          ? "indexed"
                          : item.kb.embed_status === "pending"
                          ? "embedding…"
                          : item.kb.embed_status === "error"
                          ? "keyword only (embedding failed)"
                          : item.kb.embed_status}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : activeNav === "images" ? (
          <div className="flex-1 overflow-y-auto px-6 py-8 max-w-4xl w-full mx-auto">
            <div className="flex items-center justify-between mb-6">
              <div>
                <h2 className="text-xl font-medium">Images & Vision Analysis</h2>
                <p className={`text-xs ${t.textMuted} mt-1`}>
                  Upload an image to inspect or ask questions about it
                </p>
              </div>
              <button
                onClick={() => fileInputRef.current?.click()}
                className={`px-4 py-1.5 rounded-full text-xs font-medium ${t.accentBg}`}
              >
                + Upload Image
              </button>
            </div>
            <div className="grid sm:grid-cols-2 gap-4">
              {library
                .filter((i) => i.type === "Image")
                .map((img) => (
                  <div
                    key={img.id}
                    className={`p-4 rounded-2xl ${t.bgCard} border ${t.border} space-y-3`}
                  >
                    {img.asset && (
                      <img
                        src={`${API_BASE}/api/library/${img.id}/file`}
                        alt={img.title}
                        className="w-full h-44 object-cover rounded-xl"
                      />
                    )}
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-medium truncate">{img.title}</span>
                      <button
                        onClick={() => {
                          addAttachments([{ id: img.id, title: img.title, kind: "image" }]);
                          setChatMode("Vision");
                          setActiveChatId(null);
                          setActiveNav("chat");
                          setPrompt("Analyze this image concisely.");
                        }}
                        className={`text-xs ${t.accentText} hover:underline`}
                      >
                        Ask Nadia AI →
                      </button>
                    </div>
                  </div>
                ))}
            </div>
          </div>
        ) : activeNav === "scheduled" ? (
          <div className="flex-1 overflow-y-auto px-6 py-8 max-w-3xl w-full mx-auto space-y-6">
            <div>
              <h2 className="text-xl font-medium">Scheduled Prompts & Workflows</h2>
              <p className={`text-xs ${t.textMuted} mt-1`}>
                Hourly / Daily / Weekly prompts run automatically with your local Ollama model while Nadia AI is open. Results appear as a chat.
              </p>
            </div>

            <form
              onSubmit={handleCreateScheduled}
              className={`p-4 rounded-2xl ${t.bgCard} border ${t.border} space-y-3`}
            >
              <div className="flex gap-2">
                <input
                  value={schedTitle}
                  onChange={(e) => setSchedTitle(e.target.value)}
                  placeholder="Task name"
                  className={`flex-1 rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-sm outline-none`}
                  required
                />
                <select
                  value={schedCadence}
                  onChange={(e) => setSchedCadence(e.target.value)}
                  className={`rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-xs outline-none`}
                >
                  <option>Hourly</option>
                  <option>Daily</option>
                  <option>Weekly</option>
                  <option>On Demand</option>
                </select>
              </div>
              <textarea
                value={schedPrompt}
                onChange={(e) => setSchedPrompt(e.target.value)}
                rows={2}
                placeholder="Prompt to execute..."
                className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-sm outline-none`}
                required
              />
              <button
                type="submit"
                className={`px-4 py-1.5 rounded-full text-xs font-medium ${t.accentBg}`}
              >
                Save Scheduled Prompt
              </button>
            </form>

            <div className="space-y-2.5">
              {scheduled.map((task) => (
                <div
                  key={task.id}
                  className={`p-4 rounded-2xl ${t.bgCard} border ${t.border} flex items-center justify-between gap-4`}
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-2">
                      <p className="text-sm font-medium">{task.title}</p>
                      <span className={`text-[11px] px-2 py-0.5 rounded-full ${t.bgActive} ${t.textMuted}`}>
                        {task.cadence}
                      </span>
                    </div>
                    <p className={`text-xs ${t.textMuted} truncate mt-1`}>{task.prompt}</p>
                    <p className={`text-[11px] ${t.textMuted} mt-1`}>
                      {task.next_run
                        ? `Next run: ${new Date(task.next_run).toLocaleString()}`
                        : "Runs only when you click Run Now"}
                      {task.last_run &&
                        ` · Last run: ${new Date(task.last_run).toLocaleString()}${
                          task.last_status && task.last_status !== "ok" ? ` (${task.last_status})` : ""
                        }`}
                    </p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    {task.chat_id && chats.some((c) => c.id === task.chat_id) && (
                      <button
                        onClick={() => {
                          setActiveChatId(task.chat_id!);
                          setActiveNav("chat");
                        }}
                        className={`px-3 py-1.5 rounded-full text-xs font-medium ${t.bgCard} border ${t.border}`}
                      >
                        View Results
                      </button>
                    )}
                    <button
                      onClick={() => sendPrompt(task.prompt)}
                      className={`px-3 py-1.5 rounded-full text-xs font-medium ${t.accentBg}`}
                    >
                      Run Now
                    </button>
                    <button
                      onClick={async () => {
                        await apiFetch(`/api/scheduled/${task.id}`, { method: "DELETE" });
                        await loadWorkspace();
                      }}
                      className={`p-1.5 ${t.textMuted} hover:text-red-400`}
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>
        ) : activeNav === "customize" ? (
          <div className="flex-1 overflow-y-auto px-6 py-8 max-w-3xl w-full mx-auto space-y-5">
            <div>
              <h2 className="text-xl font-medium">Customize Nadia AI</h2>
              <p className={`text-xs ${t.textMuted} mt-1`}>
                Set instructions for how Nadia AI responds across chats
              </p>
            </div>
            <textarea
              value={customInstructions}
              onChange={(e) => setCustomInstructions(e.target.value)}
              rows={6}
              className={`w-full rounded-2xl ${t.bgCard} border ${t.border} p-4 text-sm outline-none`}
              placeholder="Tell Nadia AI your preferred tone or style..."
            />
            <div className="flex items-center gap-3">
              <button
                onClick={handleSaveCustomInstructions}
                className={`px-5 py-2 rounded-full text-xs font-medium ${t.accentBg}`}
              >
                Save Instructions
              </button>
              {defaultInstructions && customInstructions !== defaultInstructions && (
                <button
                  onClick={() => setCustomInstructions(defaultInstructions)}
                  className={`px-4 py-2 rounded-full text-xs ${t.textSecondary} ${t.bgHover}`}
                >
                  Reset to default
                </button>
              )}
              {customSavedToast && (
                <span className="text-xs text-emerald-400 flex items-center gap-1">
                  <Check className="w-3.5 h-3.5" /> Saved
                </span>
              )}
            </div>
          </div>
        ) : activeNav === "videos" ? (
          <div className="flex-1 overflow-y-auto px-6 py-8 max-w-3xl w-full mx-auto space-y-5">
            <div>
              <h2 className="text-xl font-medium">Videos & Web Summarizer</h2>
              <p className={`text-xs ${t.textMuted} mt-1`}>
                Paste a link to extract context and get a crisp summary
              </p>
            </div>
            <div className="flex gap-2">
              <input
                value={videoUrl}
                onChange={(e) => setVideoUrl(e.target.value)}
                placeholder="https://..."
                className={`flex-1 rounded-xl ${t.bgCard} border ${t.border} px-4 py-2.5 text-sm outline-none`}
              />
              <button
                onClick={async () => {
                  const ids = await handleUrlAttach(videoUrl);
                  if (ids.length) {
                    await sendPrompt(`Give a crisp summary of this link: ${videoUrl}`, undefined, ids);
                  }
                }}
                className={`px-5 py-2.5 rounded-full text-xs font-medium ${t.accentBg}`}
              >
                Summarize
              </button>
            </div>
          </div>
        ) : activeNav === "notebook" && activeNotebook ? (
          <div className="flex-1 overflow-y-auto px-6 py-8 max-w-3xl w-full mx-auto space-y-4">
            <div className="flex items-center justify-between gap-3">
              <input
                value={activeNotebook.title}
                onChange={(e) =>
                  setActiveNotebook({ ...activeNotebook, title: e.target.value })
                }
                className="text-xl font-medium bg-transparent outline-none flex-1"
              />
              <div className="flex items-center gap-2">
                <button
                  onClick={handleSaveActiveNotebook}
                  className={`px-3.5 py-1.5 rounded-full text-xs font-medium ${t.bgCard} border ${t.border}`}
                >
                  Save
                </button>
                <button
                  onClick={() =>
                    sendPrompt(
                      `Summarize notebook "${activeNotebook.title}" crisply.`,
                      activeNotebook.content
                    )
                  }
                  className={`px-3.5 py-1.5 rounded-full text-xs font-medium ${t.accentBg}`}
                >
                  Ask Nadia AI
                </button>
                <button
                  onClick={async () => {
                    await apiFetch(`/api/notebooks/${activeNotebook.id}`, {
                      method: "DELETE",
                    });
                    setActiveNotebook(null);
                    setActiveNav("chat");
                    await loadWorkspace();
                  }}
                  className={`p-1.5 ${t.textMuted} hover:text-red-400`}
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            </div>
            <textarea
              value={activeNotebook.content}
              onChange={(e) =>
                setActiveNotebook({ ...activeNotebook, content: e.target.value })
              }
              rows={14}
              placeholder="Write or paste notes here..."
              className={`w-full rounded-2xl ${t.bgCard} border ${t.border} p-4 text-sm leading-relaxed outline-none`}
            />
          </div>
        ) : activeChat && activeChat.messages.length > 0 ? (
          /* ACTIVE CONVERSATION */
          <div className="flex-1 overflow-y-auto px-4 sm:px-8 py-6">
            <div className="max-w-3xl mx-auto space-y-6">
              {activeChat.messages.map((msg, i) => {
                const msgKey = `${activeChat.id}-${i}`;
                return (
                  <div
                    key={i}
                    className={`flex gap-3.5 ${
                      msg.role === "user" ? "justify-end" : "justify-start"
                    }`}
                  >
                    {msg.role === "assistant" && (
                      <NadiaLogo size={30} className="mt-0.5" />
                    )}
                    <div
                      className={`max-w-[82%] rounded-2xl px-4 py-3 text-[14.5px] leading-[1.65] ${
                        msg.role === "user" ? `${t.userBubble} whitespace-pre-wrap` : "min-w-0"
                      }`}
                    >
                      {msg.role === "user" ? (
                        msg.content
                      ) : (
                        <>
                          <Reasoning text={msg.thinking} t={t} />
                          <MarkdownMessage text={msg.content} />
                          <SourcesList sources={msg.sources} t={t} />
                          {msg.content && (
                            <div className="mt-2.5 flex items-center gap-2 flex-wrap">
                              <StatsInfo stats={msg.stats} t={t} />
                              <button
                                type="button"
                                onClick={() => handleCopyResponse(msg.content, msgKey)}
                                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11.5px] font-medium ${t.bgCard} border ${t.border} ${t.textSecondary} ${t.bgHover} transition`}
                                title="Copy response"
                              >
                                {copiedId === msgKey ? (
                                  <>
                                    <Check className="w-3 h-3 text-emerald-400" />
                                    <span className="text-emerald-400">Copied</span>
                                  </>
                                ) : (
                                  <>
                                    <Copy className="w-3 h-3" />
                                    <span>Copy</span>
                                  </>
                                )}
                              </button>
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  </div>
                );
              })}

              {streaming && (
                <div className="flex gap-3.5 justify-start">
                  <NadiaLogo size={30} className="mt-0.5" pulse />
                  <div className="max-w-[82%] min-w-0 rounded-2xl px-4 py-3 text-[14.5px] leading-[1.65]">
                    <Reasoning text={streamingThinking} live={!streamingText} t={t} />
                    {streamingText ? (
                      <MarkdownMessage text={streamingText} />
                    ) : streamingThinking ? null : (
                      <span className={t.textMuted}>{streamingStatus || "Thinking..."}</span>
                    )}
                    <SourcesList sources={streamingSources} t={t} />
                  </div>
                </div>
              )}
              {errorText && !streaming && (
                <div className="rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-400 flex items-start justify-between gap-3">
                  <span className="whitespace-pre-wrap break-words">⚠️ {errorText}</span>
                  <button onClick={() => setErrorText("")} title="Dismiss">
                    <X className="w-4 h-4" />
                  </button>
                </div>
              )}
              <div ref={messagesEndRef} />
            </div>
          </div>
        ) : (
          /* HOME SCREEN */
          <div className="flex-1 flex flex-col items-center justify-center px-4 pb-16">
            <NadiaLogo size={56} className="mb-4 shadow-lg rounded-2xl" />
            <h1 className="text-3xl sm:text-[36px] font-normal tracking-tight mb-7 text-center">
              Where should we start?
            </h1>

            <div className="w-full max-w-[660px] relative">
              <AttachmentChips items={attachmentView} busy={attachBusy} onRemove={removeAttachment} t={t} />

              <div
                className={`flex items-center justify-between rounded-full ${t.bgPill} border ${t.border} px-4 py-3 shadow-lg transition`}
              >
                <div className="flex items-center gap-3 flex-1 min-w-0">
                  <button
                    type="button"
                    onClick={() => setShowAttachMenu((v) => !v)}
                    className={`p-1.5 rounded-full ${t.textSecondary} ${t.bgHover} transition`}
                    title="Attach file or URL"
                  >
                    <Plus className="w-5 h-5" />
                  </button>

                  <input
                    type="text"
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        sendPrompt();
                      }
                    }}
                    onPaste={handlePaste}
                    placeholder="Ask Nadia AI anything..."
                    className={`w-full bg-transparent text-[14.5px] ${t.textPrimary} outline-none`}
                  />
                </div>

                <div className="flex items-center gap-2 shrink-0 ml-2">
                  <button
                    type="button"
                    onClick={() => setEngineModalOpen(true)}
                    className={`flex items-center gap-1.5 px-2.5 py-1 rounded-full ${t.bgHover} text-xs font-medium transition`}
                    title="Switch Local Ollama or Cloud API Key"
                  >
                    <span className="w-4 h-4 rounded-full bg-emerald-500/20 text-emerald-400 flex items-center justify-center text-[10px] font-bold">
                      {engine === "local" ? "L" : "C"}
                    </span>
                    <span className="max-w-[110px] truncate">
                      {engine === "local" ? resolvedLocalModel || "Local" : cloudModel}
                    </span>
                    <ChevronDown className={`w-3.5 h-3.5 ${t.textMuted}`} />
                  </button>

                  {prompt.trim() ? (
                    <button
                      type="button"
                      onClick={() => sendPrompt()}
                      className={`p-2 rounded-full ${t.accentBg} transition`}
                      title="Send"
                    >
                      <Send className="w-4 h-4" />
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={handleVoiceInput}
                      className={`p-2 rounded-full ${
                        listening ? "bg-red-500/20 text-red-400" : `${t.textSecondary} ${t.bgHover}`
                      } transition`}
                      title="Voice dictation"
                    >
                      {listening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
                    </button>
                  )}
                </div>
              </div>

              {showAttachMenu && (
                <div className={`mt-2 p-3.5 rounded-2xl ${t.bgCard} border ${t.border} shadow-xl space-y-3`}>
                  <div className="flex items-center justify-between">
                    <span className={`text-xs font-medium ${t.textSecondary}`}>
                      Attach PDF, Image, Text, or Web URL
                    </span>
                    <button onClick={() => setShowAttachMenu(false)}>
                      <X className={`w-4 h-4 ${t.textMuted}`} />
                    </button>
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      className={`px-3 py-1.5 rounded-xl ${t.bgActive} text-xs font-medium`}
                    >
                      Upload File
                    </button>
                    <div className="flex flex-1 gap-1.5 min-w-[220px]">
                      <input
                        value={urlInput}
                        onChange={(e) => setUrlInput(e.target.value)}
                        placeholder="https://example.com"
                        className={`flex-1 rounded-xl ${t.bgMain} px-3 py-1.5 text-xs border ${t.border} outline-none`}
                      />
                      <button
                        type="button"
                        onClick={() => handleUrlAttach()}
                        className={`px-3 py-1.5 rounded-xl text-xs font-medium ${t.accentBg}`}
                      >
                        Fetch
                      </button>
                    </div>
                  </div>
                </div>
              )}

              <div className="flex flex-wrap justify-center items-center gap-2.5 mt-4 [&_button]:whitespace-nowrap">
                <div className={`inline-flex items-center rounded-full ${t.bgCard} p-1 border ${t.border}`}>
                  {(["Chat", "Task", "Vision"] as const).map((mode) => (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setChatMode(mode)}
                      className={`px-4 py-1 rounded-full text-xs font-medium transition ${
                        chatMode === mode ? `${t.bgActive} shadow-sm` : t.textMuted
                      }`}
                    >
                      {mode}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => setWebSearch((w) => !w)}
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border text-xs font-medium transition ${
                    webSearch
                      ? `${t.bgActive} ${t.accentText} ${t.border}`
                      : `${t.bgCard} ${t.textMuted} ${t.border}`
                  }`}
                >
                  <Globe className="w-3.5 h-3.5" />
                  <span>Web Search {webSearch ? "On" : "Off"}</span>
                </button>

                <button
                  type="button"
                  onClick={() => toggleKnowledge()}
                  title="Answer from your Library and Notebooks (RAG)"
                  className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border text-xs font-medium transition ${
                    useKnowledge
                      ? `${t.bgActive} ${t.accentText} ${t.border}`
                      : `${t.bgCard} ${t.textMuted} ${t.border}`
                  }`}
                >
                  <Database className="w-3.5 h-3.5" />
                  <span>Knowledge {useKnowledge ? "On" : "Off"}</span>
                </button>

                {canThink && (
                  <button
                    type="button"
                    onClick={() => setThinkOn((v) => !v)}
                    title="Let the model reason before answering (slower, better for hard questions)"
                    className={`inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border text-xs font-medium transition ${
                      thinkOn
                        ? `${t.bgActive} ${t.accentText} ${t.border}`
                        : `${t.bgCard} ${t.textMuted} ${t.border}`
                    }`}
                  >
                    <Brain className="w-3.5 h-3.5" />
                    <span>Think {thinkOn ? "On" : "Off"}</span>
                  </button>
                )}
              </div>
              {(visionTarget || (chatMode === "Vision" && !hasImages)) && (
                <p className={`mt-2 text-center text-[11px] ${t.textMuted}`}>
                  {chatMode === "Vision" && !hasImages
                    ? "Vision mode: attach or paste an image, then ask about it."
                    : `Images will be answered by vision model ${visionTarget}.`}
                </p>
              )}
              {attachBusy && (
                <p className={`mt-3 text-center text-xs ${t.textMuted}`}>Attaching…</p>
              )}
              {errorText && !streaming && (
                <div className="mt-3 rounded-2xl border border-red-500/30 bg-red-500/10 px-4 py-2.5 text-xs text-red-400 flex items-start justify-between gap-3">
                  <span className="break-words">⚠️ {errorText}</span>
                  <button onClick={() => setErrorText("")} title="Dismiss">
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}

              <div className="mt-8 space-y-1.5 max-w-lg mx-auto">
                {starterSuggestions.map((s) => {
                  const Icon = s.icon;
                  return (
                    <button
                      key={s.text}
                      type="button"
                      onClick={() => sendPrompt(s.text)}
                      className={`w-full flex items-center gap-3 px-4 py-2.5 rounded-xl text-left text-[13.5px] ${t.textSecondary} ${t.bgHover} transition`}
                    >
                      <Icon className={`w-4 h-4 ${t.textMuted} shrink-0`} />
                      <span>{s.text}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        )}

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.png,.jpg,.jpeg,.webp,.gif,.txt,.md,.csv,.json"
          className="hidden"
          multiple
          onChange={(e) => {
            const files = Array.from(e.target.files || []);
            e.target.value = "";
            files.forEach((f) => handleFileUpload(f));
          }}
        />

        {activeChat && activeChat.messages.length > 0 && activeNav === "chat" && (
          <div className="px-4 pb-5 pt-2">
            <div className="max-w-3xl mx-auto">
              <AttachmentChips items={attachmentView} busy={attachBusy} onRemove={removeAttachment} t={t} />
              {visionTarget && (
                <p className={`mb-2 text-[11px] ${t.textMuted} flex items-center gap-1`}>
                  <Eye className="w-3 h-3" /> Images will be answered by vision model {visionTarget}
                </p>
              )}
            </div>
            <div className={`max-w-3xl mx-auto flex items-center gap-2 rounded-full ${t.bgPill} border ${t.border} px-4 py-2.5`}>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className={`p-1.5 rounded-full ${t.textSecondary} ${t.bgHover}`}
              >
                <Plus className="w-4 h-4" />
              </button>
              <input
                type="text"
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    sendPrompt();
                  }
                }}
                onPaste={handlePaste}
                placeholder="Ask Nadia AI a follow-up..."
                className="flex-1 min-w-0 bg-transparent text-sm outline-none"
              />
              <button
                type="button"
                onClick={() => setWebSearch((w) => !w)}
                className={`px-2.5 py-1 rounded-full text-[11px] font-medium flex items-center gap-1 transition ${
                  webSearch ? `${t.bgActive} ${t.accentText}` : `${t.textMuted} ${t.bgHover}`
                }`}
                title="Toggle live Web Search"
              >
                <Globe className="w-3 h-3" />
                <span className="hidden lg:inline">Web</span>
              </button>
              <button
                type="button"
                onClick={() => toggleKnowledge()}
                className={`px-2.5 py-1 rounded-full text-[11px] font-medium flex items-center gap-1 transition ${
                  useKnowledge ? `${t.bgActive} ${t.accentText}` : `${t.textMuted} ${t.bgHover}`
                }`}
                title="Answer from your Library and Notebooks (RAG)"
              >
                <Database className="w-3 h-3" />
                <span className="hidden lg:inline">Knowledge</span>
              </button>
              {canThink && (
                <button
                  type="button"
                  onClick={() => setThinkOn((v) => !v)}
                  className={`px-2.5 py-1 rounded-full text-[11px] font-medium flex items-center gap-1 transition ${
                    thinkOn ? `${t.bgActive} ${t.accentText}` : `${t.textMuted} ${t.bgHover}`
                  }`}
                  title="Reasoning before answering (slower)"
                >
                  <Brain className="w-3 h-3" />
                  <span className="hidden lg:inline">Think</span>
                </button>
              )}
              <select
                value={chatMode}
                onChange={(e) => setChatMode(e.target.value as "Chat" | "Task" | "Vision")}
                className={`rounded-full ${t.bgPill} text-[11px] font-medium ${t.textMuted} outline-none px-1.5 py-1`}
                title="Mode"
              >
                <option value="Chat">Chat</option>
                <option value="Task">Task</option>
                <option value="Vision">Vision</option>
              </select>
              <button
                type="button"
                onClick={handleVoiceInput}
                className={`p-1.5 rounded-full ${t.textSecondary} ${t.bgHover}`}
              >
                <Mic className="w-4 h-4" />
              </button>
              {streaming ? (
                <button
                  type="button"
                  onClick={stopGeneration}
                  className={`p-2 rounded-full ${t.accentBg}`}
                  title="Stop generating"
                  aria-label="Stop generating"
                >
                  <Square className="w-4 h-4" fill="currentColor" />
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => sendPrompt()}
                  disabled={!prompt.trim()}
                  className={`p-2 rounded-full ${t.accentBg} disabled:opacity-40`}
                  title="Send"
                >
                  <Send className="w-4 h-4" />
                </button>
              )}
            </div>
          </div>
        )}
      </main>

      {/* ENGINE & UNIVERSAL CLOUD API KEY MODAL */}
      {engineModalOpen && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <div className={`w-full max-w-lg max-h-[92vh] overflow-y-auto rounded-2xl ${t.bgCard} border ${t.border} p-5 space-y-4 shadow-2xl`}>
            <div className="flex items-center justify-between">
              <h3 className="text-base font-medium">AI Engine & Model Settings</h3>
              <button onClick={() => setEngineModalOpen(false)}>
                <X className={`w-4 h-4 ${t.textMuted}`} />
              </button>
            </div>

            <div className={`grid grid-cols-2 gap-2 p-1 rounded-xl ${t.bgMain} border ${t.border}`}>
              <button
                type="button"
                onClick={() => setEngine("local")}
                className={`flex items-center justify-center gap-2 py-2 rounded-lg text-xs font-medium transition ${
                  engine === "local" ? t.bgActive : t.textMuted
                }`}
              >
                <Cpu className="w-4 h-4" />
                <span>Local (Ollama)</span>
              </button>
              <button
                type="button"
                onClick={() => setEngine("cloud")}
                className={`flex items-center justify-center gap-2 py-2 rounded-lg text-xs font-medium transition ${
                  engine === "cloud" ? t.bgActive : t.textMuted
                }`}
              >
                <Globe className="w-4 h-4" />
                <span>Cloud (Any API Key)</span>
              </button>
            </div>

            {engine === "local" ? (
              <div className="space-y-3">
                <p className={`text-xs ${t.textMuted}`}>
                  Status:{" "}
                  <span className={ollamaOnline ? "text-emerald-400" : "text-amber-400"}>
                    {ollamaOnline
                      ? `Connected (${localModels.length} model(s) installed)`
                      : "Ollama not detected — start Ollama on your PC"}
                  </span>
                </p>
                <div>
                  <label className={`block text-xs ${t.textSecondary} mb-1`}>
                    Select Installed Model
                  </label>
                  <select
                    value={selectedLocalModel}
                    onChange={(e) => setSelectedLocalModel(e.target.value)}
                    className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-sm outline-none`}
                  >
                    <option value="Auto">
                      Auto ({localModels[0] || "first available"})
                    </option>
                    {localModels.map((m) => {
                      const info = catalog.find((c) => c.name === m);
                      const tags = (info?.capabilities || []).filter((c) =>
                        ["vision", "thinking", "audio"].includes(c)
                      );
                      return (
                        <option key={m} value={m}>
                          {m}
                          {info?.size_gb ? ` · ${info.size_gb} GB` : ""}
                          {tags.length ? ` · ${tags.join(", ")}` : ""}
                        </option>
                      );
                    })}
                  </select>
                  {resolvedLocalModel && (
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {capsOf(resolvedLocalModel)
                        .filter((c) => c !== "completion")
                        .map((c) => (
                          <span
                            key={c}
                            className={`px-2 py-0.5 rounded-full text-[10.5px] font-medium ${t.bgActive} ${t.accentText}`}
                          >
                            {c}
                          </span>
                        ))}
                    </div>
                  )}
                </div>
                {loadedModels.length > 0 && (
                  <p className={`text-[11px] ${t.textMuted}`}>
                    In memory now:{" "}
                    {loadedModels.map((m) => `${m.name} (${m.vram_gb} GB)`).join(", ")}
                  </p>
                )}
              </div>
            ) : (
              <div className="space-y-3">
                <div>
                  <label className={`block text-xs ${t.textSecondary} mb-1`}>
                    Provider Preset (Works Worldwide)
                  </label>
                  <select
                    value={cloudProvider}
                    onChange={(e) => {
                      const id = e.target.value;
                      setCloudProvider(id);
                      const found = CLOUD_PRESETS.find((p) => p.id === id);
                      if (found) {
                        setCloudBaseUrl(found.baseUrl);
                        setCloudModel(found.defaultModel);
                      }
                    }}
                    className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-sm outline-none`}
                  >
                    {CLOUD_PRESETS.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className={`block text-xs ${t.textSecondary} mb-1`}>
                    API Base URL
                  </label>
                  <input
                    value={cloudBaseUrl}
                    onChange={(e) => setCloudBaseUrl(e.target.value)}
                    placeholder="https://api.openai.com/v1"
                    className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-xs outline-none`}
                  />
                </div>

                <div>
                  <label className={`block text-xs ${t.textSecondary} mb-1`}>
                    Model Name
                  </label>
                  <input
                    value={cloudModel}
                    onChange={(e) => setCloudModel(e.target.value)}
                    placeholder="e.g., gpt-4o-mini, deepseek-chat, gemini-2.5-flash"
                    className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-xs outline-none`}
                  />
                </div>

                <div>
                  <label className={`block text-xs ${t.textSecondary} mb-1`}>
                    API Key (Stored locally in your browser)
                  </label>
                  <input
                    type="password"
                    value={cloudApiKey}
                    onChange={(e) => setCloudApiKey(e.target.value)}
                    placeholder={
                      CLOUD_PRESETS.find((p) => p.id === cloudProvider)?.placeholderKey ||
                      "Paste API key..."
                    }
                    className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3 py-2 text-xs outline-none`}
                  />
                </div>
              </div>
            )}

            {settings && (
              <div className={`pt-3 border-t ${t.border} space-y-3`}>
                <p className={`text-xs font-medium ${t.textSecondary} flex items-center gap-1.5`}>
                  <SlidersHorizontal className="w-3.5 h-3.5" /> Performance
                </p>
                <div className="grid grid-cols-2 gap-3">
                  <label className={`text-[11px] ${t.textMuted} space-y-1`}>
                    <span>Context window</span>
                    <select
                      value={settings.num_ctx}
                      onChange={(e) => setSettings({ ...settings, num_ctx: Number(e.target.value) })}
                      className={`w-full rounded-lg ${t.bgMain} border ${t.border} px-2 py-1.5 text-xs outline-none ${t.textPrimary}`}
                    >
                      {[4096, 8192, 16384, 32768, 65536].map((n) => (
                        <option key={n} value={n}>
                          {n.toLocaleString()} tokens{n === 8192 ? " (default)" : ""}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className={`text-[11px] ${t.textMuted} space-y-1`}>
                    <span>Keep model loaded</span>
                    <select
                      value={settings.keep_alive}
                      onChange={(e) => setSettings({ ...settings, keep_alive: e.target.value })}
                      className={`w-full rounded-lg ${t.bgMain} border ${t.border} px-2 py-1.5 text-xs outline-none ${t.textPrimary}`}
                    >
                      <option value="5m">5 minutes</option>
                      <option value="30m">30 minutes</option>
                      <option value="2h">2 hours</option>
                      <option value="forever">Until app closes</option>
                    </select>
                  </label>
                  <label className={`text-[11px] ${t.textMuted} space-y-1`}>
                    <span>Temperature: {settings.temperature.toFixed(1)}</span>
                    <input
                      type="range"
                      min={0}
                      max={1.5}
                      step={0.1}
                      value={settings.temperature}
                      onChange={(e) => setSettings({ ...settings, temperature: Number(e.target.value) })}
                      className="w-full"
                    />
                  </label>
                  <label className={`text-[11px] ${t.textMuted} flex items-center gap-2 pt-4`}>
                    <input
                      type="checkbox"
                      checked={settings.think}
                      onChange={(e) => setSettings({ ...settings, think: e.target.checked })}
                    />
                    <span>Thinking on by default</span>
                  </label>
                  <label className={`text-[11px] ${t.textMuted} space-y-1`}>
                    <span>Embedding model (Knowledge)</span>
                    <select
                      value={settings.embed_model}
                      onChange={(e) => setSettings({ ...settings, embed_model: e.target.value })}
                      className={`w-full rounded-lg ${t.bgMain} border ${t.border} px-2 py-1.5 text-xs outline-none ${t.textPrimary}`}
                    >
                      <option value="auto">Auto ({knowledge?.embed_model || "none installed"})</option>
                      <option value="off">Off (keyword search only)</option>
                      {catalog
                        .filter((m) => m.capabilities.includes("embedding"))
                        .map((m) => (
                          <option key={m.name} value={m.name}>
                            {m.name}
                          </option>
                        ))}
                    </select>
                  </label>
                  <label className={`text-[11px] ${t.textMuted} space-y-1`}>
                    <span>Vision model</span>
                    <select
                      value={settings.vision_model}
                      onChange={(e) => setSettings({ ...settings, vision_model: e.target.value })}
                      className={`w-full rounded-lg ${t.bgMain} border ${t.border} px-2 py-1.5 text-xs outline-none ${t.textPrimary}`}
                    >
                      <option value="auto">Auto ({autoVisionModel || "none installed"})</option>
                      {catalog
                        .filter((m) => m.capabilities.includes("vision"))
                        .map((m) => (
                          <option key={m.name} value={m.name}>
                            {m.name} · {m.size_gb} GB
                          </option>
                        ))}
                    </select>
                  </label>
                </div>
                <label className={`block text-[11px] ${t.textMuted} space-y-1`}>
                  <span>OCR for scanned PDFs</span>
                  <select
                    value={settings.ocr_model}
                    onChange={(e) => setSettings({ ...settings, ocr_model: e.target.value })}
                    className={`w-full rounded-lg ${t.bgMain} border ${t.border} px-2 py-1.5 text-xs outline-none ${t.textPrimary}`}
                  >
                    <option value="auto">Auto ({autoOcrModel || "no vision model installed"})</option>
                    <option value="off">Off</option>
                    {catalog
                      .filter((m) => m.capabilities.includes("vision"))
                      .map((m) => (
                        <option key={m.name} value={m.name}>
                          {m.name} · {m.size_gb} GB
                        </option>
                      ))}
                  </select>
                </label>
                <p className={`text-[11px] ${t.textMuted}`}>
                  Bigger context windows hold more documents but use more memory. Keeping the model
                  loaded removes the start-up delay between messages.
                </p>
              </div>
            )}

            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setEngineModalOpen(false)}
                className={`px-4 py-1.5 rounded-full text-xs ${t.textSecondary} ${t.bgHover}`}
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={saveCloudSettings}
                className={`px-4 py-1.5 rounded-full text-xs font-semibold ${t.accentBg}`}
              >
                Save & Apply
              </button>
            </div>
          </div>
        </div>
      )}

      {/* NEW NOTEBOOK MODAL */}
      {showNotebookModal && (
        <div className="fixed inset-0 bg-black/60 backdrop-blur-xs flex items-center justify-center p-4 z-50">
          <form
            onSubmit={handleCreateNotebook}
            className={`w-full max-w-md rounded-2xl ${t.bgCard} border ${t.border} p-5 space-y-4`}
          >
            <div className="flex items-center justify-between">
              <h3 className="text-base font-medium">Create New Notebook</h3>
              <button type="button" onClick={() => setShowNotebookModal(false)}>
                <X className={`w-4 h-4 ${t.textMuted}`} />
              </button>
            </div>
            <input
              value={nbTitle}
              onChange={(e) => setNbTitle(e.target.value)}
              placeholder="Notebook title"
              className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3.5 py-2 text-sm outline-none`}
              required
            />
            <textarea
              value={nbContent}
              onChange={(e) => setNbContent(e.target.value)}
              rows={4}
              placeholder="Paste notes, formulas, or reference text..."
              className={`w-full rounded-xl ${t.bgMain} border ${t.border} px-3.5 py-2 text-sm outline-none`}
            />
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowNotebookModal(false)}
                className={`px-4 py-1.5 rounded-full text-xs ${t.textSecondary} ${t.bgHover}`}
              >
                Cancel
              </button>
              <button
                type="submit"
                className={`px-4 py-1.5 rounded-full text-xs font-semibold ${t.accentBg}`}
              >
                Save Notebook
              </button>
            </div>
          </form>
        </div>
      )}
    </div>
  );
}