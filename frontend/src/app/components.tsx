"use client";

import React, { useEffect, useRef, useState } from "react";
import { Brain, ChevronDown, FileText, Image as ImageIcon, Info, Paperclip, X } from "lucide-react";

export type MsgStats = {
  engine?: string;
  provider?: string;
  model?: string;
  mode?: string;
  routed_from?: string;
  images?: number | null;
  thinking?: boolean;
  web_search?: boolean;
  scheduled?: boolean;
  context_window?: number;
  rag?: { chunks: number; method: string | null; ms: number };
  prompt_tokens?: number | null;
  output_tokens?: number | null;
  total_tokens?: number | null;
  tokens_per_second?: number | null;
  prompt_tokens_per_second?: number | null;
  ttft_ms?: number | null;
  total_ms?: number | null;
  load_ms?: number | null;
  estimated?: boolean;
  stopped?: boolean;
};

export type MsgSource = {
  n: number;
  doc_id: string;
  title: string;
  type: string;
  part: number | null;
  snippet: string;
  score?: number | null;
};

export type Message = {
  role: "user" | "assistant";
  content: string;
  ts?: string;
  stats?: MsgStats;
  sources?: MsgSource[];
  thinking?: string;
};

export type Theme = Record<string, string>;

const fmtMs = (ms?: number | null) =>
  ms == null ? "—" : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
const fmtNum = (n?: number | null) => (n == null ? "—" : n.toLocaleString());

/** The "i" button under every answer: tokens, speed and timing for that response. */
export function StatsInfo({ stats, t }: { stats?: MsgStats; t: Theme }) {
  const [open, setOpen] = useState(false);
  const [below, setBelow] = useState(false);
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [open]);

  if (!stats) return null;
  const est = stats.estimated ? "≈ " : "";
  const rows: [string, string][] = [
    ["Model", `${stats.model ?? "—"}${stats.provider ? ` · ${stats.provider}` : ""}`],
    ...(stats.routed_from ? [["Vision routing", `from ${stats.routed_from}`] as [string, string]] : []),
    ["Output tokens", `${est}${fmtNum(stats.output_tokens)}`],
    ["Prompt tokens", fmtNum(stats.prompt_tokens)],
    ["Total tokens", `${est}${fmtNum(stats.total_tokens)}`],
    ["Generation speed", stats.tokens_per_second ? `${est}${stats.tokens_per_second} tok/s` : "—"],
    ...(stats.prompt_tokens_per_second
      ? [["Prompt processing", `${stats.prompt_tokens_per_second} tok/s`] as [string, string]]
      : []),
    ["Time to first token", fmtMs(stats.ttft_ms)],
    ["Total time", fmtMs(stats.total_ms)],
    ...(stats.load_ms != null && stats.load_ms > 50
      ? [["Model load", fmtMs(stats.load_ms)] as [string, string]]
      : []),
    ...(stats.context_window ? [["Context window", `${fmtNum(stats.context_window)} tokens`] as [string, string]] : []),
    ...(stats.rag
      ? [["Knowledge", `${stats.rag.chunks} source(s)${stats.rag.method ? ` · ${stats.rag.method}` : ""} · ${fmtMs(stats.rag.ms)}`] as [string, string]]
      : []),
    ...(stats.images ? [["Images", String(stats.images)] as [string, string]] : []),
    ...(stats.thinking != null ? [["Thinking", stats.thinking ? "on" : "off"] as [string, string]] : []),
    ...(stats.web_search ? [["Web search", "on"] as [string, string]] : []),
    ...(stats.stopped ? [["Status", "stopped early"] as [string, string]] : []),
  ];

  return (
    <div className="relative inline-flex items-center gap-1.5" ref={ref}>
      <button
        type="button"
        onClick={() => {
          // Open upward unless the button is too close to the top of the window.
          setBelow((ref.current?.getBoundingClientRect().top ?? 999) < 380);
          setOpen((o) => !o);
        }}
        title="Response details"
        aria-label="Response details"
        aria-expanded={open}
        className={`inline-flex items-center justify-center w-6 h-6 rounded-full border ${t.border} ${t.bgCard} ${t.textSecondary} ${t.bgHover} transition`}
      >
        <Info className="w-3.5 h-3.5" />
      </button>
      {stats.tokens_per_second ? (
        <span className={`text-[11px] tabular-nums ${t.textMuted}`}>
          {est}
          {stats.tokens_per_second} tok/s · {est}
          {fmtNum(stats.output_tokens)} tokens
        </span>
      ) : null}
      {open && (
        <div
          role="dialog"
          className={`absolute left-0 ${below ? "top-8" : "bottom-8"} z-40 w-[300px] rounded-xl border ${t.border} ${t.bgCard} shadow-2xl p-3 text-[12px]`}
        >
          <p className={`font-medium mb-2 ${t.textPrimary}`}>Response details</p>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
            {rows.map(([k, v]) => (
              <React.Fragment key={k}>
                <dt className={t.textMuted}>{k}</dt>
                <dd className={`${t.textPrimary} text-right tabular-nums break-all`}>{v}</dd>
              </React.Fragment>
            ))}
          </dl>
          {stats.estimated && (
            <p className={`mt-2 text-[11px] ${t.textMuted}`}>
              ≈ The provider didn&apos;t report token counts; estimated from text length.
            </p>
          )}
        </div>
      )}
    </div>
  );
}

/** Numbered citations under an answer that used the knowledge base. */
export function SourcesList({ sources, t }: { sources?: MsgSource[]; t: Theme }) {
  const [openN, setOpenN] = useState<number | null>(null);
  if (!sources || sources.length === 0) return null;
  const active = sources.find((s) => s.n === openN);
  return (
    <div className="mt-2.5">
      <div className="flex flex-wrap gap-1.5">
        {sources.map((s) => (
          <button
            key={s.n}
            type="button"
            onClick={() => setOpenN((n) => (n === s.n ? null : s.n))}
            className={`inline-flex items-center gap-1.5 max-w-[240px] px-2 py-0.5 rounded-full border ${t.border} text-[11px] ${
              openN === s.n ? t.bgActive : t.bgCard
            } ${t.textSecondary}`}
            title={s.title}
          >
            <span className={`font-semibold ${t.accentText}`}>[{s.n}]</span>
            <span className="truncate">
              {s.title}
              {s.part ? ` · part ${s.part}` : ""}
            </span>
          </button>
        ))}
      </div>
      {active && (
        <div className={`mt-2 rounded-xl border ${t.border} ${t.bgCard} p-3 text-[12px] ${t.textSecondary}`}>
          <p className={`font-medium mb-1 ${t.textPrimary}`}>
            [{active.n}] {active.title}
            {active.part ? ` · part ${active.part}` : ""}
          </p>
          <p className="whitespace-pre-wrap">{active.snippet}…</p>
        </div>
      )}
    </div>
  );
}

/** Collapsible reasoning ("thinking") produced by reasoning models. */
export function Reasoning({ text, live, t }: { text?: string; live?: boolean; t: Theme }) {
  const [open, setOpen] = useState(false);
  if (!text) return null;
  return (
    <div className={`mb-2 rounded-xl border ${t.border} text-[12.5px]`}>
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className={`w-full flex items-center gap-2 px-3 py-1.5 ${t.textMuted}`}
      >
        <Brain className="w-3.5 h-3.5" />
        <span>{live ? "Thinking…" : "Reasoning"}</span>
        <ChevronDown className={`w-3.5 h-3.5 ml-auto transition ${open ? "rotate-180" : ""}`} />
      </button>
      {open && (
        <div className={`px-3 pb-2.5 whitespace-pre-wrap ${t.textMuted} max-h-64 overflow-y-auto`}>{text}</div>
      )}
    </div>
  );
}

export type Attachment = { id: string; title: string; kind: "doc" | "image" };

export function AttachmentChips({
  items,
  busy,
  onRemove,
  t,
}: {
  items: Attachment[];
  busy: boolean;
  onRemove: (id: string) => void;
  t: Theme;
}) {
  if (!items.length && !busy) return null;
  return (
    <div className="flex flex-wrap gap-1.5 mb-2">
      {items.map((a) => (
        <span
          key={a.id}
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full ${t.bgActive} text-xs ${t.accentText}`}
        >
          {a.kind === "image" ? <ImageIcon className="w-3 h-3" /> : <FileText className="w-3 h-3" />}
          <span className="truncate max-w-[200px]">{a.title}</span>
          <button type="button" onClick={() => onRemove(a.id)} title="Remove attachment">
            <X className="w-3 h-3" />
          </button>
        </span>
      ))}
      {busy && (
        <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full ${t.bgActive} text-xs ${t.textMuted}`}>
          <Paperclip className="w-3 h-3" /> Attaching…
        </span>
      )}
    </div>
  );
}

/** Nadia brand mark (same "N" tile as the NADIA-247 product). */
export function NadiaLogo({ size = 28, className = "", pulse = false }: { size?: number; className?: string; pulse?: boolean }) {
  const gid = React.useId().replace(/:/g, "");
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      role="img"
      aria-label="Nadia AI"
      className={`shrink-0 ${pulse ? "animate-pulse" : ""} ${className}`}
    >
      <defs>
        <linearGradient id={gid} x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#0F766E" />
          <stop offset="1" stopColor="#155E75" />
        </linearGradient>
      </defs>
      <rect width="64" height="64" rx="16" fill={`url(#${gid})`} />
      <path
        d="M20 44V20l24 24V20"
        fill="none"
        stroke="#fff"
        strokeWidth="6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}
