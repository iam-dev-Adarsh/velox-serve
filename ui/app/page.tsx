"use client";

import { useState, useRef, useCallback, useEffect } from "react";
import {
  Zap,
  Cpu,
  Gauge,
  Activity,
  Play,
  Square,
  Github,
  BookOpen,
  Wifi,
  WifiOff,
} from "lucide-react";

const PRESETS = [
  {
    label: "Distributed systems",
    prompt: "Explain backpressure in distributed systems",
  },
  {
    label: "Speculative decoding",
    prompt: "How does speculative decoding speed up LLM inference?",
  },
  {
    label: "KV cache",
    prompt: "How does a Radix-tree KV cache reduce VRAM fragmentation?",
  },
];

type ConnectionState = "live" | "replay";

// Optional Bearer key for servers that enable per-tenant auth (VELOX_API_KEYS).
const API_KEY = (process.env.NEXT_PUBLIC_API_KEY as string) || "";

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return API_KEY ? { ...extra, Authorization: `Bearer ${API_KEY}` } : extra;
}

type LiveMetrics = {
  throughput_tok_per_s: string;
  ttft_ms: string;
  vram_gb: string;
  speedup: string;
  accept_rate: string;
  engine: string;
};

const EMPTY_METRICS: LiveMetrics = {
  throughput_tok_per_s: "\u2014",
  ttft_ms: "\u2014",
  vram_gb: "\u2014",
  speedup: "\u2014",
  accept_rate: "\u2014",
  engine: "",
};

/// "qwen2.5-0.5b-instruct-q4_k_m.gguf" -> "Qwen2.5-0.5B (Q4_K_M)"
function prettyModel(name: string): string {
  const base = name.replace(/\.gguf$/i, "");
  const match = base.match(/^(qwen[\d.]+)-([\d.]+b)/i);
  const quant = base.match(/q4_k_m/i) ? " (Q4_K_M)" : "";
  return match
    ? `${match[1].toUpperCase()}-${match[2].toUpperCase()}${quant}`
    : base;
}

type CapturedTelemetry = {
  run?: { response?: string };
  kpi_strip?: {
    throughput_tok_per_s?: number;
    ttft_ms?: number;
    vram_gb_used?: number;
    vram_gb_total?: number;
    speculative_speedup?: number;
    speculative_accept_rate?: number;
  };
};

const REPLAY_FALLBACK_TEXT =
  "Speculative decoding pairs a small draft model with a large target model. The draft proposes K tokens; the target verifies them in a single parallel forward pass. Rejection sampling keeps the output distribution identical to the standalone target model.";

function useCompletion(
  apiUrl: string,
  prompt: string,
  maxTokens: number,
  captured: CapturedTelemetry | null,
  onFallback: () => void,
) {
  const [text, setText] = useState("");
  const [metrics, setMetrics] = useState<LiveMetrics>(EMPTY_METRICS);
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(false);
  const abortRef = useRef<AbortController | null>(null);
  const timersRef = useRef<number[]>([]);

  const clearTimers = useCallback(() => {
    timersRef.current.forEach((id) => window.clearTimeout(id));
    timersRef.current = [];
  }, []);

  const start = useCallback(
    (mode: ConnectionState) => {
      clearTimers();
      abortRef.current?.abort();
      abortRef.current = null;
      setText("");
      setMetrics(EMPTY_METRICS);
      setRunning(true);
      setDone(false);

      const startMs = performance.now();
      let firstTokenMs: number | null = null;
      let tokenCount = 0;

      const pushToken = (delta: string, trackLive: boolean) => {
        if (firstTokenMs === null) firstTokenMs = performance.now();
        tokenCount += 1;
        setText((prev) => prev + delta);
        if (!trackLive) return;
        const now = performance.now();
        const ttft = firstTokenMs - startMs;
        const elapsed = now - startMs;
        const tokPerSec =
          elapsed > 0 && tokenCount > 1
            ? ((tokenCount - 1) / (elapsed / 1000)).toFixed(1)
            : "\u2014";
        setMetrics((m) => ({
          ...m,
          throughput_tok_per_s: tokPerSec,
          ttft_ms: ttft.toFixed(1),
        }));
      };

      // Replay path: stream the captured response at the captured pace and
      // show the captured KPI strip from public/captured_telemetry.json.
      const runReplay = () => {
        const k = captured?.kpi_strip || {};
        const reply = captured?.run?.response || REPLAY_FALLBACK_TEXT;
        const num = (n: number | undefined, digits: number) =>
          typeof n === "number" ? n.toFixed(digits) : "\u2014";
        setMetrics({
          throughput_tok_per_s: num(k.throughput_tok_per_s, 1),
          ttft_ms: num(k.ttft_ms, 1),
          vram_gb:
            typeof k.vram_gb_used === "number" &&
            typeof k.vram_gb_total === "number"
              ? `${k.vram_gb_used.toFixed(2)} / ${k.vram_gb_total.toFixed(2)}`
              : "\u2014",
          speedup: num(k.speculative_speedup, 1),
          accept_rate:
            typeof k.speculative_accept_rate === "number"
              ? `${Math.round(k.speculative_accept_rate * 100)}%`
              : "\u2014",
          engine: "",
        });
        const parts = reply.match(/\S+\s*/g) || [reply];
        const pace =
          typeof k.throughput_tok_per_s === "number" &&
          k.throughput_tok_per_s > 0
            ? 1000 / k.throughput_tok_per_s
            : 30;
        parts.forEach((tok, i) => {
          const id = window.setTimeout(() => {
            pushToken(tok, false);
            if (i === parts.length - 1) {
              setDone(true);
              setRunning(false);
            }
          }, (i + 1) * pace);
          timersRef.current.push(id);
        });
      };

      if (mode === "replay") {
        runReplay();
        return;
      }

      const controller = new AbortController();
      abortRef.current = controller;

      fetch(`${apiUrl}/v1/chat/completions`, {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({
          model: "Qwen2.5-3B-Instruct-Q4_K_M",
          messages: [{ role: "user", content: prompt }],
          max_tokens: maxTokens,
          stream: true,
          temperature: 0,
        }),
        signal: controller.signal,
      })
        .then((res) => {
          if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
          }
          return res.body?.getReader();
        })
        .then((reader) => {
          if (!reader) throw new Error("No response body");
          const decoder = new TextDecoder();
          let buf = "";
          const read = () => {
            reader
              .read()
              .then(({ done, value }) => {
              if (controller !== abortRef.current) return;
              if (done) {
                setDone(true);
                setRunning(false);
                return;
              }
              buf += decoder.decode(value, { stream: true });
              const lines = buf.split("\n");
              buf = lines.pop() || "";
              for (const line of lines) {
                if (!line.startsWith("data: ")) continue;
                const raw = line.slice(6);
                const payload = raw.trim();
                if (!payload) continue;
                if (payload === "[DONE]") {
                  setDone(true);
                  setRunning(false);
                  continue;
                }
                let delta: string | null = null;
                try {
                  const ev = JSON.parse(payload);
                  if (ev && typeof ev === "object") {
                    if (ev.telemetry === true) {
                      // Live telemetry snapshot sent by the server at stream end.
                      const num = (n: unknown, digits: number) =>
                        typeof n === "number" && Number.isFinite(n)
                          ? n.toFixed(digits)
                          : null;
                      const vramUsed = num(ev.vram_gb_used, 2);
                      const vramTotal = num(ev.vram_gb_total, 2);
                      const speedup = num(ev.speculative_speedup, 1);
                      const accept =
                        typeof ev.speculative_accept_rate === "number"
                          ? `${Math.round(ev.speculative_accept_rate * 100)}%`
                          : null;
                      setMetrics((m) => ({
                        ...m,
                        vram_gb:
                          vramUsed !== null && vramTotal !== null
                            ? `${vramUsed} / ${vramTotal}`
                            : m.vram_gb,
                        speedup: speedup ?? m.speedup,
                        accept_rate: accept ?? m.accept_rate,
                        engine:
                          typeof ev.engine === "string" && ev.engine
                            ? ev.engine
                            : m.engine,
                      }));
                      continue;
                    }
                    delta =
                      ev.delta ??
                      ev.token ??
                      ev.choices?.[0]?.delta?.content ??
                      ev.choices?.[0]?.text ??
                      null;
                  } else if (ev !== null) {
                    delta = String(ev);
                  }
                } catch {
                  // Not JSON: velox-server sends the raw token text after "data: ".
                  delta = raw;
                }
                if (!delta) continue;
                pushToken(delta, true);
              }
              read();
            })
            .catch((err) => {
              if (controller !== abortRef.current) return;
              if (err?.name === "AbortError") {
                setRunning(false);
                return;
              }
              // Stream dropped: fall back to captured replay telemetry.
              onFallback();
              runReplay();
            });
          };
          read();
        })
        .catch((err) => {
          if (controller !== abortRef.current) return;
          if (err?.name === "AbortError") {
            setRunning(false);
            return;
          }
          // Live endpoint unreachable: fall back to captured replay telemetry.
          onFallback();
          runReplay();
        });
    },
    [apiUrl, prompt, maxTokens, captured, clearTimers, onFallback],
  );

  const cancel = useCallback(() => {
    clearTimers();
    abortRef.current?.abort();
    setRunning(false);
  }, [clearTimers]);

  useEffect(
    () => () => {
      clearTimers();
      abortRef.current?.abort();
    },
    [clearTimers],
  );

  return { text, metrics, running, done, start, cancel };
}

type PaneHeader = {
  heading: string;
  tag: string;
};

function Pane({
  heading,
  tag,
  text,
  running,
}: {
  heading: string;
  tag: string;
  text: string;
  running: boolean;
}) {
  return (
    <div className="data-pane flex flex-col h-full min-h-0">
      <div className="flex items-center justify-between px-4 py-3 border-b border-input">
        <div className="flex items-center gap-3">
          <h3 className="type-h3 text-foreground font-medium">{heading}</h3>
          <span className="liquid-chip" style={{ background: "var(--muted)" }}>
            {tag}
          </span>
        </div>
        {running && (
          <span className="badge badge-soft" data-tone="success">
            <span className="w-1.5 h-1.5 rounded-full bg-success animate-pulse" />
            streaming
          </span>
        )}
      </div>
      <div className="flex-1 overflow-auto p-4 font-mono text-sm leading-relaxed text-card-foreground whitespace-pre-wrap break-words select-text">
        {text || <span className="text-muted-foreground">Response will appear here...</span>}
        {running && (
          <span className="inline-block w-2 h-4 bg-primary mt-0.5 align-middle animate-pulse" />
        )}
      </div>
    </div>
  );
}

export default function Home() {
  const [apiUrl, setApiUrl] = useState<string>(() => {
    const raw =
      (process.env.NEXT_PUBLIC_API_URL as string) ||
      (typeof window !== "undefined"
        ? ((window as any).__NEXT_PUBLIC_API_URL as string)
        : "") ||
      "";
    if (!raw) return "";
    return raw.replace(/\/+$/, "");
  });

  const [connection, setConnection] = useState<ConnectionState>("replay");
  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [maxTokens, setMaxTokens] = useState(64);
  const [captured, setCaptured] = useState<CapturedTelemetry | null>(null);

  const fallbackToReplay = useCallback(() => setConnection("replay"), []);

  const arb = useCompletion(apiUrl, prompt, maxTokens, captured, fallbackToReplay);
  const spec = useCompletion(apiUrl, prompt, maxTokens, captured, fallbackToReplay);
  const arbStart = arb.start;
  const specStart = spec.start;
  const arbCancel = arb.cancel;
  const specCancel = spec.cancel;

  const startRace = useCallback(() => {
    if (!prompt.trim()) return;
    const mode: ConnectionState =
      connection === "live" && apiUrl ? "live" : "replay";
    arbStart(mode);
    specStart(mode);
  }, [apiUrl, connection, prompt, arbStart, specStart]);

  const stopRace = useCallback(() => {
    arbCancel();
    specCancel();
  }, [arbCancel, specCancel]);

  // Load the captured telemetry used by the replay fallback.
  useEffect(() => {
    fetch("/captured_telemetry.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setCaptured(d as CapturedTelemetry);
      })
      .catch(() => {});
  }, []);

  // Live health check; on failure fall back to replay mode automatically.
  useEffect(() => {
    if (!apiUrl) {
      setConnection("replay");
      return;
    }
    let active = true;
    const timer = setTimeout(() => {
      fetch(`${apiUrl}/health`, { method: "GET", headers: authHeaders() })
        .then((r) => {
          if (!r.ok) throw new Error(String(r.status));
          if (active) setConnection("live");
        })
        .catch(() => {
          if (active) setConnection("replay");
        });
    }, 800);
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [apiUrl]);

  const acceptPct = (() => {
    const v = parseFloat(arb.metrics.accept_rate);
    return Number.isFinite(v) ? Math.max(0, Math.min(100, v)) : 0;
  })();

  const engineLabel = arb.metrics.engine
    ? prettyModel(arb.metrics.engine)
    : null;

  const kpiData = [
    {
      icon: Zap,
      label: "Throughput",
      value: arb.metrics.throughput_tok_per_s,
      unit: "tok/s",
      colorVar: "--primary",
    },
    {
      icon: Gauge,
      label: "TTFT",
      value: arb.metrics.ttft_ms,
      unit: "ms",
      colorVar: "--primary",
    },
    {
      icon: Activity,
      label: "VRAM",
      value: arb.metrics.vram_gb,
      unit: "GB",
      colorVar: "--primary",
    },
    {
      icon: Cpu,
      label: "Speedup",
      value: arb.metrics.speedup,
      unit: "x",
      colorVar: "--success",
    },
  ];

  return (
    <div className="min-h-screen bg-background">
      {/* Fixed violet/cyan glow behind the canvas */}
      <div className="page-canvas" aria-hidden="true" />

      {/* Top bar */}
      <header className="topbar">
        <div className="container flex items-center justify-between h-full">
          <div className="flex items-center gap-3">
            <span className="type-h2 text-primary font-semibold tracking-tight">
              velox-serve
            </span>
            <span className="liquid-chip">Rust + CUDA + Wasm</span>
            <span className="liquid-chip hidden sm:inline-flex">v0.1.0</span>
          </div>
          <div className="flex items-center gap-3">
            {connection === "live" && (
              <span className="badge badge-soft" data-tone="success">
                <Wifi size={12} />
                Live GPU Worker
              </span>
            )}
            {connection === "replay" && (
              <span className="badge badge-soft" data-tone="warning">
                <WifiOff size={12} />
                RTX 3050 Ti Replay Mode
              </span>
            )}
          </div>
        </div>
      </header>

      <main className="container section" style={{ paddingTop: "calc(56px + var(--space-12))" }}>
        {/* KPI strip — solid dark metric cards */}
        <section className="mb-[var(--space-12)]">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            {kpiData.map((kpi) => (
              <div
                key={kpi.label}
                className="metric-card"
                style={{ boxShadow: "var(--shadow-md)" }}
              >
                <div className="flex items-center gap-3 mb-[var(--space-3)]">
                  <div
                    className="w-9 h-9 rounded-md flex items-center justify-center"
                    style={{
                      background: `color-mix(in oklab, var(${kpi.colorVar}) 16%, var(--muted))`,
                      border: `1px solid color-mix(in oklab, var(${kpi.colorVar}) 24%, transparent)`,
                    }}
                  >
                    <kpi.icon size={16} className="text-muted-foreground" style={{ color: "var(" + kpi.colorVar + ")" }} />
                  </div>
                  <span className="type-label text-muted-foreground">{kpi.label}</span>
                </div>
                <div className="flex items-baseline gap-1">
                  <span
                    className="type-h2 font-semibold text-foreground tracking-tight tabular-nums"
                    style={{ color: "var(" + kpi.colorVar + ")" }}
                  >
                    {kpi.value}
                  </span>
                  <span className="type-small text-muted-foreground">{kpi.unit}</span>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Split pane: Autoregressive vs Speculative Race */}
        <section className="mb-[var(--space-12)]">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6" style={{ minHeight: "420px" }}>
            <div className="flex flex-col h-full">
              <div className="flex items-center justify-between mb-[var(--space-4)]">
                <h2 className="type-h3 text-foreground">Autoregressive</h2>
                <span className="liquid-chip">baseline</span>
              </div>
              <Pane
                heading={engineLabel ?? "Qwen2.5-3B (Q4_K_M)"}
                tag="target model"
                text={arb.text}
                running={arb.running}
              />
            </div>
            <div className="flex flex-col h-full">
              <div className="flex items-center justify-between mb-[var(--space-4)]">
                <h2 className="type-h3 text-foreground">Speculative</h2>
                <span className="liquid-chip">K=5 lookahead</span>
              </div>
              <Pane
                heading={engineLabel ?? "Qwen2.5-0.5B + 3B"}
                tag="draft + verify"
                text={spec.text}
                running={spec.running}
              />
            </div>
          </div>
        </section>

        {/* Controls + presets */}
        <section className="mb-[var(--space-12)]">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 mb-[var(--space-6)]">
            <div className="flex items-center gap-3">
              <button
                onClick={startRace}
                disabled={arb.running || !prompt.trim()}
                className="btn btn-primary"
              >
                {arb.running ? (
                  <>
                    <Square size={16} />
                    Stop
                  </>
                ) : (
                  <>
                    <Play size={16} />
                    Run Race
                  </>
                )}
              </button>
              {arb.running && (
                <button
                  onClick={stopRace}
                  className="btn btn-secondary"
                >
                  <Square size={16} />
                  Cancel
                </button>
              )}
            </div>

            <div className="flex items-center gap-3">
              <span className="type-label text-muted-foreground">max tokens</span>
              <select
                value={String(maxTokens)}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                disabled={arb.running}
                className="input"
                style={{
                  width: "auto",
                  height: "36px",
                  padding: "0 10px",
                  fontSize: "13px",
                  background: "var(--muted)",
                  borderColor: "var(--border)",
                  color: "var(--foreground)",
                  fontFamily: "var(--font-mono)",
                  fontWeight: "500",
                }}
              >
                <option value="16">16</option>
                <option value="32">32</option>
                <option value="64">64</option>
                <option value="128">128</option>
                <option value="256">256</option>
              </select>
            </div>
          </div>

          <div className="mb-[var(--space-4)]">
            <label
              htmlFor="prompt-input"
              className="type-label text-muted-foreground block mb-[var(--space-2)]"
            >
              Prompt
            </label>
            <textarea
              id="prompt-input"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
                  e.preventDefault();
                  if (!arb.running) startRace();
                }
              }}
              rows={2}
              placeholder="Type any prompt, or pick a preset below..."
              disabled={arb.running}
              className="input w-full"
              style={{
                height: "auto",
                minHeight: "64px",
                padding: "10px 12px",
                lineHeight: 1.5,
                resize: "vertical",
                fontFamily: "var(--font-sans)",
                fontSize: "14px",
                background: "var(--muted)",
                borderColor: "var(--border)",
                color: "var(--foreground)",
              }}
            />
            <p className="type-small text-muted-foreground mt-[var(--space-2)]">
              Press Ctrl+Enter to run. Presets below fill this box.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {PRESETS.map((p) => (
              <button
                key={p.label}
                onClick={() => {
                  setPrompt(p.prompt);
                  if (arb.running) {
                    stopRace();
                  }
                }}
                disabled={arb.running && prompt === p.prompt}
                className="preset-btn"
                aria-pressed={prompt === p.prompt}
              >
                <div className="mb-1">
                  <span className="liquid-chip">{p.label}</span>
                </div>
                <div className="type-body text-foreground leading-relaxed">{p.prompt}</div>
              </button>
            ))}
          </div>
        </section>

        {/* Speculative accept rate indicator */}
        <section className="mb-[var(--space-12)]">
          <div className="card-glass" style={{ padding: "var(--space-5)" }}>
            <div className="flex items-center gap-3 flex-wrap">
              <span className="type-label text-muted-foreground">Speculative acceptance rate</span>
              <div className="h-2 w-48 rounded-md bg-muted overflow-hidden border border-border">
                <div
                  className="h-full rounded-md"
                  style={{
                    background: "linear-gradient(90deg, var(--primary), var(--accent-foreground))",
                    width: `${acceptPct}%`,
                    transition: "width var(--duration-base) var(--ease-out)",
                  }}
                  title={arb.metrics.accept_rate}
                />
              </div>
              <span className="type-mono text-muted-foreground tabular-nums">
                {arb.metrics.accept_rate}
              </span>
              <span className="type-small text-muted-foreground">
                (alpha, live when speculative path is active)
              </span>
            </div>
          </div>
        </section>

        {/* Footer */}
        <footer className="pb-[var(--space-16)]" style={{ marginTop: "calc(-1 * var(--space-6))" }}>
          <div className="border-t border-border pt-[var(--space-6)] flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 text-sm text-muted-foreground">
            <div className="flex items-center gap-2">
              <span className="type-h2 text-primary font-semibold">velox-serve</span>
              <span className="type-small text-muted-foreground">v0.1.0</span>
            </div>
            <div className="flex items-center gap-5 flex-wrap">
              <a
                href="https://github.com/iam-dev-Adarsh/velox-serve"
                target="_blank"
                rel="noopener noreferrer"
                className="text-primary hover:text-accent-foreground transition-colors"
              >
                GitHub
              </a>
              <a
                href="https://github.com/iam-dev-Adarsh/velox-serve/blob/main/docs/architecture.md"
                className="text-primary hover:text-accent-foreground transition-colors"
              >
                Architecture
              </a>
              <span className="type-small text-muted-foreground">MIT License</span>
              <span className="type-small text-muted-foreground">Rust + CUDA + Wasm</span>
              <span className="type-small text-muted-foreground">Replay fallback: captured_telemetry.json</span>
            </div>
          </div>
        </footer>
      </main>
    </div>
  );
}
