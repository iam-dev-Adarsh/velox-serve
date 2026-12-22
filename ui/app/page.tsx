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

type ConnectionState = "live" | "replay" | "error";

type LiveMetrics = {
  throughput_tok_per_s: string;
  ttft_ms: string;
  vram_gb: string;
  speedup: string;
  accept_rate: string;
};

function useCompletion(
  apiUrl: string,
  prompt: string,
  maxTokens: number,
) {
  const [text, setText] = useState("");
  const [metrics, setMetrics] = useState<LiveMetrics>({
    throughput_tok_per_s: "\u2014",
    ttft_ms: "\u2014",
    vram_gb: "\u2014",
    speedup: "\u2014",
    accept_rate: "\u2014",
  });
  const [running, setRunning] = useState(false);
  const [done, setDone] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const start = useCallback(
    (signal: AbortSignal) => {
      setText("");
      setMetrics({
        throughput_tok_per_s: "\u2014",
        ttft_ms: "\u2014",
        vram_gb: "\u2014",
        speedup: "\u2014",
        accept_rate: "\u2014",
      });
      setRunning(true);
      setDone(false);
      const controller = new AbortController();
      abortRef.current = controller;
      if (signal) {
        signal.addEventListener("abort", () => controller.abort(), { once: true });
      }

      const startMs = performance.now();
      let firstTokenMs: number | null = null;
      let tokenCount = 0;

      fetch(`${apiUrl}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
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
            reader.read().then(({ done, value }) => {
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
                const payload = line.slice(6).trim();
                if (payload === "[DONE]") {
                  setDone(true);
                  setRunning(false);
                  continue;
                }
                try {
                  const ev = JSON.parse(payload);
                  const delta = ev.delta;
                  if (delta === undefined || delta === null) continue;
                  if (firstTokenMs === null) {
                    firstTokenMs = performance.now();
                  }
                  tokenCount += 1;
                  setText((prev) => prev + delta);
                  const now = performance.now();
                  const ttft = firstTokenMs !== null ? firstTokenMs - startMs : null;
                  const elapsed = now - startMs;
                  const tokPerSec =
                    elapsed > 0 && tokenCount > 1
                      ? ((tokenCount - 1) / (elapsed / 1000)).toFixed(1)
                      : "\u2014";
                  setMetrics((m) => ({
                    ...m,
                    throughput_tok_per_s: tokPerSec,
                    ttft_ms: ttft !== null ? ttft.toFixed(1) : m.ttft_ms,
                    vram_gb: m.vram_gb,
                    speedup: m.speedup,
                    accept_rate: m.accept_rate,
                  }));
                } catch {
                  /* skip malformed lines */
                }
              }
              read();
            });
          };
          read();
        })
        .catch((err) => {
          if (err.name === "AbortError") {
            setRunning(false);
            return;
          }
          setText((prev) => prev + `\n[error: ${err.message}]`);
          setRunning(false);
        });
    },
    [apiUrl, prompt, maxTokens],
  );

  const cancel = useCallback(() => {
    abortRef.current?.abort();
    setRunning(false);
  }, []);

  useEffect(() => {
    const handle = () => cancel();
    return () => {};
  }, [cancel]);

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
    if (typeof window === "undefined") return "";
    const env =
      (typeof process !== "undefined" && process.env) ? process.env : (window as any).__ENV__ || {};
    const raw =
      (env.NEXT_PUBLIC_API_URL as string) ||
      (window as any).__NEXT_PUBLIC_API_URL as string ||
      "";
    if (!raw) return "";
    return raw.replace(/\/+$/, "");
  });

  const [connection, setConnection] = useState<ConnectionState>("replay");
  const [prompt, setPrompt] = useState(PRESETS[0].prompt);
  const [maxTokens, setMaxTokens] = useState(64);

  const arb = useRef(useCompletion(apiUrl, prompt, maxTokens));
  const spec = useRef(useCompletion(apiUrl, prompt, maxTokens));

  useEffect(() => {
    arb.current = useCompletion(apiUrl, prompt, maxTokens);
    spec.current = useCompletion(apiUrl, prompt, maxTokens);
  }, [apiUrl, prompt, maxTokens]);

  const startRace = useCallback(() => {
    arb.current.start(new AbortSignal());
    spec.current.start(new AbortSignal());
    setConnection(apiUrl ? "live" : "replay");
  }, [apiUrl]);

  const stopRace = useCallback(() => {
    arb.current.cancel();
    spec.current.cancel();
  }, []);

  useEffect(() => {
    if (!apiUrl) {
      setConnection("replay");
      return;
    }
    const timer = setTimeout(() => {
      fetch(`${apiUrl}/health`, { method: "GET" })
        .then((r) => {
          if (r.ok) setConnection("live");
          else throw new Error(r.statusText);
        })
        .catch(() => setConnection("error"));
    }, 1500);
    return () => clearTimeout(timer);
  }, [apiUrl]);

  const kpiData = [
    {
      icon: Zap,
      label: "Throughput",
      value: arb.current.metrics.throughput_tok_per_s,
      unit: "tok/s",
      colorVar: "--primary",
    },
    {
      icon: Gauge,
      label: "TTFT",
      value: arb.current.metrics.ttft_ms,
      unit: "ms",
      colorVar: "--primary",
    },
    {
      icon: Activity,
      label: "VRAM",
      value: arb.current.metrics.vram_gb,
      unit: "GB",
      colorVar: "--primary",
    },
    {
      icon: Cpu,
      label: "Speedup",
      value: arb.current.metrics.speedup,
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
            {connection === "error" && (
              <span className="badge badge-soft" data-tone="destructive">
                <WifiOff size={12} />
                Endpoint unreachable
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
                heading="Qwen2.5-3B (Q4_K_M)"
                tag="target model"
                text={arb.current.text}
                running={arb.current.running}
              />
            </div>
            <div className="flex flex-col h-full">
              <div className="flex items-center justify-between mb-[var(--space-4)]">
                <h2 className="type-h3 text-foreground">Speculative</h2>
                <span className="liquid-chip">K=5 lookahead</span>
              </div>
              <Pane
                heading="Qwen2.5-0.5B + 3B"
                tag="draft + verify"
                text={spec.current.text}
                running={spec.current.running}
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
                disabled={arb.current.running}
                className="btn btn-primary"
              >
                {arb.current.running ? (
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
              {arb.current.running && (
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
                disabled={arb.current.running}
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

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            {PRESETS.map((p) => (
              <button
                key={p.label}
                onClick={() => {
                  setPrompt(p.prompt);
                  if (arb.current.running) {
                    stopRace();
                  }
                }}
                disabled={arb.current.running && prompt === p.prompt}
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
                    width: "0%",
                    transition: "width var(--duration-base) var(--ease-out)",
                  }}
                  title={arb.current.metrics.accept_rate}
                />
              </div>
              <span className="type-mono text-muted-foreground tabular-nums">
                {arb.current.metrics.accept_rate}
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
                href="/architecture"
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
