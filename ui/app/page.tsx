"use client";

import { useState, useRef, useCallback } from "react";
import { motion } from "framer-motion";
import { Zap, Cpu, Gauge, Activity, Terminal, ArrowRight, Play, Square, Sparkles } from "lucide-react";

function GlassCard({ children, className = "", hover = true }: { children: React.ReactNode; className?: string; hover?: boolean }) {
  return (
    <div className={`glass glass-noise ${hover ? "transition-all duration-300 hover:scale-[1.02] hover:shadow-2xl" : ""} ${className}`}>
      {children}
    </div>
  );
}

function CTAButton({ children, onClick, variant = "primary", disabled = false }: { children: React.ReactNode; onClick?: () => void; variant?: "primary" | "ghost"; disabled?: boolean }) {
  const base = "relative inline-flex items-center gap-2 px-6 py-3 rounded-xl font-medium text-sm transition-all duration-200 overflow-hidden";
  const styles = variant === "primary" ? "bg-indigo-600 text-white hover:bg-indigo-500 shadow-lg shadow-indigo-500/25" : "bg-white/5 text-zinc-300 hover:bg-white/10 border border-white/10";
  return (
    <motion.button whileHover={{ scale: 1.03 }} whileTap={{ scale: 0.97 }} transition={{ type: "spring", stiffness: 400, damping: 17 }} onClick={onClick} disabled={disabled} className={`${base} ${styles} ${disabled ? "opacity-50 cursor-not-allowed" : ""}`}>
      <span className="relative z-10 flex items-center gap-2">{children}</span>
      {variant === "primary" && (
        <motion.div className="absolute inset-0 bg-gradient-to-r from-indigo-600 via-purple-600 to-indigo-600" animate={{ backgroundPosition: ["0% 50%", "100% 50%", "0% 50%"] }} transition={{ duration: 3, repeat: Infinity, ease: "linear" }} style={{ backgroundSize: "200% 100%", opacity: 0.6 }} />
      )}
    </motion.button>
  );
}

function MetricCard({ icon: Icon, label, value, unit, color }: { icon: any; label: string; value: string; unit: string; color: string }) {
  return (
    <GlassCard className="p-5">
      <div className="flex items-center gap-3 mb-3">
        <div className="w-9 h-9 rounded-lg flex items-center justify-center" style={{ background: color + "20" }}>
          <Icon size={18} style={{ color }} />
        </div>
        <span className="text-xs text-zinc-400 uppercase tracking-wider">{label}</span>
      </div>
      <div className="flex items-baseline gap-1">
        <span className="text-3xl font-bold text-white tabular-nums">{value}</span>
        <span className="text-sm text-zinc-500">{unit}</span>
      </div>
    </GlassCard>
  );
}

export default function Home() {
  const [prompt, setPrompt] = useState("Explain backpressure in distributed systems");
  const [response, setResponse] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [metrics, setMetrics] = useState({ ttft: "\u2014", toks: "\u2014", tokens: "0", totalMs: "\u2014" });
  const abortRef = useRef<AbortController | null>(null);

  const handleGenerate = useCallback(async () => {
    if (isStreaming) { abortRef.current?.abort(); setIsStreaming(false); return; }
    setResponse("");
    setMetrics({ ttft: "\u2014", toks: "\u2014", tokens: "0", totalMs: "\u2014" });
    setIsStreaming(true);
    const controller = new AbortController();
    abortRef.current = controller;
    const start = performance.now();
    let firstTokenTime: number | null = null;
    let tokenCount = 0;
    try {
      const res = await fetch("http://127.0.0.1:8080/generate", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, max_tokens: 64 }), signal: controller.signal,
      });
      const reader = res.body?.getReader();
      if (!reader) throw new Error("No response body");
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n");
        buffer = parts.pop() || "";
        for (const line of parts) {
          if (line.startsWith("data: ")) {
            try {
              const data = JSON.parse(line.slice(6));
              if (firstTokenTime === null) firstTokenTime = performance.now();
              tokenCount++;
              setResponse((prev) => prev + data.token);
              setMetrics({
                ttft: firstTokenTime ? (firstTokenTime - start).toFixed(1) : "\u2014",
                toks: tokenCount > 1 ? ((tokenCount - 1) / ((performance.now() - (firstTokenTime || start)) / 1000)).toFixed(1) : "\u2014",
                tokens: String(tokenCount),
                totalMs: (performance.now() - start).toFixed(1),
              });
            } catch { /* skip */ }
          }
        }
      }
    } catch (err: any) {
      if (err.name !== "AbortError") setResponse((prev) => prev + "\n[error: " + err.message + "]");
    } finally { setIsStreaming(false); }
  }, [prompt, isStreaming]);

  return (
    <main className="min-h-screen">
      <nav className="fixed top-0 left-0 right-0 z-50 px-6 py-4">
        <div className="max-w-7xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-indigo-600 flex items-center justify-center"><Zap size={16} className="text-white" /></div>
            <span className="font-semibold text-white">velox-serve</span>
          </div>
          <div className="hidden md:flex items-center gap-6 text-sm text-zinc-400">
            <a href="#playground" className="hover:text-white transition-colors">Playground</a>
            <a href="#metrics" className="hover:text-white transition-colors">Metrics</a>
            <a href="#architecture" className="hover:text-white transition-colors">Architecture</a>
            <a href="https://github.com/iam-dev-Adarsh/velox-serve" target="_blank" rel="noopener" className="hover:text-white transition-colors">GitHub</a>
          </div>
        </div>
      </nav>

      <section className="pt-32 pb-20 px-6">
        <div className="max-w-5xl mx-auto text-center">
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6 }} className="inline-flex items-center gap-2 px-4 py-1.5 rounded-full glass text-xs text-zinc-300 mb-6">
            <Sparkles size={14} className="text-indigo-400" /> Rust + CUDA + Wasm
          </motion.div>
          <motion.h1 initial={{ opacity: 0, y: 30 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.7, delay: 0.1 }} className="text-5xl md:text-7xl font-bold tracking-tight mb-6">
            <span className="bg-gradient-to-r from-white via-indigo-200 to-purple-300 bg-clip-text text-transparent">High-Throughput</span><br />
            <span className="bg-gradient-to-r from-indigo-400 via-purple-400 to-pink-400 bg-clip-text text-transparent">LLM Inference</span>
          </motion.h1>
          <motion.p initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, delay: 0.2 }} className="text-lg text-zinc-400 max-w-2xl mx-auto mb-8">
            OpenAI-compatible streaming endpoint engineered for consumer edge GPUs. Memory-safe Rust on the hot path, zero-copy token streaming, and reproducible benchmarks.
          </motion.p>
          <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.6, delay: 0.3 }} className="flex flex-col sm:flex-row items-center justify-center gap-4">
            <CTAButton onClick={() => document.getElementById("playground")?.scrollIntoView({ behavior: "smooth" })}><Play size={16} /> Try Playground</CTAButton>
            <CTAButton variant="ghost" onClick={() => window.open("https://github.com/iam-dev-Adarsh/velox-serve", "_blank")}><Terminal size={16} /> View Source <ArrowRight size={14} /></CTAButton>
          </motion.div>
        </div>
      </section>

      <section id="metrics" className="py-16 px-6">
        <div className="max-w-7xl mx-auto">
          <motion.h2 initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} className="text-2xl font-bold text-white mb-8 text-center">Live Performance</motion.h2>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <MetricCard icon={Zap} label="TTFT" value={metrics.ttft} unit="ms" color="#6366f1" />
            <MetricCard icon={Gauge} label="Throughput" value={metrics.toks} unit="tok/s" color="#a855f7" />
            <MetricCard icon={Activity} label="Tokens" value={metrics.tokens} unit="count" color="#3b82f6" />
            <MetricCard icon={Cpu} label="Latency" value={metrics.totalMs} unit="ms" color="#10b981" />
          </div>
        </div>
      </section>

      <section id="playground" className="py-16 px-6">
        <div className="max-w-4xl mx-auto">
          <motion.h2 initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} className="text-2xl font-bold text-white mb-8 text-center">Interactive Playground</motion.h2>
          <GlassCard className="p-6">
            <div className="mb-4">
              <label className="text-xs text-zinc-400 uppercase tracking-wider mb-2 block">Prompt</label>
              <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} className="w-full bg-white/5 border border-white/10 rounded-xl p-4 text-sm text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-indigo-500/50 focus:ring-1 focus:ring-indigo-500/25 resize-none transition-all" rows={3} placeholder="Enter your prompt..." />
            </div>
            <div className="flex items-center gap-3 mb-4">
              <CTAButton onClick={handleGenerate}>{isStreaming ? <><Square size={16} /> Stop</> : <><Play size={16} /> Generate</>}</CTAButton>
              {isStreaming && (<motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex items-center gap-2 text-xs text-zinc-500"><div className="w-2 h-2 rounded-full bg-green-500 glow-pulse" />Streaming...</motion.div>)}
            </div>
            <div className="bg-black/30 rounded-xl p-4 min-h-[120px] font-mono text-sm text-zinc-300 border border-white/5">
              {response || <span className="text-zinc-600">Response will appear here...</span>}
              {isStreaming && <motion.span animate={{ opacity: [1, 0] }} transition={{ duration: 0.8, repeat: Infinity }} className="inline-block w-2 h-4 bg-indigo-400 ml-0.5 align-middle" />}
            </div>
          </GlassCard>
        </div>
      </section>

      <section id="architecture" className="py-16 px-6">
        <div className="max-w-5xl mx-auto">
          <motion.h2 initial={{ opacity: 0, y: 20 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true }} className="text-2xl font-bold text-white mb-8 text-center">Architecture</motion.h2>
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {[{ name: "common", desc: "Shared types (serde). Single wire format.", color: "#6366f1" }, { name: "engine", desc: "Engine trait + FakeEngine + GgufEngine.", color: "#a855f7" }, { name: "server", desc: "axum HTTP + SSE streaming endpoint.", color: "#3b82f6" }, { name: "bench", desc: "TTFT, tok/s, latency client.", color: "#10b981" }].map((crate) => (
              <GlassCard key={crate.name} className="p-5">
                <div className="w-2 h-2 rounded-full mb-3" style={{ background: crate.color }} />
                <h3 className="font-mono text-sm font-bold text-white mb-1">{crate.name}</h3>
                <p className="text-xs text-zinc-400">{crate.desc}</p>
              </GlassCard>
            ))}
          </div>
          <GlassCard className="p-6 mt-6">
            <pre className="text-xs text-zinc-400 font-mono overflow-x-auto">{`velox-serve/`}</pre>
          </GlassCard>
        </div>
      </section>

      <footer className="py-12 px-6 border-t border-white/5">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <div className="w-6 h-6 rounded-md bg-indigo-600 flex items-center justify-center"><Zap size={12} className="text-white" /></div>
            <span className="text-sm text-zinc-400">velox-serve</span>
          </div>
          <div className="flex items-center gap-6 text-xs text-zinc-500">
            <a href="https://github.com/iam-dev-Adarsh/velox-serve" className="hover:text-zinc-300 transition-colors">GitHub</a>
            <span>MIT License</span>
            <span>Rust + CUDA + Wasm</span>
          </div>
        </div>
      </footer>
    </main>
  );
}
