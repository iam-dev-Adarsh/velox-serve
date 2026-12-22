import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "velox-serve",
  description:
    "Rust-powered LLM inference engine with SSE streaming, continuous batching, and quantized models on consumer GPUs.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body>{children}</body>
    </html>
  );
}
