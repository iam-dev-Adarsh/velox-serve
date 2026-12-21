import type { Metadata } from "next";
import { Open_Sans } from "next/font/google";
import "./globals.css";

const openSans = Open_Sans({
  subsets: ["latin"],
  weight: ["300", "400", "500", "600", "700", "800"],
  display: "swap",
});

export const metadata: Metadata = {
  title: "velox-serve — High-Throughput LLM Inference Runtime",
  description:
    "Rust-powered LLM inference engine with SSE streaming, continuous batching, and quantized models on consumer GPUs.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className={`${openSans.className} min-h-screen antialiased`}>
        <div className="liquid-bg" />
        {children}
      </body>
    </html>
  );
}
