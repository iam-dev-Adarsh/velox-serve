use clap::Parser;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "velox-bench")]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:8080/v1/chat/completions")]
    url: String,
    #[arg(long, default_value = "Hello")]
    prompt: String,
    #[arg(long, default_value_t = 20)]
    max_tokens: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    println!("[bench] url={}", args.url);
    println!("[bench] prompt={}", args.prompt);
    println!("[bench] max_tokens={}", args.max_tokens);
    let client = reqwest::Client::new();
    let start = Instant::now();

    let resp = client
        .post(&args.url)
        .json(&serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": args.prompt}],
            "max_tokens": args.max_tokens,
            "stream": true,
        }))
        .send()
        .await?;

    println!("[bench] status={}", resp.status());
    println!("[bench] content_type={:?}", resp.headers().get("content-type"));
    println!("[bench] body_len_hdr={}", resp.content_length().unwrap_or(0));

    use futures::StreamExt;
    let mut stream = resp.bytes_stream();
    let mut total_bytes = 0usize;
    let mut count = 0usize;
    let mut first_token_at: Option<Instant> = None;
    let mut chunks = 0usize;
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        chunks += 1;
        total_bytes += chunk.len();
        if chunks == 1 {
            let s = String::from_utf8_lossy(&chunk);
            let preview: String = s.chars().take(200).collect();
            println!("[bench] chunk1(len={})[:200]={}", chunk.len(), preview);
        }
        let text = String::from_utf8_lossy(&chunk);
        for line in text.lines() {
            if line.starts_with("data: ") {
                if first_token_at.is_none() {
                    first_token_at = Some(Instant::now());
                }
                count += 1;
            }
        }
    }

    println!("[bench] chunks_received={}", chunks);
    println!("[bench] total_bytes={}", total_bytes);
    println!("[bench] count={}", count);

    let total = start.elapsed();
    let ttft = first_token_at.map(|t| t.duration_since(start).as_secs_f64() * 1000.0).unwrap_or(0.0);
    let toks = count as f64 / total.as_secs_f64();
    println!("tokens={}  ttft_ms={:.1}  tok/s={:.1}  total_ms={:.1}", count, ttft, toks, total.as_secs_f64() * 1000.0);
    Ok(())
}
