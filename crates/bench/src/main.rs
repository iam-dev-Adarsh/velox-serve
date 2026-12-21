use clap::Parser;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(name = "velox-bench")]
struct Args {
    #[arg(long, default_value = "http://127.0.0.1:8080/generate")]
    url: String,
    #[arg(long, default_value = "Hello")]
    prompt: String,
    #[arg(long, default_value_t = 20)]
    max_tokens: usize,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let client = reqwest::Client::new();
    let start = Instant::now();
    let mut first_token_at: Option<Instant> = None;
    let mut count = 0usize;

    let resp = client
        .post(&args.url)
        .json(&serde_json::json!({"prompt": args.prompt, "max_tokens": args.max_tokens}))
        .send()
        .await?;

    use futures::StreamExt;
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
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

    let total = start.elapsed();
    let ttft = first_token_at.map(|t| t.duration_since(start).as_secs_f64() * 1000.0).unwrap_or(0.0);
    let toks = count as f64 / total.as_secs_f64();
    println!("tokens={}  ttft_ms={:.1}  tok/s={:.1}  total_ms={:.1}", count, ttft, toks, total.as_secs_f64() * 1000.0);
    Ok(())
}
