//! Inference engine abstraction + implementations.

use async_trait::async_trait;
use tokio::time::{sleep, Duration};
use tokio_stream::wrappers::ReceiverStream;
use tokio::sync::mpsc;
use velox_common::{GenerateRequest, TokenChunk};

#[async_trait]
pub trait Engine: Send + Sync {
    /// Stream tokens for the given request.
    async fn generate(&self, req: GenerateRequest) -> anyhow::Result<ReceiverStream<TokenChunk>>;
}

/// Fake engine used for Day-1 vertical slice: emits canned tokens with a small delay.
pub struct FakeEngine {
    pub delay_ms: u64,
}

#[async_trait]
impl Engine for FakeEngine {
    async fn generate(&self, req: GenerateRequest) -> anyhow::Result<ReceiverStream<TokenChunk>> {
        let (tx, rx) = mpsc::channel::<TokenChunk>(64);
        let delay = self.delay_ms;
        let max_tokens = req.max_tokens.unwrap_or(20);

        tokio::spawn(async move {
            let canned = [
                "Hello", " from", " velox-serve", "!", " This", " is", " a", " streamed",
                " response", " to", ":", " ", &req.prompt.chars().take(40).collect::<String>(),
            ];
            for (i, t) in canned.iter().cycle().take(max_tokens).enumerate() {
                sleep(Duration::from_millis(delay)).await;
                if tx.send(TokenChunk { token: t.to_string(), index: i }).await.is_err() {
                    break;
                }
            }
        });

        Ok(ReceiverStream::new(rx))
    }
}
