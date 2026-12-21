//! Inference engine abstraction + implementations.

pub mod gguf;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio::time::{sleep, Duration};
use tokio_stream::wrappers::ReceiverStream;
use velox_common::{GenerateRequest, TokenChunk};

pub use gguf::GgufEngine;

#[async_trait]
pub trait Engine: Send + Sync {
    async fn generate(
        &self,
        req: GenerateRequest,
    ) -> anyhow::Result<ReceiverStream<TokenChunk>>;
}

pub struct FakeEngine {
    pub delay_ms: u64,
}

#[async_trait]
impl Engine for FakeEngine {
    async fn generate(
        &self,
        req: GenerateRequest,
    ) -> anyhow::Result<ReceiverStream<TokenChunk>> {
        let (tx, rx) = mpsc::channel::<TokenChunk>(64);
        let delay = self.delay_ms;
        let max_tokens = req.max_tokens.unwrap_or(20).max(1);

        tokio::spawn(async move {
            let prefix = [
                "Hello", " from", " velox-serve", "!", " This", " is", " a",
                " streamed", " response", " to", ":", " ",
            ];
            let prompt_echo: String = req.prompt.chars().take(40).collect();

            for i in 0..max_tokens {
                sleep(Duration::from_millis(delay)).await;
                let token = if i < prefix.len() {
                    prefix[i].to_string()
                } else {
                    prompt_echo.clone()
                };
                if tx.send(TokenChunk { token, index: i }).await.is_err() {
                    break;
                }
            }
        });

        Ok(ReceiverStream::new(rx))
    }
}
