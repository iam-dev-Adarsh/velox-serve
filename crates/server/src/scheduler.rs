//! Iteration-level continuous batching scheduler.
//!
//! Incoming requests arrive on a bounded `tokio::sync::mpsc` channel. The
//! scheduler keeps three sets (waiting, running, finished), admits waiting
//! requests while KV blocks and slots are free, runs one decode step for every
//! running sequence per iteration, removes finished sequences at once and
//! sends each new token to that sequence's own bounded channel.
//!
//! When free blocks drop below a threshold the scheduler preempts the lowest
//! priority sequence (least recently stepped first on ties): its blocks are
//! freed and it goes back to the head of the waiting queue to resume later.

use async_trait::async_trait;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;
use velox_common::ChatMessage;

/// Manual limit: max concurrent sequences.
pub const MAX_RUNNING: usize = 16;
/// Manual limit: max context length in tokens.
pub const MAX_CONTEXT: usize = 2048;
/// KV block size in tokens (matches the engine block pool).
pub const BLOCK_TOKENS: usize = 16;

fn blocks_for(tokens: usize) -> usize {
    tokens.div_ceil(BLOCK_TOKENS)
}

/// One sequence the scheduler advances one token at a time. A real candle
/// sequence owns its KV state on the engine worker under its own id.
#[async_trait]
pub trait Sequence: Send {
    /// Tokens currently held in the context (prompt + generated so far).
    fn context_tokens(&self) -> usize;
    /// Produce the next token text. Ok(None) when the sequence is finished.
    async fn next_token(&mut self) -> Result<Option<String>, String>;
    /// Free this sequence's KV state at once (finish, cancel, disconnect).
    fn release(&mut self) {}
    /// Drop KV state but keep enough state to resume after preemption.
    fn preempt(&mut self) {
        self.release();
    }
}

/// Creates sequences from a prompt (a real model or a deterministic fake).
pub trait SequenceModel: Send + 'static {
    fn start(
        &mut self,
        prompt: &str,
        messages: &[ChatMessage],
        max_tokens: usize,
    ) -> Result<Box<dyn Sequence>, String>;
}

pub enum SchedulerCommand {
    Submit {
        id: u64,
        prompt: String,
        messages: Vec<ChatMessage>,
        max_tokens: usize,
        /// Larger value = more important. The lowest priority sequence is
        /// preempted first.
        priority: i64,
        /// Per-sequence bounded channel back to its SSE stream.
        reply: mpsc::Sender<SeqEvent>,
    },
    /// Stop one sequence (client disconnect or explicit cancel) and free its
    /// KV blocks on the next scheduler iteration.
    Cancel { id: u64 },
}

/// Events the scheduler sends to one sequence's SSE stream.
pub enum SeqEvent {
    Token(String),
    Done,
    Error(String),
}

#[derive(Clone, Copy, Debug)]
pub struct SchedulerConfig {
    pub max_running: usize,
    pub max_context: usize,
    pub total_blocks: usize,
    /// Free blocks below this count trigger preemption.
    pub preempt_threshold: usize,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_running: MAX_RUNNING,
            max_context: MAX_CONTEXT,
            total_blocks: 128,
            preempt_threshold: 2,
        }
    }
}

/// Lock-free counters shared with the HTTP layer (`GET /metrics`).
#[derive(Default)]
pub struct SchedulerMetrics {
    waiting: AtomicUsize,
    running: AtomicUsize,
    finished_total: AtomicU64,
    preemptions: AtomicU64,
    rejected_total: AtomicU64,
    free_blocks: AtomicUsize,
    total_blocks: AtomicUsize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SchedulerSnapshot {
    pub waiting: usize,
    pub running: usize,
    pub finished_total: u64,
    pub preemptions: u64,
    pub rejected_total: u64,
    pub free_blocks: usize,
    pub total_blocks: usize,
}

impl SchedulerMetrics {
    pub fn snapshot(&self) -> SchedulerSnapshot {
        SchedulerSnapshot {
            waiting: self.waiting.load(Ordering::Relaxed),
            running: self.running.load(Ordering::Relaxed),
            finished_total: self.finished_total.load(Ordering::Relaxed),
            preemptions: self.preemptions.load(Ordering::Relaxed),
            rejected_total: self.rejected_total.load(Ordering::Relaxed),
            free_blocks: self.free_blocks.load(Ordering::Relaxed),
            total_blocks: self.total_blocks.load(Ordering::Relaxed),
        }
    }
}

struct Waiting {
    id: u64,
    seq: Box<dyn Sequence>,
    reply: mpsc::Sender<SeqEvent>,
    priority: i64,
    max_tokens: usize,
    produced: usize,
}

struct Running {
    id: u64,
    seq: Box<dyn Sequence>,
    reply: mpsc::Sender<SeqEvent>,
    priority: i64,
    max_tokens: usize,
    produced: usize,
    blocks: usize,
    last_step: u64,
}

pub struct Scheduler {
    config: SchedulerConfig,
    rx: mpsc::Receiver<SchedulerCommand>,
    model: Box<dyn SequenceModel>,
    metrics: Arc<SchedulerMetrics>,
    waiting: VecDeque<Waiting>,
    running: Vec<Running>,
    finished_total: u64,
    preemptions: u64,
    rejected_total: u64,
    free_blocks: usize,
    tick: u64,
    closed: bool,
}

impl Scheduler {
    pub fn new(
        config: SchedulerConfig,
        rx: mpsc::Receiver<SchedulerCommand>,
        model: Box<dyn SequenceModel>,
        metrics: Arc<SchedulerMetrics>,
    ) -> Self {
        let free_blocks = config.total_blocks;
        Self {
            config,
            rx,
            model,
            metrics,
            waiting: VecDeque::new(),
            running: Vec::new(),
            finished_total: 0,
            preemptions: 0,
            rejected_total: 0,
            free_blocks,
            tick: 0,
            closed: false,
        }
    }

    pub async fn run(mut self) {
        self.publish();
        loop {
            self.drain_commands();
            if self.closed && self.waiting.is_empty() && self.running.is_empty() {
                self.publish();
                break;
            }
            if self.waiting.is_empty() && self.running.is_empty() {
                self.publish();
                // Idle: sleep until a request arrives or the channel closes.
                match self.rx.recv().await {
                    Some(cmd) => self.handle_command(cmd),
                    None => self.closed = true,
                }
                continue;
            }
            self.iteration().await;
            self.publish();
            tokio::task::yield_now().await;
        }
    }

    fn publish(&self) {
        let m = &self.metrics;
        m.waiting.store(self.waiting.len(), Ordering::Relaxed);
        m.running.store(self.running.len(), Ordering::Relaxed);
        m.finished_total.store(self.finished_total, Ordering::Relaxed);
        m.preemptions.store(self.preemptions, Ordering::Relaxed);
        m.rejected_total.store(self.rejected_total, Ordering::Relaxed);
        m.free_blocks.store(self.free_blocks, Ordering::Relaxed);
        m.total_blocks
            .store(self.config.total_blocks, Ordering::Relaxed);
    }

    fn drain_commands(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(cmd) => self.handle_command(cmd),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    self.closed = true;
                    break;
                }
            }
        }
    }

    fn handle_command(&mut self, cmd: SchedulerCommand) {
        match cmd {
            SchedulerCommand::Cancel { id } => {
                self.cancel(id);
            }
            SchedulerCommand::Submit {
                id,
                prompt,
                messages,
                max_tokens,
                priority,
                reply,
            } => {
                let max_tokens = max_tokens.max(1);
                let mut seq = match self.model.start(&prompt, &messages, max_tokens) {
                    Ok(seq) => seq,
                    Err(err) => {
                        self.rejected_total += 1;
                        let _ = reply.try_send(SeqEvent::Error(err));
                        return;
                    }
                };
                let context = seq.context_tokens();

                // Clean rejection: over the context limit or larger than the pool.
                if context + max_tokens > self.config.max_context {
                    self.rejected_total += 1;
                    let _ = reply.try_send(SeqEvent::Error(format!(
                        "context length {} exceeds max context {} tokens",
                        context + max_tokens,
                        self.config.max_context
                    )));
                    return;
                }
                let worst_case_blocks = blocks_for(context + max_tokens);
                if worst_case_blocks > self.config.total_blocks {
                    self.rejected_total += 1;
                    let _ = reply.try_send(SeqEvent::Error(format!(
                        "request needs {worst_case_blocks} KV blocks, pool has {}",
                        self.config.total_blocks
                    )));
                    return;
                }

                self.waiting.push_back(Waiting {
                    id,
                    seq,
                    reply,
                    priority,
                    max_tokens,
                    produced: 0,
                });
            }
        }
    }

    /// Remove a sequence from waiting or running and return its blocks to the
    /// pool immediately (used for client disconnect and explicit cancel).
    fn cancel(&mut self, id: u64) {
        if let Some(pos) = self.waiting.iter().position(|w| w.id == id) {
            if let Some(mut w) = self.waiting.remove(pos) {
                w.seq.release();
            }
        }
        if let Some(pos) = self.running.iter().position(|r| r.id == id) {
            let mut r = self.running.remove(pos);
            r.seq.release();
            self.free_blocks += r.blocks;
        }
    }

    /// One scheduler iteration: preempt if tight, admit waiting work, then
    /// run one decode step for every running sequence.
    async fn iteration(&mut self) {
        self.tick += 1;

        // Drop waiting requests whose client already disconnected.
        while let Some(front) = self.waiting.front() {
            if front.reply.is_closed() {
                self.waiting.pop_front();
            } else {
                break;
            }
        }

        // 1. Pool tight: preempt the lowest priority sequence (LRU tie-break).
        while self.free_blocks < self.config.preempt_threshold && self.running.len() > 1 {
            if !self.preempt_one() {
                break;
            }
        }

        // 2. Admit waiting requests into free KV blocks and free slots.
        while self.running.len() < self.config.max_running {
            let Some(front) = self.waiting.front() else {
                break;
            };
            let needed = blocks_for(front.seq.context_tokens());
            let has_blocks = self.free_blocks >= needed;
            // Keep the threshold reserve once something is already running so
            // a just-preempted sequence does not bounce straight back in.
            let roomy = self.free_blocks >= needed + self.config.preempt_threshold
                || self.running.is_empty();
            if !has_blocks || !roomy {
                break;
            }
            let w = self.waiting.pop_front().expect("front exists");
            self.free_blocks -= needed;
            self.running.push(Running {
                id: w.id,
                seq: w.seq,
                reply: w.reply,
                priority: w.priority,
                max_tokens: w.max_tokens,
                produced: w.produced,
                blocks: needed,
                last_step: self.tick,
            });
        }

        // 3. One decode step for all running sequences together.
        let mut i = 0;
        while i < self.running.len() {
            // A disconnected client closes its reply channel. Free its KV
            // blocks before this iteration's decode step.
            if self.running[i].reply.is_closed() {
                self.finish_running(i);
                continue;
            }
            let needed = blocks_for(self.running[i].seq.context_tokens() + 1);
            if needed > self.running[i].blocks {
                if self.free_blocks == 0 && self.running.len() > 1 {
                    // Pool empty: preempt the lowest priority other sequence.
                    if let Some(victim) = self.victim_excluding(i) {
                        self.preempt_index(victim);
                        if victim < i {
                            i -= 1;
                        }
                    }
                }
                let still_needed = blocks_for(self.running[i].seq.context_tokens() + 1)
                    > self.running[i].blocks;
                if still_needed && self.free_blocks > 0 {
                    self.free_blocks -= 1;
                    self.running[i].blocks += 1;
                }
            }

            let token = self.running[i].seq.next_token().await;
            self.running[i].last_step = self.tick;

            match token {
                Ok(Some(text)) => {
                    self.running[i].produced += 1;
                    let produced = self.running[i].produced;
                    let max_tokens = self.running[i].max_tokens;
                    let reply = self.running[i].reply.clone();
                    let delivered = reply.send(SeqEvent::Token(text)).await.is_ok();
                    if produced >= max_tokens || !delivered {
                        if delivered {
                            let _ = reply.send(SeqEvent::Done).await;
                        }
                        self.finish_running(i);
                    } else {
                        i += 1;
                    }
                }
                Ok(None) => {
                    let reply = self.running[i].reply.clone();
                    let _ = reply.send(SeqEvent::Done).await;
                    self.finish_running(i);
                }
                Err(err) => {
                    let reply = self.running[i].reply.clone();
                    let _ = reply.send(SeqEvent::Error(err)).await;
                    self.finish_running(i);
                }
            }
        }
    }

    /// Remove a finished sequence at once and return its blocks to the pool.
    fn finish_running(&mut self, idx: usize) {
        let mut r = self.running.remove(idx);
        r.seq.release();
        self.free_blocks += r.blocks;
        self.finished_total += 1;
    }

    fn victim_excluding(&self, skip: usize) -> Option<usize> {
        let mut best: Option<(usize, i64, u64)> = None;
        for (idx, r) in self.running.iter().enumerate() {
            if idx == skip {
                continue;
            }
            let key = (r.priority, r.last_step);
            match best {
                None => best = Some((idx, key.0, key.1)),
                Some((_, bp, bt)) if (key.0, key.1) < (bp, bt) => {
                    best = Some((idx, key.0, key.1))
                }
                _ => {}
            }
        }
        best.map(|(idx, _, _)| idx)
    }

    fn preempt_one(&mut self) -> bool {
        let mut best: Option<(usize, i64, u64)> = None;
        for (idx, r) in self.running.iter().enumerate() {
            let key = (r.priority, r.last_step);
            match best {
                None => best = Some((idx, key.0, key.1)),
                Some((_, bp, bt)) if (key.0, key.1) < (bp, bt) => {
                    best = Some((idx, key.0, key.1))
                }
                _ => {}
            }
        }
        match best {
            Some((idx, _, _)) => {
                self.preempt_index(idx);
                true
            }
            None => false,
        }
    }

    /// Stop one running sequence's scheduling, free its blocks and put it at
    /// the head of the waiting queue so it resumes later.
    fn preempt_index(&mut self, idx: usize) {
        let mut r = self.running.remove(idx);
        r.seq.preempt();
        self.free_blocks += r.blocks;
        self.preemptions += 1;
        self.waiting.push_front(Waiting {
            id: r.id,
            seq: r.seq,
            reply: r.reply,
            priority: r.priority,
            max_tokens: r.max_tokens,
            produced: r.produced,
        });
    }
}

// ---------------------------------------------------------------------------
// Fake sequence model used by the FakeEngine server path and by the tests.
// ---------------------------------------------------------------------------

const FAKE_WORDS: &[&str] = &[
    "Speculative",
    "decoding",
    "pairs",
    "a",
    "small",
    "draft",
    "model",
    "with",
    "a",
    "large",
    "target",
    "model.",
    "The",
    "draft",
    "proposes",
    "K",
    "tokens;",
    "the",
    "target",
    "verifies",
    "them",
    "in",
    "a",
    "single",
    "parallel",
    "forward",
    "pass.",
    "Rejection",
    "sampling",
    "keeps",
    "the",
    "output",
    "distribution",
    "identical",
    "to",
    "the",
    "standalone",
    "target",
    "model.",
];

pub struct FakeSeqModel;

struct FakeSeq {
    context: usize,
    produced: usize,
    max_tokens: usize,
}

impl FakeSeq {
    fn sync_next(&mut self) -> Option<String> {
        if self.produced >= self.max_tokens {
            return None;
        }
        let word = FAKE_WORDS[self.produced % FAKE_WORDS.len()];
        self.produced += 1;
        self.context += 1;
        Some(format!("{word} "))
    }
}

#[async_trait]
impl Sequence for FakeSeq {
    fn context_tokens(&self) -> usize {
        self.context
    }

    async fn next_token(&mut self) -> Result<Option<String>, String> {
        Ok(self.sync_next())
    }
}

impl SequenceModel for FakeSeqModel {
    fn start(
        &mut self,
        prompt: &str,
        _messages: &[ChatMessage],
        max_tokens: usize,
    ) -> Result<Box<dyn Sequence>, String> {
        // Prompt words plus the ChatML wrapper tokens.
        let prompt_tokens = prompt.split_whitespace().count().max(1) + 5;
        Ok(Box::new(FakeSeq {
            context: prompt_tokens,
            produced: 0,
            max_tokens,
        }))
    }
}

// ---------------------------------------------------------------------------
// Real candle engine behind the scheduler. Every sequence gets its own KV
// state (forked weights with a private KV cache) on the engine worker thread.
// ---------------------------------------------------------------------------

pub struct GgufSeqModel {
    shared: Arc<velox_engine::GgufInner>,
    draft_k: usize,
}

impl GgufSeqModel {
    pub fn new(shared: Arc<velox_engine::GgufInner>, draft_k: usize) -> Self {
        Self { shared, draft_k }
    }
}

impl SequenceModel for GgufSeqModel {
    fn start(
        &mut self,
        prompt: &str,
        messages: &[ChatMessage],
        max_tokens: usize,
    ) -> Result<Box<dyn Sequence>, String> {
        let msgs: Vec<ChatMessage> = if messages.is_empty() {
            vec![ChatMessage {
                role: "user".to_string(),
                content: prompt.to_string(),
            }]
        } else {
            messages.to_vec()
        };
        let seq = velox_engine::GgufSequence::new(
            self.shared.clone(),
            &msgs,
            max_tokens,
            self.draft_k,
        )
        .map_err(|e| format!("engine start failed: {e}"))?;
        Ok(Box::new(RealSeq { seq }))
    }
}

struct RealSeq {
    seq: velox_engine::GgufSequence,
}

#[async_trait]
impl Sequence for RealSeq {
    fn context_tokens(&self) -> usize {
        self.seq.context_tokens()
    }

    async fn next_token(&mut self) -> Result<Option<String>, String> {
        self.seq.next_token().await.map_err(|e| e.to_string())
    }

    fn release(&mut self) {
        self.seq.release();
    }

    fn preempt(&mut self) {
        self.seq.preempt();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn(
        cfg: SchedulerConfig,
    ) -> (
        mpsc::Sender<SchedulerCommand>,
        Arc<SchedulerMetrics>,
        tokio::task::JoinHandle<()>,
    ) {
        let (tx, rx) = mpsc::channel(64);
        let metrics = Arc::new(SchedulerMetrics::default());
        let scheduler = Scheduler::new(cfg, rx, Box::new(FakeSeqModel), metrics.clone());
        let handle = tokio::spawn(scheduler.run());
        (tx, metrics, handle)
    }

    async fn submit(
        tx: &mpsc::Sender<SchedulerCommand>,
        prompt: &str,
        max_tokens: usize,
        priority: i64,
    ) -> mpsc::Receiver<SeqEvent> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let (reply_tx, reply_rx) = mpsc::channel(256);
        tx.send(SchedulerCommand::Submit {
            id,
            prompt: prompt.to_string(),
            messages: Vec::new(),
            max_tokens,
            priority,
            reply: reply_tx,
        })
        .await
        .unwrap();
        reply_rx
    }

    async fn wait_for<F: Fn(&SchedulerSnapshot) -> bool>(
        metrics: &Arc<SchedulerMetrics>,
        cond: F,
    ) -> SchedulerSnapshot {
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let snap = metrics.snapshot();
            if cond(&snap) {
                return snap;
            }
            if tokio::time::Instant::now() >= deadline {
                return snap;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }

    #[tokio::test]
    async fn client_disconnect_frees_blocks_within_one_iteration() {
        let (tx, metrics, handle) = spawn(SchedulerConfig::default());
        let prompt = "one two three four five";
        // Long request with a small reply channel: the scheduler blocks once
        // the client stops reading, then the dropped receiver cancels it.
        let reply = submit(&tx, prompt, 1000, 1).await;
        let running = wait_for(&metrics, |s| s.running == 1).await;
        assert_eq!(running.running, 1);
        assert!(running.free_blocks < running.total_blocks);
        drop(reply);
        let after = wait_for(&metrics, |s| s.running == 0).await;
        assert_eq!(after.running, 0);
        assert_eq!(after.free_blocks, after.total_blocks);
        assert_eq!(after.waiting, 0);
        drop(tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn requests_beyond_max_running_queue_and_all_finish() {
        let (tx, rx) = mpsc::channel(64);
        let metrics = Arc::new(SchedulerMetrics::default());
        let mut sched = Scheduler::new(
            SchedulerConfig::default(),
            rx,
            Box::new(FakeSeqModel),
            metrics,
        );
        let mut receivers = Vec::new();
        for i in 0..17u64 {
            let (reply_tx, reply_rx) = mpsc::channel(256);
            receivers.push(reply_rx);
            sched.handle_command(SchedulerCommand::Submit {
                id: i + 1,
                prompt: "one two three four five".to_string(),
                messages: Vec::new(),
                max_tokens: 20,
                priority: 1,
                reply: reply_tx,
            });
        }
        assert_eq!(sched.waiting.len(), 17);
        sched.iteration().await;
        // Only 16 sequences run at once; the 17th waits in the queue.
        assert_eq!(sched.running.len(), MAX_RUNNING);
        assert_eq!(sched.running.len(), 16);
        assert_eq!(sched.waiting.len(), 1);
        let mut guard = 0;
        while !sched.running.is_empty() || !sched.waiting.is_empty() {
            sched.iteration().await;
            guard += 1;
            assert!(guard < 1000, "scheduler did not drain");
        }
        assert_eq!(sched.finished_total, 17);
        assert_eq!(sched.free_blocks, sched.config.total_blocks);
        for mut reply_rx in receivers {
            let mut tokens = 0usize;
            while let Some(ev) = reply_rx.recv().await {
                match ev {
                    SeqEvent::Token(_) => tokens += 1,
                    SeqEvent::Done => break,
                    SeqEvent::Error(e) => panic!("unexpected error: {e}"),
                }
            }
            assert_eq!(tokens, 20);
        }
        drop(tx);
    }

    #[test]
    fn cancel_command_frees_blocks_for_running_and_waiting() {
        let (tx, rx) = mpsc::channel(4);
        let metrics = Arc::new(SchedulerMetrics::default());
        let mut sched = Scheduler::new(
            SchedulerConfig::default(),
            rx,
            Box::new(FakeSeqModel),
            metrics,
        );
        // Waiting sequence: cancel removes it from the queue.
        let (r1, _rx1) = mpsc::channel(4);
        sched.handle_command(SchedulerCommand::Submit {
            id: 1,
            prompt: "a b c".to_string(),
            messages: Vec::new(),
            max_tokens: 100,
            priority: 1,
            reply: r1,
        });
        assert_eq!(sched.waiting.len(), 1);
        sched.handle_command(SchedulerCommand::Cancel { id: 1 });
        assert!(sched.waiting.is_empty());
        assert_eq!(sched.free_blocks, sched.config.total_blocks);

        // Running sequence using 3 blocks: cancel frees them immediately.
        let mut model = FakeSeqModel;
        let seq = model.start("a b c", &[], 1000).unwrap();
        let (r2, _rx2) = mpsc::channel(4);
        sched.running.push(Running {
            id: 2,
            seq,
            reply: r2,
            priority: 1,
            max_tokens: 1000,
            produced: 0,
            blocks: 3,
            last_step: 0,
        });
        sched.free_blocks -= 3;
        assert_eq!(sched.free_blocks, sched.config.total_blocks - 3);
        sched.handle_command(SchedulerCommand::Cancel { id: 2 });
        assert!(sched.running.is_empty());
        assert_eq!(sched.free_blocks, sched.config.total_blocks);
        drop(tx);
    }

    async fn collect(mut rx: mpsc::Receiver<SeqEvent>) -> (Vec<String>, Option<String>) {
        let mut tokens = Vec::new();
        let mut error = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                SeqEvent::Token(t) => tokens.push(t),
                SeqEvent::Done => break,
                SeqEvent::Error(e) => {
                    error = Some(e);
                    break;
                }
            }
        }
        (tokens, error)
    }

    #[tokio::test]
    async fn three_concurrent_requests_finish_without_head_of_line_blocking() {
        let (tx, metrics, handle) = spawn(SchedulerConfig::default());
        let prompt = "one two three four five";

        // Long request first, then a short one and a medium one.
        let long = submit(&tx, prompt, 40, 1).await;
        let short = submit(&tx, prompt, 3, 1).await;
        let mid = submit(&tx, prompt, 12, 1).await;

        // The short request finishes while the two longer ones are still
        // running: the long request does not block it behind its own tokens.
        let (short_tokens, short_err) = collect(short).await;
        assert!(short_err.is_none());
        assert_eq!(short_tokens.len(), 3);
        let during = metrics.snapshot();
        assert_eq!(during.finished_total, 1);
        assert_eq!(during.running, 2, "long and mid must still be running");
        assert_eq!(during.waiting, 0);

        let (mid_tokens, mid_err) = collect(mid).await;
        let (long_tokens, long_err) = collect(long).await;
        assert!(mid_err.is_none());
        assert!(long_err.is_none());
        assert_eq!(mid_tokens.len(), 12);
        assert_eq!(long_tokens.len(), 40);

        let end = metrics.snapshot();
        assert_eq!(end.finished_total, 3);
        assert_eq!(end.waiting, 0);
        assert_eq!(end.running, 0);
        assert_eq!(end.free_blocks, end.total_blocks);

        drop(tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn finished_sequence_frees_its_blocks_at_once() {
        let cfg = SchedulerConfig {
            max_running: MAX_RUNNING,
            max_context: MAX_CONTEXT,
            total_blocks: 4,
            preempt_threshold: 0,
        };
        let (tx, metrics, handle) = spawn(cfg);
        let prompt = "one two three four five";

        let short = submit(&tx, prompt, 3, 1).await;
        let long = submit(&tx, prompt, 30, 1).await;

        let (short_tokens, _) = collect(short).await;
        assert_eq!(short_tokens.len(), 3);
        // The finished sequence's block is already back in the pool while the
        // long sequence (context still under 16 tokens -> 1 block) runs on.
        let during = metrics.snapshot();
        assert_eq!(during.finished_total, 1);
        assert_eq!(during.running, 1);
        assert_eq!(during.free_blocks, 3);
        assert_eq!(during.total_blocks, 4);

        let (long_tokens, long_err) = collect(long).await;
        assert!(long_err.is_none());
        assert_eq!(long_tokens.len(), 30);
        let end = metrics.snapshot();
        assert_eq!(end.finished_total, 2);
        assert_eq!(end.running, 0);
        assert_eq!(end.free_blocks, 4);

        drop(tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn small_pool_preempts_lowest_priority_and_resumes_it_later() {
        let cfg = SchedulerConfig {
            max_running: MAX_RUNNING,
            max_context: MAX_CONTEXT,
            total_blocks: 4,
            preempt_threshold: 1,
        };
        let (tx, metrics, handle) = spawn(cfg);
        let prompt = "one two three four five";

        let high = submit(&tx, prompt, 40, 10).await;
        let low = submit(&tx, prompt, 20, 1).await;

        let (low_tokens, low_err) = collect(low).await;
        assert!(low_err.is_none(), "preempted request must finish cleanly");
        assert_eq!(
            low_tokens.len(),
            20,
            "tokens before and after preemption are all delivered"
        );
        let (high_tokens, high_err) = collect(high).await;
        assert!(high_err.is_none());
        assert_eq!(high_tokens.len(), 40);

        let end = metrics.snapshot();
        assert!(end.preemptions >= 1, "lowest priority sequence is preempted");
        assert_eq!(end.finished_total, 2);
        assert_eq!(end.waiting, 0);
        assert_eq!(end.running, 0);
        assert_eq!(end.free_blocks, 4);

        drop(tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn scheduler_returns_to_zero_waiting_and_running_when_idle() {
        let (tx, metrics, handle) = spawn(SchedulerConfig::default());
        let a = submit(&tx, "alpha beta gamma", 5, 1).await;
        let b = submit(&tx, "alpha beta gamma", 6, 1).await;
        let c = submit(&tx, "alpha beta gamma", 7, 1).await;
        for rx in [a, b, c] {
            let (tokens, err) = collect(rx).await;
            assert!(err.is_none());
            assert!(!tokens.is_empty());
        }
        let end = metrics.snapshot();
        assert_eq!(end.waiting, 0);
        assert_eq!(end.running, 0);
        assert_eq!(end.finished_total, 3);
        assert_eq!(end.free_blocks, end.total_blocks);
        drop(tx);
        handle.await.unwrap();
    }

    #[tokio::test]
    async fn over_context_limit_is_rejected_cleanly() {
        let (tx, metrics, handle) = spawn(SchedulerConfig::default());
        let huge = "word ".repeat(2048);
        let rx = submit(&tx, &huge, 64, 1).await;
        let (tokens, err) = collect(rx).await;
        assert!(tokens.is_empty());
        assert!(err.unwrap_or_default().contains("max context"));
        let snap = metrics.snapshot();
        assert_eq!(snap.rejected_total, 1);
        assert_eq!(snap.waiting, 0);
        assert_eq!(snap.running, 0);
        assert_eq!(snap.free_blocks, snap.total_blocks);
        drop(tx);
        handle.await.unwrap();
    }

    // ------------------------------------------------------------------
    // Scheduler-level KV isolation and release hooks. The tracked model
    // keeps one KV vector per sequence (like the real forked candle model)
    // and records release/preempt calls.
    // ------------------------------------------------------------------

    use async_trait::async_trait;
    use std::sync::Mutex;

    #[derive(Default)]
    struct TrackedShared {
        next_id: AtomicU64,
        active: Mutex<Vec<u64>>,
        released: Mutex<Vec<u64>>,
        preempted: Mutex<Vec<u64>>,
        kv_tokens: Mutex<Vec<(u64, u32)>>,
    }

    fn tracked_prompt(prompt: &str) -> Vec<u32> {
        prompt
            .split_whitespace()
            .map(|w| {
                w.bytes()
                    .fold(1u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32))
            })
            .collect()
    }

    fn tracked_tokens(prompt: &str, max_tokens: usize) -> Vec<String> {
        let mut kv = tracked_prompt(prompt);
        let mut out = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let last = *kv.last().unwrap_or(&1);
            let tok = (last.wrapping_mul(3).wrapping_add(7) % 1000) + 1;
            kv.push(tok);
            out.push(format!("{tok} "));
        }
        out
    }

    struct TrackedModel {
        shared: Arc<TrackedShared>,
    }

    struct TrackedSeq {
        id: u64,
        shared: Arc<TrackedShared>,
        prompt: Vec<u32>,
        kv: Vec<u32>,
        emitted: Vec<u32>,
        produced: usize,
        max_tokens: usize,
    }

    impl TrackedSeq {
        fn drop_kv(&mut self) {
            self.shared.active.lock().unwrap().retain(|x| *x != self.id);
            if let Ok(mut kv) = self.shared.kv_tokens.lock() {
                kv.retain(|(id, _)| *id != self.id);
            }
            self.kv.clear();
        }
    }

    #[async_trait]
    impl Sequence for TrackedSeq {
        fn context_tokens(&self) -> usize {
            self.prompt.len() + self.emitted.len()
        }

        async fn next_token(&mut self) -> Result<Option<String>, String> {
            if self.produced >= self.max_tokens {
                return Ok(None);
            }
            if self.kv.is_empty() {
                // Fresh sequence or resume after preemption: re-prefill the
                // full context (prompt + already emitted tokens) from scratch.
                self.kv = self.prompt.clone();
                self.kv.extend_from_slice(&self.emitted);
            }
            let last = *self.kv.last().unwrap_or(&1);
            let tok = (last.wrapping_mul(3).wrapping_add(7) % 1000) + 1;
            self.kv.push(tok);
            self.emitted.push(tok);
            self.produced += 1;
            self.shared.kv_tokens.lock().unwrap().push((self.id, tok));
            Ok(Some(format!("{tok} ")))
        }

        fn release(&mut self) {
            self.shared.released.lock().unwrap().push(self.id);
            self.drop_kv();
        }

        fn preempt(&mut self) {
            self.shared.preempted.lock().unwrap().push(self.id);
            self.drop_kv();
        }
    }

    impl SequenceModel for TrackedModel {
        fn start(
            &mut self,
            prompt: &str,
            _messages: &[ChatMessage],
            max_tokens: usize,
        ) -> Result<Box<dyn Sequence>, String> {
            let id = self.shared.next_id.fetch_add(1, Ordering::Relaxed) + 1;
            let prompt = tracked_prompt(prompt);
            self.shared.active.lock().unwrap().push(id);
            let kv = prompt.clone();
            Ok(Box::new(TrackedSeq {
                id,
                shared: self.shared.clone(),
                prompt,
                kv,
                emitted: Vec::new(),
                produced: 0,
                max_tokens,
            }))
        }
    }

    fn spawn_tracked(
        cfg: SchedulerConfig,
        shared: Arc<TrackedShared>,
    ) -> (
        mpsc::Sender<SchedulerCommand>,
        Arc<SchedulerMetrics>,
        tokio::task::JoinHandle<()>,
    ) {
        let (tx, rx) = mpsc::channel(64);
        let metrics = Arc::new(SchedulerMetrics::default());
        let scheduler = Scheduler::new(
            cfg,
            rx,
            Box::new(TrackedModel {
                shared: shared.clone(),
            }),
            metrics.clone(),
        );
        let handle = tokio::spawn(scheduler.run());
        (tx, metrics, handle)
    }

    #[tokio::test]
    async fn concurrent_sequences_keep_isolated_kv_state() {
        let shared = Arc::new(TrackedShared::default());
        let (tx, rx) = mpsc::channel(64);
        let metrics = Arc::new(SchedulerMetrics::default());
        let mut sched = Scheduler::new(
            SchedulerConfig::default(),
            rx,
            Box::new(TrackedModel {
                shared: shared.clone(),
            }),
            metrics,
        );
        let (reply_a, mut rx_a) = mpsc::channel(64);
        let (reply_b, mut rx_b) = mpsc::channel(64);
        sched.handle_command(SchedulerCommand::Submit {
            id: 1,
            prompt: "alpha alpha".to_string(),
            messages: Vec::new(),
            max_tokens: 5,
            priority: 1,
            reply: reply_a,
        });
        sched.handle_command(SchedulerCommand::Submit {
            id: 2,
            prompt: "zeta zeta".to_string(),
            messages: Vec::new(),
            max_tokens: 5,
            priority: 1,
            reply: reply_b,
        });
        // One iteration advances both sequences: they run together.
        sched.iteration().await;
        assert_eq!(sched.running.len(), 2);
        assert_eq!(sched.running[0].produced, 1);
        assert_eq!(sched.running[1].produced, 1);
        let mut guard = 0;
        while !sched.running.is_empty() || !sched.waiting.is_empty() {
            sched.iteration().await;
            guard += 1;
            assert!(guard < 100);
        }
        assert_eq!(sched.free_blocks, sched.config.total_blocks);
        let mut tokens_a = Vec::new();
        while let Some(ev) = rx_a.recv().await {
            match ev {
                SeqEvent::Token(t) => tokens_a.push(t),
                SeqEvent::Done => break,
                SeqEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        let mut tokens_b = Vec::new();
        while let Some(ev) = rx_b.recv().await {
            match ev {
                SeqEvent::Token(t) => tokens_b.push(t),
                SeqEvent::Done => break,
                SeqEvent::Error(e) => panic!("unexpected error: {e}"),
            }
        }
        assert_eq!(tokens_a, tracked_tokens("alpha alpha", 5));
        assert_eq!(tokens_b, tracked_tokens("zeta zeta", 5));
        assert_ne!(tokens_a, tokens_b);
        assert!(shared.active.lock().unwrap().is_empty());
        assert_eq!(shared.released.lock().unwrap().len(), 2);
        drop(tx);
    }

    #[tokio::test]
    async fn finish_cancel_disconnect_and_preempt_release_kv_blocks() {
        // finish: blocks and KV released on completion.
        let shared = Arc::new(TrackedShared::default());
        let (tx, metrics, handle) = spawn_tracked(SchedulerConfig::default(), shared.clone());
        let rx = submit(&tx, "alpha alpha", 3, 1).await;
        let (tokens, err) = collect(rx).await;
        assert!(err.is_none());
        assert_eq!(tokens, tracked_tokens("alpha alpha", 3));
        let end = wait_for(&metrics, |s| s.running == 0).await;
        assert_eq!(end.free_blocks, end.total_blocks);
        assert_eq!(shared.released.lock().unwrap().len(), 1);
        assert!(shared.active.lock().unwrap().is_empty());

        drop(tx);
        handle.await.unwrap();

        // cancel: explicit Cancel frees the running sequence's blocks.
        let shared = Arc::new(TrackedShared::default());
        let (tx, rx) = mpsc::channel(64);
        let metrics = Arc::new(SchedulerMetrics::default());
        let mut sched = Scheduler::new(
            SchedulerConfig::default(),
            rx,
            Box::new(TrackedModel {
                shared: shared.clone(),
            }),
            metrics.clone(),
        );
        let (reply, _reply_rx) = mpsc::channel(64);
        sched.handle_command(SchedulerCommand::Submit {
            id: 7,
            prompt: "alpha alpha".to_string(),
            messages: Vec::new(),
            max_tokens: 100,
            priority: 1,
            reply,
        });
        sched.iteration().await;
        assert_eq!(sched.running.len(), 1);
        assert!(sched.free_blocks < sched.config.total_blocks);
        sched.handle_command(SchedulerCommand::Cancel { id: 7 });
        assert!(sched.running.is_empty());
        assert_eq!(sched.free_blocks, sched.config.total_blocks);
        assert_eq!(
            *shared.released.lock().unwrap(),
            vec![shared.next_id.load(Ordering::Relaxed)]
        );
        assert!(shared.active.lock().unwrap().is_empty());
        drop(tx);

        // disconnect: dropped client receiver frees blocks within one iteration.
        let shared = Arc::new(TrackedShared::default());
        let (tx, metrics, handle) = spawn_tracked(SchedulerConfig::default(), shared.clone());
        let reply = submit(&tx, "alpha alpha", 1000, 1).await;
        let running = wait_for(&metrics, |s| s.running == 1).await;
        assert_eq!(running.running, 1);
        assert!(running.free_blocks < running.total_blocks);
        drop(reply);
        let after = wait_for(&metrics, |s| s.running == 0).await;
        assert_eq!(after.free_blocks, after.total_blocks);
        assert_eq!(shared.released.lock().unwrap().len(), 1);
        assert!(shared.active.lock().unwrap().is_empty());
        drop(tx);
        handle.await.unwrap();

        // preempt: a full pool preempts the low-priority sequence (its KV is
        // dropped and re-prefilled on resume) and both finish cleanly.
        let shared = Arc::new(TrackedShared::default());
        let cfg = SchedulerConfig {
            max_running: MAX_RUNNING,
            max_context: MAX_CONTEXT,
            total_blocks: 3,
            preempt_threshold: 1,
        };
        let (tx, metrics, handle) = spawn_tracked(cfg, shared.clone());
        let high = submit(&tx, "alpha alpha alpha", 40, 10).await;
        let low = submit(&tx, "zeta zeta zeta", 20, 1).await;
        let (low_tokens, low_err) = collect(low).await;
        assert!(low_err.is_none());
        assert_eq!(low_tokens, tracked_tokens("zeta zeta zeta", 20));
        let (high_tokens, high_err) = collect(high).await;
        assert!(high_err.is_none());
        assert_eq!(high_tokens, tracked_tokens("alpha alpha alpha", 40));
        let end = wait_for(&metrics, |s| s.running == 0 && s.waiting == 0).await;
        assert!(end.preemptions >= 1);
        assert!(!shared.preempted.lock().unwrap().is_empty());
        assert_eq!(end.free_blocks, end.total_blocks);
        assert!(shared.active.lock().unwrap().is_empty());
        drop(tx);
        handle.await.unwrap();
    }
}
