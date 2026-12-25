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

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// Manual limit: max concurrent sequences.
pub const MAX_RUNNING: usize = 16;
/// Manual limit: max context length in tokens.
pub const MAX_CONTEXT: usize = 2048;
/// KV block size in tokens (matches the engine block pool).
pub const BLOCK_TOKENS: usize = 16;

fn blocks_for(tokens: usize) -> usize {
    tokens.div_ceil(BLOCK_TOKENS)
}

/// One sequence the scheduler advances one token at a time.
pub trait Sequence: Send {
    /// Tokens currently held in the context (prompt + generated so far).
    fn context_tokens(&self) -> usize;
    /// Produce the next token text. None when the sequence is finished.
    fn next_token(&mut self) -> Option<String>;
}

/// Creates sequences from a prompt (a real model or a deterministic fake).
pub trait SequenceModel: Send + 'static {
    fn start(&mut self, prompt: &str, max_tokens: usize) -> Box<dyn Sequence>;
}

pub enum SchedulerCommand {
    Submit {
        id: u64,
        prompt: String,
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
                max_tokens,
                priority,
                reply,
            } => {
                let max_tokens = max_tokens.max(1);
                let mut seq = self.model.start(&prompt, max_tokens);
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
            self.waiting.remove(pos);
        }
        if let Some(pos) = self.running.iter().position(|r| r.id == id) {
            let r = self.running.remove(pos);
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

            let token = self.running[i].seq.next_token();
            self.running[i].last_step = self.tick;

            match token {
                Some(text) => {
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
                None => {
                    let reply = self.running[i].reply.clone();
                    let _ = reply.send(SeqEvent::Done).await;
                    self.finish_running(i);
                }
            }
        }
    }

    /// Remove a finished sequence at once and return its blocks to the pool.
    fn finish_running(&mut self, idx: usize) {
        let r = self.running.remove(idx);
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
        let r = self.running.remove(idx);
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

impl Sequence for FakeSeq {
    fn context_tokens(&self) -> usize {
        self.context
    }

    fn next_token(&mut self) -> Option<String> {
        if self.produced >= self.max_tokens {
            return None;
        }
        let word = FAKE_WORDS[self.produced % FAKE_WORDS.len()];
        self.produced += 1;
        self.context += 1;
        Some(format!("{word} "))
    }
}

impl SequenceModel for FakeSeqModel {
    fn start(&mut self, prompt: &str, max_tokens: usize) -> Box<dyn Sequence> {
        // Prompt words plus the ChatML wrapper tokens.
        let prompt_tokens = prompt.split_whitespace().count().max(1) + 5;
        Box::new(FakeSeq {
            context: prompt_tokens,
            produced: 0,
            max_tokens,
        })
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
        let seq = model.start("a b c", 1000);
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
}
