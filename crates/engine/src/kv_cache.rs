//! Fixed-size KV block pool and radix-tree prefix cache.
//!
//! The pool is carved once at startup: `total_blocks * block_bytes` bytes in a
//! single contiguous buffer. Blocks are handed out by index from a free list and
//! returned by index, so a request never grows the pool on the heap.
//!
//! The radix tree indexes cached prefix blocks by token sequence. A block holds
//! the KV bytes for one 16-token span of a prompt prefix. When a later request
//! starts with the same tokens (a shared system prompt or a repeated chat
//! history), the matching blocks are reused and only the new suffix is computed.

use std::collections::HashMap;
use std::fmt;

/// Tokens per KV block (manual: 16 tokens per block).
pub const BLOCK_TOKENS: usize = 16;
/// Static pool cap in bytes (manual: about 1150 MB).
pub const MAX_POOL_BYTES: usize = 1150 * 1024 * 1024;
/// KV cache element size: f32 on the CPU backend.
pub const KV_ELEM_BYTES: usize = 4;

/// Bytes for one KV block: every layer, K and V, `block_tokens` positions.
pub fn block_bytes_for(
    layers: usize,
    kv_heads: usize,
    head_dim: usize,
    block_tokens: usize,
) -> usize {
    layers * 2 * kv_heads * block_tokens * head_dim * KV_ELEM_BYTES
}

/// Errors returned by the KV cache. Nothing is left allocated on error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    /// The pool cannot satisfy the request. Nothing was allocated.
    OutOfBlocks { needed: usize, free: usize },
    /// A block index is out of range or not in use.
    InvalidBlock(usize),
    /// The supplied block payload does not fit into a block.
    BufferTooLarge { len: usize, cap: usize },
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvError::OutOfBlocks { needed, free } => {
                write!(f, "KV cache full: need {needed} blocks, only {free} free")
            }
            KvError::InvalidBlock(id) => write!(f, "invalid KV block {id}"),
            KvError::BufferTooLarge { len, cap } => {
                write!(f, "KV block payload {len} bytes exceeds block size {cap}")
            }
        }
    }
}

impl std::error::Error for KvError {}

/// Fixed-size block pool. All storage is allocated in `new`; `alloc`/`release`
/// only move block indices.
pub struct KvSlab {
    block_bytes: usize,
    total_blocks: usize,
    data: Vec<u8>,
    free: Vec<usize>,
    used: Vec<bool>,
}

impl KvSlab {
    pub fn new(total_blocks: usize, block_bytes: usize) -> Self {
        let data = vec![0u8; total_blocks.saturating_mul(block_bytes)];
        let free = (0..total_blocks).rev().collect::<Vec<_>>();
        Self {
            block_bytes,
            total_blocks,
            data,
            free,
            used: vec![false; total_blocks],
        }
    }

    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    pub fn used_blocks(&self) -> usize {
        self.total_blocks - self.free.len()
    }

    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    fn alloc(&mut self) -> Option<usize> {
        let id = self.free.pop()?;
        self.used[id] = true;
        Some(id)
    }

    fn release(&mut self, id: usize) {
        if let Some(flag) = self.used.get_mut(id) {
            if *flag {
                *flag = false;
                self.free.push(id);
            }
        }
    }

    fn block(&self, id: usize) -> Option<&[u8]> {
        if !*self.used.get(id)? {
            return None;
        }
        let start = id * self.block_bytes;
        Some(&self.data[start..start + self.block_bytes])
    }

    fn block_mut(&mut self, id: usize) -> Option<&mut [u8]> {
        if !*self.used.get(id)? {
            return None;
        }
        let start = id * self.block_bytes;
        Some(&mut self.data[start..start + self.block_bytes])
    }

    fn reset_free(&mut self) {
        self.free = (0..self.total_blocks).rev().collect();
        for flag in self.used.iter_mut() {
            *flag = false;
        }
    }
}

struct Node {
    /// Edge label from the parent node to this one (one block of tokens).
    tokens: Vec<u32>,
    children: HashMap<u32, usize>,
    /// Slab block holding the KV bytes for this span. `None` for the root and
    /// for evicted nodes.
    block: Option<usize>,
    parent: Option<usize>,
    last_used: u64,
    /// Number of active requests currently borrowing this node's block.
    refcount: u32,
}

/// Blocks reserved for one request. Pass it to `finish_request` when the
/// request is done (or dropped).
#[derive(Debug)]
pub struct RequestPlan {
    /// Number of leading blocks matched in the radix tree.
    pub matched_blocks: usize,
    /// Cached block ids reused for the matched prefix.
    pub reused_blocks: Vec<usize>,
    /// Fresh blocks allocated for the uncached suffix (full + partial blocks).
    pub new_blocks: Vec<usize>,
    /// Number of full 16-token blocks in the prompt (only these are cached).
    pub full_prompt_blocks: usize,
    reused_nodes: Vec<usize>,
    stored: Vec<bool>,
    finished: bool,
}

/// Snapshot of the pool and prefix cache counters.
#[derive(Debug, Clone, PartialEq)]
pub struct KvStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub used_blocks: usize,
    pub cached_blocks: usize,
    pub prefix_cache_hits: u64,
    pub prefix_cache_misses: u64,
    pub reused_tokens: u64,
    pub hit_rate: f32,
}

/// Block pool + radix-tree prefix cache.
pub struct PrefixCache {
    slab: KvSlab,
    nodes: Vec<Node>,
    hits: u64,
    misses: u64,
    reused_tokens: u64,
    tick: u64,
}

impl PrefixCache {
    pub fn new(total_blocks: usize, block_bytes: usize) -> Self {
        Self {
            slab: KvSlab::new(total_blocks, block_bytes),
            nodes: vec![Node {
                tokens: Vec::new(),
                children: HashMap::new(),
                block: None,
                parent: None,
                last_used: 0,
                refcount: 0,
            }],
            hits: 0,
            misses: 0,
            reused_tokens: 0,
            tick: 0,
        }
    }

    pub fn stats(&self) -> KvStats {
        let total_blocks = self.slab.total_blocks();
        let free_blocks = self.slab.free_blocks();
        let lookups = self.hits + self.misses;
        KvStats {
            total_blocks,
            free_blocks,
            used_blocks: self.slab.used_blocks(),
            cached_blocks: self.nodes.iter().filter(|n| n.block.is_some()).count(),
            prefix_cache_hits: self.hits,
            prefix_cache_misses: self.misses,
            reused_tokens: self.reused_tokens,
            hit_rate: if lookups == 0 {
                0.0
            } else {
                self.hits as f32 / lookups as f32
            },
        }
    }

    /// Raw KV bytes of a live block.
    pub fn block_bytes(&self, id: usize) -> Option<&[u8]> {
        self.slab.block(id)
    }

    /// Drop every cached prefix and return all blocks to the pool.
    pub fn clear(&mut self) {
        self.nodes.truncate(1);
        self.nodes[0].children.clear();
        self.slab.reset_free();
    }

    /// Walk the radix tree along the prompt's leading blocks.
    /// Returns (matched blocks, block ids, node indices).
    fn match_blocks(&self, ids: &[u32], block_tokens: usize) -> (usize, Vec<usize>, Vec<usize>) {
        let mut matched = 0usize;
        let mut blocks = Vec::new();
        let mut nodes = Vec::new();
        let mut node_idx = 0usize;
        let mut pos = 0usize;
        // Leave at least one token uncached so the engine always has a suffix
        // to run for the final logits.
        while pos + block_tokens < ids.len() {
            let Some(&child) = self.nodes[node_idx].children.get(&ids[pos]) else {
                break;
            };
            let node = &self.nodes[child];
            if node.tokens.len() != block_tokens
                || node.tokens.as_slice() != &ids[pos..pos + block_tokens]
            {
                break;
            }
            let Some(block) = node.block else {
                break;
            };
            matched += 1;
            blocks.push(block);
            nodes.push(child);
            pos += block_tokens;
            node_idx = child;
        }
        (matched, blocks, nodes)
    }

    /// Reserve blocks for a request. On `Err` nothing was allocated and all
    /// counters are unchanged.
    pub fn begin_request(
        &mut self,
        ids: &[u32],
        block_tokens: usize,
    ) -> Result<RequestPlan, KvError> {
        self.tick += 1;
        let tick = self.tick;
        let total_needed = ids.len().div_ceil(block_tokens);
        let full_prompt_blocks = ids.len() / block_tokens;

        let (matched_blocks, reused_blocks, reused_nodes) = self.match_blocks(ids, block_tokens);
        for &node_idx in &reused_nodes {
            self.nodes[node_idx].refcount += 1;
            self.nodes[node_idx].last_used = tick;
        }

        let need = total_needed - matched_blocks;
        while self.slab.free_blocks() < need {
            if !self.evict_one(&reused_nodes) {
                break;
            }
        }
        if self.slab.free_blocks() < need {
            for &node_idx in &reused_nodes {
                self.nodes[node_idx].refcount = self.nodes[node_idx].refcount.saturating_sub(1);
            }
            return Err(KvError::OutOfBlocks {
                needed: need,
                free: self.slab.free_blocks(),
            });
        }

        let mut new_blocks = Vec::with_capacity(need);
        for _ in 0..need {
            match self.slab.alloc() {
                Some(id) => new_blocks.push(id),
                None => return Err(KvError::OutOfBlocks {
                    needed: need,
                    free: self.slab.free_blocks(),
                }),
            }
        }
        // Only successful reservations count in the hit/miss counters.
        if matched_blocks > 0 {
            self.hits += 1;
            self.reused_tokens += (matched_blocks * block_tokens) as u64;
        } else {
            self.misses += 1;
        }
        let stored = vec![false; new_blocks.len()];
        Ok(RequestPlan {
            matched_blocks,
            reused_blocks,
            new_blocks,
            full_prompt_blocks,
            reused_nodes,
            stored,
            finished: false,
        })
    }

    /// Copy the KV bytes of prompt block `seq_block` into its reserved block.
    pub fn store_block(
        &mut self,
        plan: &mut RequestPlan,
        seq_block: usize,
        bytes: &[u8],
    ) -> Result<(), KvError> {
        if seq_block < plan.matched_blocks || seq_block >= plan.full_prompt_blocks {
            return Err(KvError::InvalidBlock(seq_block));
        }
        let offset = seq_block - plan.matched_blocks;
        let Some(&block_id) = plan.new_blocks.get(offset) else {
            return Err(KvError::InvalidBlock(seq_block));
        };
        let cap = self.slab.block_bytes();
        if bytes.len() > cap {
            return Err(KvError::BufferTooLarge {
                len: bytes.len(),
                cap,
            });
        }
        let Some(buf) = self.slab.block_mut(block_id) else {
            return Err(KvError::InvalidBlock(block_id));
        };
        buf[..bytes.len()].copy_from_slice(bytes);
        plan.stored[offset] = true;
        Ok(())
    }

    /// Release a request's blocks. Stored full prefix blocks are indexed in the
    /// radix tree (they stay in the pool as cached blocks); every other block,
    /// and every reused reference, is returned to the pool.
    pub fn finish_request(&mut self, mut plan: RequestPlan, ids: &[u32], block_tokens: usize) {
        if plan.finished {
            return;
        }
        plan.finished = true;

        let mut node_idx = if plan.matched_blocks > 0 {
            *plan.reused_nodes.last().unwrap_or(&0)
        } else {
            0
        };
        for seq_block in plan.matched_blocks..plan.full_prompt_blocks {
            let offset = seq_block - plan.matched_blocks;
            let stored = offset < plan.new_blocks.len() && plan.stored[offset];
            if !stored {
                break;
            }
            let block_id = plan.new_blocks[offset];
            let start = seq_block * block_tokens;
            if start + block_tokens > ids.len() {
                break;
            }
            let tokens = ids[start..start + block_tokens].to_vec();
            let key = tokens[0];
            let child_idx = self.nodes.len();
            self.nodes.push(Node {
                tokens,
                children: HashMap::new(),
                block: Some(block_id),
                parent: Some(node_idx),
                last_used: self.tick,
                refcount: 0,
            });
            self.nodes[node_idx].children.insert(key, child_idx);
            // Consumed by the tree; mark so it is not freed below.
            plan.new_blocks[offset] = usize::MAX;
            node_idx = child_idx;
        }

        for &node_idx in &plan.reused_nodes {
            let node = &mut self.nodes[node_idx];
            node.refcount = node.refcount.saturating_sub(1);
        }
        for &block_id in &plan.new_blocks {
            if block_id != usize::MAX {
                self.slab.release(block_id);
            }
        }
    }

    /// Evict the least recently used cached leaf that no request is using.
    fn evict_one(&mut self, protected: &[usize]) -> bool {
        let mut victim: Option<(usize, u64)> = None;
        for (idx, node) in self.nodes.iter().enumerate() {
            if idx == 0 || node.block.is_none() || node.refcount > 0 {
                continue;
            }
            if !node.children.is_empty() || protected.contains(&idx) {
                continue;
            }
            match victim {
                None => victim = Some((idx, node.last_used)),
                Some((_, best)) if node.last_used < best => {
                    victim = Some((idx, node.last_used))
                }
                _ => {}
            }
        }
        let Some((idx, _)) = victim else {
            return false;
        };
        let Some(block_id) = self.nodes[idx].block.take() else {
            return false;
        };
        let key = self.nodes[idx].tokens.first().copied();
        if let (Some(parent), Some(key)) = (self.nodes[idx].parent, key) {
            self.nodes[parent].children.remove(&key);
        }
        self.slab.release(block_id);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(len: usize, offset: u32) -> Vec<u32> {
        (0..len as u32).map(|i| offset + i).collect()
    }

    #[test]
    fn second_run_with_same_system_prompt_hits_radix_tree_and_reuses_blocks() {
        let mut cache = PrefixCache::new(8, 32);
        // System prompt (4 tokens) + 12 tokens = block 0 (16 tokens);
        // 16 more tokens = block 1; 8 trailing tokens = partial block 2.
        let mut prompt = vec![10, 11, 12, 13];
        prompt.extend(100..112);
        prompt.extend(200..216);
        prompt.extend(300..308);
        assert_eq!(prompt.len(), 40);

        // Run 1: cold cache -> miss, blocks allocated for the whole prompt.
        let mut plan1 = cache.begin_request(&prompt, BLOCK_TOKENS).expect("pool has room");
        assert_eq!(plan1.matched_blocks, 0);
        assert_eq!(plan1.reused_blocks.len(), 0);
        assert_eq!(plan1.new_blocks.len(), 3);
        let run1_blocks = plan1.new_blocks.clone();
        cache
            .store_block(&mut plan1, 0, &[0xAAu8; 32])
            .expect("block 0 fits");
        cache
            .store_block(&mut plan1, 1, &[0xBBu8; 32])
            .expect("block 1 fits");
        cache.finish_request(plan1, &prompt, BLOCK_TOKENS);

        let s1 = cache.stats();
        assert_eq!((s1.prefix_cache_hits, s1.prefix_cache_misses), (0, 1));
        assert_eq!(s1.cached_blocks, 2);
        assert_eq!(s1.used_blocks, 2);
        assert_eq!(s1.free_blocks, 6);

        // Run 2: same prompt -> radix tree hit, no new prefix blocks.
        let plan2 = cache.begin_request(&prompt, BLOCK_TOKENS).expect("hit");
        assert_eq!(plan2.matched_blocks, 2);
        assert_eq!(plan2.reused_blocks, run1_blocks[..2].to_vec());
        assert_eq!(plan2.new_blocks.len(), 1); // only the trailing partial block
        assert_eq!(cache.block_bytes(plan2.reused_blocks[0]), Some(&[0xAAu8; 32][..]));
        assert_eq!(cache.block_bytes(plan2.reused_blocks[1]), Some(&[0xBBu8; 32][..]));
        cache.finish_request(plan2, &prompt, BLOCK_TOKENS);

        let s2 = cache.stats();
        assert_eq!((s2.prefix_cache_hits, s2.prefix_cache_misses), (1, 1));
        assert_eq!(s2.reused_tokens, 32);
        assert_eq!(s2.hit_rate, 0.5);
        assert_eq!(s2.used_blocks, 2);
        assert_eq!(s2.free_blocks, 6);
    }

    #[test]
    fn shared_system_prompt_reuses_leading_blocks_and_allocates_only_the_rest() {
        let mut cache = PrefixCache::new(8, 16);
        let mut first = ids(16, 1);
        first.extend(ids(12, 500));
        let mut second = ids(16, 1); // same 16-token system prompt
        second.extend(ids(16, 900));

        let mut plan1 = cache.begin_request(&first, BLOCK_TOKENS).unwrap();
        assert_eq!(plan1.matched_blocks, 0);
        assert_eq!(plan1.new_blocks.len(), 2); // full block + partial block
        let prefix_block = plan1.new_blocks[0];
        cache.store_block(&mut plan1, 0, &[3u8; 16]).unwrap();
        cache.finish_request(plan1, &first, BLOCK_TOKENS);

        let mut plan2 = cache.begin_request(&second, BLOCK_TOKENS).unwrap();
        assert_eq!(plan2.matched_blocks, 1);
        assert_eq!(plan2.reused_blocks, vec![prefix_block]);
        assert_eq!(plan2.new_blocks.len(), 1); // the new question block only
        cache.store_block(&mut plan2, 1, &[4u8; 16]).unwrap();
        cache.finish_request(plan2, &second, BLOCK_TOKENS);

        let stats = cache.stats();
        assert_eq!((stats.prefix_cache_hits, stats.prefix_cache_misses), (1, 1));
        assert_eq!(stats.reused_tokens, 16);
        assert_eq!(stats.cached_blocks, 2);
        assert_eq!(stats.used_blocks, 2);
    }

    #[test]
    fn pool_returns_to_starting_free_count_after_a_request_ends() {
        let mut cache = PrefixCache::new(4, 16);
        let start_free = cache.stats().free_blocks;
        assert_eq!(start_free, 4);

        // Session shorter than one block: no prefix is cached, so every block
        // must come back when the request ends.
        let short = ids(10, 1);
        let plan = cache.begin_request(&short, BLOCK_TOKENS).unwrap();
        assert_eq!(plan.new_blocks.len(), 1);
        assert_eq!(cache.stats().used_blocks, 1);
        cache.finish_request(plan, &short, BLOCK_TOKENS);
        assert_eq!(cache.stats().free_blocks, start_free);
        assert_eq!(cache.stats().used_blocks, 0);

        // With a cached prefix the stored blocks stay in the tree; clearing the
        // cache returns the pool to its starting free count.
        let prompt = ids(40, 1);
        let mut plan = cache.begin_request(&prompt, BLOCK_TOKENS).unwrap();
        cache.store_block(&mut plan, 0, &[7u8; 16]).unwrap();
        cache.store_block(&mut plan, 1, &[8u8; 16]).unwrap();
        cache.finish_request(plan, &prompt, BLOCK_TOKENS);
        assert_eq!(cache.stats().used_blocks, 2);
        assert_eq!(cache.stats().free_blocks, start_free - 2);
        cache.clear();
        assert_eq!(cache.stats().free_blocks, start_free);
        assert_eq!(cache.stats().used_blocks, 0);
        assert_eq!(cache.stats().cached_blocks, 0);
    }

    #[test]
    fn out_of_blocks_fails_cleanly_and_keeps_pool_intact() {
        let mut cache = PrefixCache::new(2, 16);
        let big = ids(64, 1); // 4 blocks, pool has 2
        let err = cache.begin_request(&big, BLOCK_TOKENS).unwrap_err();
        assert_eq!(
            err,
            KvError::OutOfBlocks {
                needed: 4,
                free: 2
            }
        );
        assert_eq!(cache.stats().free_blocks, 2);
        assert_eq!(cache.stats().used_blocks, 0);

        // A request that fits still works, and eviction keeps the pool stable.
        let small = ids(32, 1);
        let mut plan = cache.begin_request(&small, BLOCK_TOKENS).unwrap();
        assert_eq!(plan.new_blocks.len(), 2);
        cache.store_block(&mut plan, 0, &[1u8; 16]).unwrap();
        cache.store_block(&mut plan, 1, &[2u8; 16]).unwrap();
        cache.finish_request(plan, &small, BLOCK_TOKENS);

        let other = ids(32, 700); // cold prompt, pool is full of 2 cached blocks
        let mut plan = cache.begin_request(&other, BLOCK_TOKENS).unwrap();
        assert_eq!(plan.matched_blocks, 0);
        assert_eq!(plan.new_blocks.len(), 2);
        cache.store_block(&mut plan, 0, &[5u8; 16]).unwrap();
        cache.store_block(&mut plan, 1, &[6u8; 16]).unwrap();
        cache.finish_request(plan, &other, BLOCK_TOKENS);
        let stats = cache.stats();
        assert_eq!(stats.used_blocks, 2);
        assert_eq!(stats.free_blocks, 0);
        assert_eq!(stats.cached_blocks, 2);
        assert_eq!((stats.prefix_cache_hits, stats.prefix_cache_misses), (0, 2));
    }

    fn cache_one_block(cache: &mut PrefixCache, offset: u32) -> usize {
        let prompt = ids(BLOCK_TOKENS, offset);
        let mut plan = cache.begin_request(&prompt, BLOCK_TOKENS).unwrap();
        let block = plan.new_blocks[0];
        cache.store_block(&mut plan, 0, &[1; 16]).unwrap();
        cache.finish_request(plan, &prompt, BLOCK_TOKENS);
        block
    }

    fn pool_counts(cache: &PrefixCache) -> (usize, usize, usize) {
        let s = cache.stats();
        (s.free_blocks, s.used_blocks, s.cached_blocks)
    }

    #[test]
    fn full_pool_evicts_the_least_recently_used_leaf_after_a_hit() {
        let mut cache = PrefixCache::new(3, 16);
        let a = cache_one_block(&mut cache, 1);
        let b = cache_one_block(&mut cache, 101);

        // Leave one suffix token so the whole first block can match.
        let prompt = ids(BLOCK_TOKENS + 1, 1);
        let hit = cache.begin_request(&prompt, BLOCK_TOKENS).unwrap();
        assert_eq!(hit.reused_blocks, [a]);
        cache.finish_request(hit, &prompt, BLOCK_TOKENS);
        let c = cache_one_block(&mut cache, 201);
        assert_eq!(pool_counts(&cache), (0, 3, 3));

        // Insertion order is A, B, C, but the oldest access is now B.
        let cold = [301];
        let plan = cache.begin_request(&cold, BLOCK_TOKENS).unwrap();
        assert_eq!(plan.new_blocks, [b]);
        assert_eq!(pool_counts(&cache), (0, 3, 2));
        let lookup = |offset| {
            let probe = ids(BLOCK_TOKENS + 1, offset);
            cache.match_blocks(&probe, BLOCK_TOKENS).1
        };
        assert_eq!(lookup(1), [a]);
        assert!(lookup(101).is_empty());
        assert_eq!(lookup(201), [c]);
        assert!(!cache.nodes[0].children.contains_key(&101));
        cache.finish_request(plan, &cold, BLOCK_TOKENS);
        assert_eq!(pool_counts(&cache), (1, 2, 2));
    }

    #[test]
    fn failed_reservations_preserve_other_borrowers_of_a_cached_leaf() {
        let mut cache = PrefixCache::new(3, 16);
        let a = cache_one_block(&mut cache, 1);
        let b = cache_one_block(&mut cache, 101);
        let prompt = ids(BLOCK_TOKENS + 1, 1);
        let first = cache.begin_request(&prompt, BLOCK_TOKENS).unwrap();
        let node = first.reused_nodes[0];
        assert_eq!(first.reused_blocks, [a]);
        assert_eq!(cache.nodes[node].refcount, 1);

        let second = cache.begin_request(&prompt, BLOCK_TOKENS).unwrap();
        assert_eq!(second.reused_nodes, [node]);
        assert_eq!(second.reused_blocks, [a]);
        assert_eq!(second.new_blocks, [b]);
        assert_ne!(first.new_blocks[0], second.new_blocks[0]);
        assert_ne!(first.new_blocks[0], a);
        assert_eq!(cache.nodes[node].refcount, 2);

        // A failed third borrow must undo only its own reference.
        assert_eq!(
            cache.begin_request(&prompt, BLOCK_TOKENS).unwrap_err(),
            KvError::OutOfBlocks { needed: 1, free: 0 }
        );
        assert_eq!(cache.nodes[node].refcount, 2);
        cache.finish_request(second, &prompt, BLOCK_TOKENS);
        assert_eq!(cache.nodes[node].refcount, 1);

        // A cold request has no protected nodes. Only the first borrow pins A.
        let cold = ids(BLOCK_TOKENS + 1, 301);
        assert_eq!(
            cache.begin_request(&cold, BLOCK_TOKENS).unwrap_err(),
            KvError::OutOfBlocks { needed: 2, free: 1 }
        );
        assert_eq!(cache.match_blocks(&prompt, BLOCK_TOKENS).1, [a]);
        cache.finish_request(first, &prompt, BLOCK_TOKENS);
        assert_eq!(cache.nodes[node].refcount, 0);
        assert_eq!(pool_counts(&cache), (2, 1, 1));
    }

    #[test]
    fn explicit_protection_keeps_an_unborrowed_leaf_until_eviction() {
        let mut cache = PrefixCache::new(1, 16);
        let block = cache_one_block(&mut cache, 1);
        let prompt = ids(BLOCK_TOKENS + 1, 1);
        let node = cache.match_blocks(&prompt, BLOCK_TOKENS).2[0];
        assert_eq!(cache.nodes[node].refcount, 0);
        assert!(!cache.evict_one(&[node]));
        assert_eq!(cache.match_blocks(&prompt, BLOCK_TOKENS).1, [block]);

        assert!(cache.evict_one(&[]));
        assert!(!cache.nodes[0].children.contains_key(&prompt[0]));
        assert_eq!(cache.nodes[node].block, None);
        assert!(cache.block_bytes(block).is_none());
        assert_eq!(pool_counts(&cache), (1, 0, 0));

        let plan = cache.begin_request(&[301], BLOCK_TOKENS).unwrap();
        assert_eq!(plan.new_blocks, [block]);
        cache.finish_request(plan, &[301], BLOCK_TOKENS);
        assert_eq!(pool_counts(&cache), (1, 0, 0));
    }
}
