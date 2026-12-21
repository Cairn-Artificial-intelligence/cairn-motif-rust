"""Disjoint Rust Systems RLVR Training Bank (20 tasks — ZERO overlap with Cairn Systems eval suite).

Designed specifically to bridge the Systems Rust Cliff observed after Stage A SFT:
Stage A nearly doubled Systems Compile@1 (28.6% -> 52.4%) and cut borrow-checker errors 5x
(23.8% -> 4.8%), leaving unit-test logic as the primary gap. Mixing these 20 compiler+test-verified
systems tasks with MultiPL-E [46..155] (110 tasks) gives Stage B RLVR 130 disjoint tasks while
keeping MultiPL-E [0..29] and all 21 Cairn Rust Systems benchmark tasks 100% blind held-out.
"""

from __future__ import annotations

from motif_rust.tasks import RustSystemsTask

TRAIN_SYSTEMS_TASKS: tuple[RustSystemsTask, ...] = (
    RustSystemsTask(
        task_id="train_sys_trim_prefix_slice",
        category="lifetimes",
        difficulty="easy",
        prompt=(
            "Implement `pub fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> &'a str` that returns "
            "a zero-copy slice of `s` with leading ASCII case-insensitive `prefix` removed if present, "
            "or `s` unchanged otherwise. Handle multi-byte UTF-8 safely without panicking."
        ),
        reference_solution=(
            "pub fn strip_prefix_ci<'a>(s: &'a str, prefix: &str) -> &'a str {\n"
            "    if s.len() >= prefix.len()\n"
            "        && s.is_char_boundary(prefix.len())\n"
            "        && s[..prefix.len()].eq_ignore_ascii_case(prefix)\n"
            "    {\n"
            "        &s[prefix.len()..]\n"
            "    } else {\n"
            "        s\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(strip_prefix_ci(\"HTTP://example\", \"http://\"), \"example\");\n"
            "    assert_eq!(strip_prefix_ci(\"hello\", \"world\"), \"hello\");\n"
            "    assert_eq!(strip_prefix_ci(\"héllo\", \"he\"), \"héllo\");\n"
            "    assert_eq!(strip_prefix_ci(\"\", \"a\"), \"\");\n"
            "    assert_eq!(strip_prefix_ci(\"abc\", \"\"), \"abc\");\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_cow_escape_html",
        category="ownership",
        difficulty="medium",
        prompt=(
            "Implement `pub fn escape_html<'a>(input: &'a str) -> std::borrow::Cow<'a, str>` that "
            "replaces `&` -> `&amp;`, `<` -> `&lt;`, `>` -> `&gt;`. If no escaping is needed, return "
            "`Cow::Borrowed(input)` without allocating."
        ),
        reference_solution=(
            "use std::borrow::Cow;\n\n"
            "pub fn escape_html<'a>(input: &'a str) -> Cow<'a, str> {\n"
            "    if !input.contains(['&', '<', '>']) {\n"
            "        return Cow::Borrowed(input);\n"
            "    }\n"
            "    let mut out = String::with_capacity(input.len() + 8);\n"
            "    for ch in input.chars() {\n"
            "        match ch {\n"
            "            '&' => out.push_str(\"&amp;\"),\n"
            "            '<' => out.push_str(\"&lt;\"),\n"
            "            '>' => out.push_str(\"&gt;\"),\n"
            "            _ => out.push(ch),\n"
            "        }\n"
            "    }\n"
            "    Cow::Owned(out)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    use std::borrow::Cow;\n"
            "    let plain = escape_html(\"rust 2021\");\n"
            "    assert!(matches!(plain, Cow::Borrowed(\"rust 2021\")));\n"
            "    let esc = escape_html(\"a < b & c > d\");\n"
            "    assert_eq!(esc.as_ref(), \"a &lt; b &amp; c &gt; d\");\n"
            "    assert!(matches!(esc, Cow::Owned(_)));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_split_mut_prefix_sum",
        category="ownership",
        difficulty="easy",
        prompt=(
            "Implement `pub fn partition_even_odd(nums: &mut [i32]) -> (&mut [i32], &mut [i32])` that "
            "reorders `nums` in-place so all even numbers appear before all odd numbers (preserving "
            "nothing about relative order, or preserving it) and returns `(evens, odds)` as disjoint "
            "mutable slices via `split_at_mut`."
        ),
        reference_solution=(
            "pub fn partition_even_odd(nums: &mut [i32]) -> (&mut [i32], &mut [i32]) {\n"
            "    let mut write = 0;\n"
            "    for read in 0..nums.len() {\n"
            "        if nums[read] % 2 == 0 {\n"
            "            nums.swap(write, read);\n"
            "            write += 1;\n"
            "        }\n"
            "    }\n"
            "    nums.split_at_mut(write)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut data = [3, 2, 5, 4, 1, 6, -2];\n"
            "    let (evens, odds) = partition_even_odd(&mut data);\n"
            "    assert_eq!(evens.len(), 4);\n"
            "    assert_eq!(odds.len(), 3);\n"
            "    assert!(evens.iter().all(|x| x % 2 == 0));\n"
            "    assert!(odds.iter().all(|x| x % 2 != 0));\n"
            "    let mut empty: [i32; 0] = [];\n"
            "    let (e, o) = partition_even_odd(&mut empty);\n"
            "    assert!(e.is_empty() && o.is_empty());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_fromstr_semver",
        category="error_handling",
        difficulty="medium",
        prompt=(
            "Define `#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)] pub struct SemVer { "
            "pub major: u32, pub minor: u32, pub patch: u32 }` and implement `std::str::FromStr` with "
            "`type Err = String` parsing `\"MAJOR.MINOR.PATCH\"` (strictly 3 non-negative u32 parts, "
            "no whitespace or leading `+`). Also implement `std::fmt::Display`."
        ),
        reference_solution=(
            "use std::fmt;\n"
            "use std::str::FromStr;\n\n"
            "#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]\n"
            "pub struct SemVer {\n"
            "    pub major: u32,\n"
            "    pub minor: u32,\n"
            "    pub patch: u32,\n"
            "}\n\n"
            "impl fmt::Display for SemVer {\n"
            "    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {\n"
            "        write!(f, \"{}.{}.{}\", self.major, self.minor, self.patch)\n"
            "    }\n"
            "}\n\n"
            "impl FromStr for SemVer {\n"
            "    type Err = String;\n"
            "    fn from_str(s: &str) -> Result<Self, Self::Err> {\n"
            "        let parts: Vec<&str> = s.split('.').collect();\n"
            "        if parts.len() != 3 {\n"
            "            return Err(\"expected 3 parts\".to_string());\n"
            "        }\n"
            "        let parse_u32 = |p: &str| -> Result<u32, String> {\n"
            "            if p.is_empty() || !p.bytes().all(|b| b.is_ascii_digit()) {\n"
            "                return Err(format!(\"invalid part: {p}\"));\n"
            "            }\n"
            "            p.parse::<u32>().map_err(|e| e.to_string())\n"
            "        };\n"
            "        Ok(Self {\n"
            "            major: parse_u32(parts[0])?,\n"
            "            minor: parse_u32(parts[1])?,\n"
            "            patch: parse_u32(parts[2])?,\n"
            "        })\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let a: SemVer = \"1.2.10\".parse().unwrap();\n"
            "    let b: SemVer = \"1.2.3\".parse().unwrap();\n"
            "    assert!(a > b);\n"
            "    assert_eq!(a.to_string(), \"1.2.10\");\n"
            "    assert!(\"1.2\".parse::<SemVer>().is_err());\n"
            "    assert!(\"+1.2.3\".parse::<SemVer>().is_err());\n"
            "    assert!(\"1.2.3.4\".parse::<SemVer>().is_err());\n"
            "    assert!(\"1.a.3\".parse::<SemVer>().is_err());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_custom_iterator_chunks",
        category="traits",
        difficulty="medium",
        prompt=(
            "Implement a zero-copy iterator `pub struct WindowPairs<'a, T>` created by "
            "`pub fn adjacent_pairs<'a, T>(slice: &'a [T]) -> WindowPairs<'a, T>` implementing "
            "`Iterator<Item = (&'a T, &'a T)>` and `ExactSizeIterator` that yields every overlapping "
            "pair `(&slice[i], &slice[i+1])`."
        ),
        reference_solution=(
            "pub struct WindowPairs<'a, T> {\n"
            "    slice: &'a [T],\n"
            "    idx: usize,\n"
            "}\n\n"
            "pub fn adjacent_pairs<T>(slice: &[T]) -> WindowPairs<'_, T> {\n"
            "    WindowPairs { slice, idx: 0 }\n"
            "}\n\n"
            "impl<'a, T> Iterator for WindowPairs<'a, T> {\n"
            "    type Item = (&'a T, &'a T);\n"
            "    fn next(&mut self) -> Option<Self::Item> {\n"
            "        if self.idx + 1 < self.slice.len() {\n"
            "            let pair = (&self.slice[self.idx], &self.slice[self.idx + 1]);\n"
            "            self.idx += 1;\n"
            "            Some(pair)\n"
            "        } else {\n"
            "            None\n"
            "        }\n"
            "    }\n"
            "    fn size_hint(&self) -> (usize, Option<usize>) {\n"
            "        let rem = self.slice.len().saturating_sub(self.idx + 1);\n"
            "        (rem, Some(rem))\n"
            "    }\n"
            "}\n\n"
            "impl<T> ExactSizeIterator for WindowPairs<'_, T> {}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let v = vec![10, 20, 30, 40];\n"
            "    let it = adjacent_pairs(&v);\n"
            "    assert_eq!(it.len(), 3);\n"
            "    let got: Vec<(i32, i32)> = it.map(|(a, b)| (*a, *b)).collect();\n"
            "    assert_eq!(got, vec![(10, 20), (20, 30), (30, 40)]);\n"
            "    assert_eq!(adjacent_pairs::<i32>(&[]).len(), 0);\n"
            "    assert_eq!(adjacent_pairs(&[1]).len(), 0);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_generic_bi_map",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement `pub struct BiMap<K, V>` (where `K: Eq + Hash + Clone`, `V: Eq + Hash + Clone`) "
            "with `new()`, `insert(&mut self, k: K, v: V)` (overwriting any previous mapping for either "
            "`k` or `v` to maintain bijection), `get_by_key(&self, k: &K) -> Option<&V>`, "
            "`get_by_val(&self, v: &V) -> Option<&K>`, `remove_by_key(&mut self, k: &K) -> Option<V>`, "
            "and `len(&self) -> usize`."
        ),
        reference_solution=(
            "use std::collections::HashMap;\n"
            "use std::hash::Hash;\n\n"
            "pub struct BiMap<K, V> {\n"
            "    fwd: HashMap<K, V>,\n"
            "    rev: HashMap<V, K>,\n"
            "}\n\n"
            "impl<K, V> Default for BiMap<K, V>\n"
            "where\n"
            "    K: Eq + Hash + Clone,\n"
            "    V: Eq + Hash + Clone,\n"
            "{\n"
            "    fn default() -> Self {\n"
            "        Self::new()\n"
            "    }\n"
            "}\n\n"
            "impl<K, V> BiMap<K, V>\n"
            "where\n"
            "    K: Eq + Hash + Clone,\n"
            "    V: Eq + Hash + Clone,\n"
            "{\n"
            "    pub fn new() -> Self {\n"
            "        Self { fwd: HashMap::new(), rev: HashMap::new() }\n"
            "    }\n"
            "    pub fn insert(&mut self, k: K, v: V) {\n"
            "        if let Some(old_v) = self.fwd.remove(&k) {\n"
            "            self.rev.remove(&old_v);\n"
            "        }\n"
            "        if let Some(old_k) = self.rev.remove(&v) {\n"
            "            self.fwd.remove(&old_k);\n"
            "        }\n"
            "        self.fwd.insert(k.clone(), v.clone());\n"
            "        self.rev.insert(v, k);\n"
            "    }\n"
            "    pub fn get_by_key(&self, k: &K) -> Option<&V> { self.fwd.get(k) }\n"
            "    pub fn get_by_val(&self, v: &V) -> Option<&K> { self.rev.get(v) }\n"
            "    pub fn remove_by_key(&mut self, k: &K) -> Option<V> {\n"
            "        let v = self.fwd.remove(k)?;\n"
            "        self.rev.remove(&v);\n"
            "        Some(v)\n"
            "    }\n"
            "    pub fn len(&self) -> usize { self.fwd.len() }\n"
            "    pub fn is_empty(&self) -> bool { self.fwd.is_empty() }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut m = BiMap::new();\n"
            "    m.insert(\"a\", 1);\n"
            "    m.insert(\"b\", 2);\n"
            "    m.insert(\"c\", 1);\n"
            "    assert_eq!(m.len(), 2);\n"
            "    assert_eq!(m.get_by_key(&\"a\"), None);\n"
            "    assert_eq!(m.get_by_val(&1), Some(&\"c\"));\n"
            "    assert_eq!(m.remove_by_key(&\"b\"), Some(2));\n"
            "    assert_eq!(m.get_by_val(&2), None);\n"
            "    assert_eq!(m.len(), 1);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_priority_queue_tasks",
        category="traits",
        difficulty="medium",
        prompt=(
            "Implement `pub struct JobQueue` using `std::collections::BinaryHeap` with "
            "`new()`, `push(&mut self, id: u64, priority: u32)` and `pop(&mut self) -> Option<u64>` "
            "returning the highest `priority` job first, breaking ties by SMALLEST `id`."
        ),
        reference_solution=(
            "use std::cmp::Ordering;\n"
            "use std::collections::BinaryHeap;\n\n"
            "#[derive(Eq, PartialEq)]\n"
            "struct Job {\n"
            "    id: u64,\n"
            "    priority: u32,\n"
            "}\n\n"
            "impl Ord for Job {\n"
            "    fn cmp(&self, other: &Self) -> Ordering {\n"
            "        self.priority\n"
            "            .cmp(&other.priority)\n"
            "            .then_with(|| other.id.cmp(&self.id))\n"
            "    }\n"
            "}\n\n"
            "impl PartialOrd for Job {\n"
            "    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {\n"
            "        Some(self.cmp(other))\n"
            "    }\n"
            "}\n\n"
            "#[derive(Default)]\n"
            "pub struct JobQueue {\n"
            "    heap: BinaryHeap<Job>,\n"
            "}\n\n"
            "impl JobQueue {\n"
            "    pub fn new() -> Self { Self::default() }\n"
            "    pub fn push(&mut self, id: u64, priority: u32) {\n"
            "        self.heap.push(Job { id, priority });\n"
            "    }\n"
            "    pub fn pop(&mut self) -> Option<u64> {\n"
            "        self.heap.pop().map(|j| j.id)\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut q = JobQueue::new();\n"
            "    q.push(10, 5);\n"
            "    q.push(2, 5);\n"
            "    q.push(99, 10);\n"
            "    q.push(1, 1);\n"
            "    assert_eq!(q.pop(), Some(99));\n"
            "    assert_eq!(q.pop(), Some(2));\n"
            "    assert_eq!(q.pop(), Some(10));\n"
            "    assert_eq!(q.pop(), Some(1));\n"
            "    assert_eq!(q.pop(), None);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_scoped_parallel_sum",
        category="concurrency",
        difficulty="medium",
        prompt=(
            "Implement `pub fn parallel_chunk_max(nums: &[i64], threads: usize) -> Option<i64>` using "
            "`std::thread::scope` (zero cloning of `nums`) to compute the global maximum across chunks. "
            "Return `None` for empty slice; clamp `threads` to `1..=nums.len()`."
        ),
        reference_solution=(
            "use std::thread;\n\n"
            "pub fn parallel_chunk_max(nums: &[i64], threads: usize) -> Option<i64> {\n"
            "    if nums.is_empty() {\n"
            "        return None;\n"
            "    }\n"
            "    let workers = threads.max(1).min(nums.len());\n"
            "    let chunk_size = nums.len().div_ceil(workers);\n"
            "    thread::scope(|s| {\n"
            "        let handles: Vec<_> = nums\n"
            "            .chunks(chunk_size)\n"
            "            .map(|chunk| s.spawn(move || chunk.iter().copied().max()))\n"
            "            .collect();\n"
            "        handles\n"
            "            .into_iter()\n"
            "            .filter_map(|h| h.join().ok().flatten())\n"
            "            .max()\n"
            "    })\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(parallel_chunk_max(&[], 4), None);\n"
            "    assert_eq!(parallel_chunk_max(&[-5, -1, -9], 0), Some(-1));\n"
            "    let data: Vec<i64> = (0..1000).map(|i| (i * 37) % 997).collect();\n"
            "    assert_eq!(parallel_chunk_max(&data, 4), data.iter().copied().max());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_arc_mutex_counter",
        category="concurrency",
        difficulty="easy",
        prompt=(
            "Implement `pub fn parallel_count_matching(items: &[i32], target: i32, threads: usize) -> usize` "
            "using `std::sync::{Arc, Mutex}` or `std::thread::scope` to count how many elements equal `target`."
        ),
        reference_solution=(
            "use std::sync::Mutex;\n"
            "use std::thread;\n\n"
            "pub fn parallel_count_matching(items: &[i32], target: i32, threads: usize) -> usize {\n"
            "    if items.is_empty() {\n"
            "        return 0;\n"
            "    }\n"
            "    let workers = threads.max(1).min(items.len());\n"
            "    let chunk_size = items.len().div_ceil(workers);\n"
            "    let total = Mutex::new(0usize);\n"
            "    thread::scope(|s| {\n"
            "        for chunk in items.chunks(chunk_size) {\n"
            "            let total_ref = &total;\n"
            "            s.spawn(move || {\n"
            "                let local = chunk.iter().filter(|&&x| x == target).count();\n"
            "                if let Ok(mut guard) = total_ref.lock() {\n"
            "                    *guard += local;\n"
            "                }\n"
            "            });\n"
            "        }\n"
            "    });\n"
            "    total.into_inner().unwrap_or(0)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(parallel_count_matching(&[], 3, 2), 0);\n"
            "    let v = vec![1, 2, 3, 2, 2, 5, 2, 9];\n"
            "    assert_eq!(parallel_count_matching(&v, 2, 3), 4);\n"
            "    assert_eq!(parallel_count_matching(&v, 7, 4), 0);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_token_bucket_rate_limiter",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement `pub struct TokenBucket` with `new(capacity: u64, refill_per_sec: u64)` "
            "(starting full at `capacity` at `t = 0`), and `allow(&mut self, now_sec: u64, cost: u64) -> bool` "
            "that refills `(now_sec.saturating_sub(last_sec)) * refill_per_sec` capped at `capacity` "
            "(updating `last_sec = now_sec.max(last_sec)`), and consumes `cost` returning `true` iff enough tokens exist."
        ),
        reference_solution=(
            "pub struct TokenBucket {\n"
            "    capacity: u64,\n"
            "    refill_per_sec: u64,\n"
            "    tokens: u64,\n"
            "    last_sec: u64,\n"
            "}\n\n"
            "impl TokenBucket {\n"
            "    pub fn new(capacity: u64, refill_per_sec: u64) -> Self {\n"
            "        Self { capacity, refill_per_sec, tokens: capacity, last_sec: 0 }\n"
            "    }\n"
            "    pub fn allow(&mut self, now_sec: u64, cost: u64) -> bool {\n"
            "        if now_sec > self.last_sec {\n"
            "            let added = (now_sec - self.last_sec).saturating_mul(self.refill_per_sec);\n"
            "            self.tokens = self.tokens.saturating_add(added).min(self.capacity);\n"
            "            self.last_sec = now_sec;\n"
            "        }\n"
            "        if self.tokens >= cost {\n"
            "            self.tokens -= cost;\n"
            "            true\n"
            "        } else {\n"
            "            false\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut tb = TokenBucket::new(10, 2);\n"
            "    assert!(tb.allow(0, 8));\n"
            "    assert!(!tb.allow(0, 3));\n"
            "    assert!(tb.allow(1, 4));\n"
            "    assert!(!tb.allow(1, 1));\n"
            "    assert!(tb.allow(100, 10));\n"
            "    assert!(!tb.allow(100, 1));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_varint_leb128",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement unsigned LEB128 encoding/decoding: `pub fn encode_uleb128(mut n: u64) -> Vec<u8>` "
            "and `pub fn decode_uleb128(bytes: &[u8]) -> Result<(u64, usize), String>` returning "
            "`(value, bytes_consumed)`. Reject truncated inputs or overflow beyond 64 bits."
        ),
        reference_solution=(
            "pub fn encode_uleb128(mut n: u64) -> Vec<u8> {\n"
            "    let mut out = Vec::new();\n"
            "    loop {\n"
            "        let mut byte = (n & 0x7f) as u8;\n"
            "        n >>= 7;\n"
            "        if n != 0 {\n"
            "            byte |= 0x80;\n"
            "        }\n"
            "        out.push(byte);\n"
            "        if n == 0 {\n"
            "            break;\n"
            "        }\n"
            "    }\n"
            "    out\n"
            "}\n\n"
            "pub fn decode_uleb128(bytes: &[u8]) -> Result<(u64, usize), String> {\n"
            "    let mut val = 0u64;\n"
            "    let mut shift = 0u32;\n"
            "    for (i, &b) in bytes.iter().enumerate() {\n"
            "        if shift >= 64 || (shift == 63 && (b & 0x7f) > 1) {\n"
            "            return Err(\"overflow\".to_string());\n"
            "        }\n"
            "        val |= u64::from(b & 0x7f) << shift;\n"
            "        if b & 0x80 == 0 {\n"
            "            return Ok((val, i + 1));\n"
            "        }\n"
            "        shift += 7;\n"
            "    }\n"
            "    Err(\"truncated\".to_string())\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    for &v in &[0u64, 1, 127, 128, 624485, u64::MAX] {\n"
            "        let enc = encode_uleb128(v);\n"
            "        let (dec, used) = decode_uleb128(&enc).unwrap();\n"
            "        assert_eq!(dec, v);\n"
            "        assert_eq!(used, enc.len());\n"
            "    }\n"
            "    assert!(decode_uleb128(&[0x80]).is_err());\n"
            "    assert!(decode_uleb128(&[0xff; 11]).is_err());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_group_anagrams_sorted",
        category="algorithms",
        difficulty="easy",
        prompt=(
            "Implement `pub fn group_anagrams(words: &[&str]) -> Vec<Vec<String>>` that groups anagrams "
            "together, sorts strings inside each group lexicographically, and sorts the outer vector by "
            "each group's first element."
        ),
        reference_solution=(
            "use std::collections::BTreeMap;\n\n"
            "pub fn group_anagrams(words: &[&str]) -> Vec<Vec<String>> {\n"
            "    let mut map: BTreeMap<Vec<char>, Vec<String>> = BTreeMap::new();\n"
            "    for &w in words {\n"
            "        let mut key: Vec<char> = w.chars().collect();\n"
            "        key.sort_unstable();\n"
            "        map.entry(key).or_default().push(w.to_string());\n"
            "    }\n"
            "    let mut groups: Vec<Vec<String>> = map\n"
            "        .into_values()\n"
            "        .map(|mut g| {\n"
            "            g.sort();\n"
            "            g\n"
            "        })\n"
            "        .collect();\n"
            "    groups.sort_by(|a, b| a[0].cmp(&b[0]));\n"
            "    groups\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let got = group_anagrams(&[\"eat\", \"tea\", \"tan\", \"ate\", \"nat\", \"bat\"]);\n"
            "    assert_eq!(got, vec![vec![\"ate\", \"eat\", \"tea\"], vec![\"bat\"], vec![\"nat\", \"tan\"]]);\n"
            "    assert!(group_anagrams(&[]).is_empty());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_monotonic_window_max",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn sliding_window_max(nums: &[i32], k: usize) -> Vec<i32>` in O(N) time "
            "using `std::collections::VecDeque`. Return empty `Vec` if `k == 0` or `k > nums.len()`."
        ),
        reference_solution=(
            "use std::collections::VecDeque;\n\n"
            "pub fn sliding_window_max(nums: &[i32], k: usize) -> Vec<i32> {\n"
            "    if k == 0 || k > nums.len() {\n"
            "        return Vec::new();\n"
            "    }\n"
            "    let mut dq: VecDeque<usize> = VecDeque::new();\n"
            "    let mut out = Vec::with_capacity(nums.len() - k + 1);\n"
            "    for (i, &val) in nums.iter().enumerate() {\n"
            "        while let Some(&front) = dq.front() {\n"
            "            if front + k <= i {\n"
            "                dq.pop_front();\n"
            "            } else {\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "        while let Some(&back) = dq.back() {\n"
            "            if nums[back] <= val {\n"
            "                dq.pop_back();\n"
            "            } else {\n"
            "                break;\n"
            "            }\n"
            "        }\n"
            "        dq.push_back(i);\n"
            "        if i + 1 >= k {\n"
            "            out.push(nums[dq[0]]);\n"
            "        }\n"
            "    }\n"
            "    out\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(sliding_window_max(&[1, 3, -1, -3, 5, 3, 6, 7], 3), vec![3, 3, 5, 5, 6, 7]);\n"
            "    assert_eq!(sliding_window_max(&[4, 2], 3), vec![]);\n"
            "    assert_eq!(sliding_window_max(&[4, 2], 0), vec![]);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_dijkstra_shortest",
        category="algorithms",
        difficulty="hard",
        prompt=(
            "Implement `pub fn dijkstra(n: usize, edges: &[(usize, usize, u64)], src: usize) -> Vec<Option<u64>>` "
            "for a directed weighted graph with `n` vertices `0..n` using `BinaryHeap` + `std::cmp::Reverse`."
        ),
        reference_solution=(
            "use std::cmp::Reverse;\n"
            "use std::collections::BinaryHeap;\n\n"
            "pub fn dijkstra(n: usize, edges: &[(usize, usize, u64)], src: usize) -> Vec<Option<u64>> {\n"
            "    let mut adj = vec![Vec::new(); n];\n"
            "    for &(u, v, w) in edges {\n"
            "        if u < n && v < n {\n"
            "            adj[u].push((v, w));\n"
            "        }\n"
            "    }\n"
            "    let mut dist = vec![None; n];\n"
            "    if src >= n {\n"
            "        return dist;\n"
            "    }\n"
            "    let mut heap = BinaryHeap::new();\n"
            "    dist[src] = Some(0);\n"
            "    heap.push(Reverse((0u64, src)));\n"
            "    while let Some(Reverse((d, u))) = heap.pop() {\n"
            "        if dist[u].is_some_and(|best| d > best) {\n"
            "            continue;\n"
            "        }\n"
            "        for &(v, w) in &adj[u] {\n"
            "            let nd = d.saturating_add(w);\n"
            "            if dist[v].is_none_or(|best| nd < best) {\n"
            "                dist[v] = Some(nd);\n"
            "                heap.push(Reverse((nd, v)));\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    dist\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let edges = [(0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1), (2, 3, 5)];\n"
            "    assert_eq!(dijkstra(5, &edges, 0), vec![Some(0), Some(3), Some(1), Some(4), None]);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_ini_section_parser",
        category="error_handling",
        difficulty="medium",
        prompt=(
            "Implement `pub fn parse_ini(text: &str) -> Result<std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>>, String>` "
            "parsing `[section]` headers and `key = value` lines. Ignore empty lines and comments starting with `#` or `;`. "
            "Keys before any `[section]` belong to `\"default\"`. Return `Err` on malformed header or line without `=`."
        ),
        reference_solution=(
            "use std::collections::BTreeMap;\n\n"
            "pub fn parse_ini(text: &str) -> Result<BTreeMap<String, BTreeMap<String, String>>, String> {\n"
            "    let mut out: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();\n"
            "    let mut sec = \"default\".to_string();\n"
            "    for (idx, raw) in text.lines().enumerate() {\n"
            "        let line = raw.trim();\n"
            "        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {\n"
            "            continue;\n"
            "        }\n"
            "        if let Some(rest) = line.strip_prefix('[') {\n"
            "            let Some(name) = rest.strip_suffix(']') else {\n"
            "                return Err(format!(\"line {}: unclosed section\", idx + 1));\n"
            "            };\n"
            "            let name = name.trim();\n"
            "            if name.is_empty() {\n"
            "                return Err(format!(\"line {}: empty section\", idx + 1));\n"
            "            }\n"
            "            sec = name.to_string();\n"
            "            out.entry(sec.clone()).or_default();\n"
            "        } else if let Some((k, v)) = line.split_once('=') {\n"
            "            let k = k.trim();\n"
            "            if k.is_empty() {\n"
            "                return Err(format!(\"line {}: empty key\", idx + 1));\n"
            "            }\n"
            "            out.entry(sec.clone()).or_default().insert(k.to_string(), v.trim().to_string());\n"
            "        } else {\n"
            "            return Err(format!(\"line {}: missing '='\", idx + 1));\n"
            "        }\n"
            "    }\n"
            "    Ok(out)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let ini = \"# comment\\nroot=1\\n[db]\\nhost = localhost\\nport = 5432\\n\";\n"
            "    let m = parse_ini(ini).unwrap();\n"
            "    assert_eq!(m[\"default\"][\"root\"], \"1\");\n"
            "    assert_eq!(m[\"db\"][\"host\"], \"localhost\");\n"
            "    assert!(parse_ini(\"[broken\").is_err());\n"
            "    assert!(parse_ini(\"no_equals_here\").is_err());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_arena_tree_depth",
        category="ownership",
        difficulty="medium",
        prompt=(
            "Implement an arena-backed tree `pub struct ArenaTree<T>` using `Vec` indices (no `Rc`/`RefCell`) "
            "with `new()`, `add_node(&mut self, val: T, parent: Option<usize>) -> usize`, "
            "`value(&self, id: usize) -> Option<&T>`, and `depth(&self, id: usize) -> Option<usize>` "
            "(root has depth `0`)."
        ),
        reference_solution=(
            "struct Node<T> {\n"
            "    val: T,\n"
            "    parent: Option<usize>,\n"
            "}\n\n"
            "pub struct ArenaTree<T> {\n"
            "    nodes: Vec<Node<T>>,\n"
            "}\n\n"
            "impl<T> Default for ArenaTree<T> {\n"
            "    fn default() -> Self { Self::new() }\n"
            "}\n\n"
            "impl<T> ArenaTree<T> {\n"
            "    pub fn new() -> Self { Self { nodes: Vec::new() } }\n"
            "    pub fn add_node(&mut self, val: T, parent: Option<usize>) -> usize {\n"
            "        let id = self.nodes.len();\n"
            "        self.nodes.push(Node { val, parent });\n"
            "        id\n"
            "    }\n"
            "    pub fn value(&self, id: usize) -> Option<&T> {\n"
            "        self.nodes.get(id).map(|n| &n.val)\n"
            "    }\n"
            "    pub fn depth(&self, mut id: usize) -> Option<usize> {\n"
            "        if id >= self.nodes.len() {\n"
            "            return None;\n"
            "        }\n"
            "        let mut d = 0;\n"
            "        while let Some(p) = self.nodes[id].parent {\n"
            "            d += 1;\n"
            "            id = p;\n"
            "        }\n"
            "        Some(d)\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut t = ArenaTree::new();\n"
            "    let r = t.add_node(\"root\", None);\n"
            "    let c1 = t.add_node(\"c1\", Some(r));\n"
            "    let c2 = t.add_node(\"c2\", Some(c1));\n"
            "    assert_eq!(t.value(c2), Some(&\"c2\"));\n"
            "    assert_eq!(t.depth(r), Some(0));\n"
            "    assert_eq!(t.depth(c2), Some(2));\n"
            "    assert_eq!(t.depth(99), None);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_trait_object_pipeline",
        category="traits",
        difficulty="medium",
        prompt=(
            "Define `pub trait Transform { fn apply(&self, s: String) -> String; }` and `pub struct Pipeline` "
            "holding `Vec<Box<dyn Transform>>` with `new()`, `push(&mut self, step: Box<dyn Transform>)`, "
            "and `run(&self, input: &str) -> String`. Also implement `pub struct TrimStep` and `pub struct UpperStep`."
        ),
        reference_solution=(
            "pub trait Transform {\n"
            "    fn apply(&self, s: String) -> String;\n"
            "}\n\n"
            "pub struct TrimStep;\n"
            "impl Transform for TrimStep {\n"
            "    fn apply(&self, s: String) -> String { s.trim().to_string() }\n"
            "}\n\n"
            "pub struct UpperStep;\n"
            "impl Transform for UpperStep {\n"
            "    fn apply(&self, s: String) -> String { s.to_uppercase() }\n"
            "}\n\n"
            "#[derive(Default)]\n"
            "pub struct Pipeline {\n"
            "    steps: Vec<Box<dyn Transform>>,\n"
            "}\n\n"
            "impl Pipeline {\n"
            "    pub fn new() -> Self { Self::default() }\n"
            "    pub fn push(&mut self, step: Box<dyn Transform>) { self.steps.push(step); }\n"
            "    pub fn run(&self, input: &str) -> String {\n"
            "        self.steps.iter().fold(input.to_string(), |acc, s| s.apply(acc))\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut p = Pipeline::new();\n"
            "    p.push(Box::new(TrimStep));\n"
            "    p.push(Box::new(UpperStep));\n"
            "    assert_eq!(p.run(\"  hello rust  \"), \"HELLO RUST\");\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_histogram_buckets",
        category="algorithms",
        difficulty="easy",
        prompt=(
            "Implement `pub fn word_frequencies_sorted(text: &str) -> Vec<(String, usize)>` that extracts "
            "lowercase ASCII alphanumeric words (splitting on non-alphanumeric chars) and returns `(word, count)` "
            "sorted by descending count, then lexicographically by word."
        ),
        reference_solution=(
            "use std::collections::HashMap;\n\n"
            "pub fn word_frequencies_sorted(text: &str) -> Vec<(String, usize)> {\n"
            "    let mut counts: HashMap<String, usize> = HashMap::new();\n"
            "    for raw in text.split(|c: char| !c.is_ascii_alphanumeric()) {\n"
            "        if !raw.is_empty() {\n"
            "            *counts.entry(raw.to_ascii_lowercase()).or_insert(0) += 1;\n"
            "        }\n"
            "    }\n"
            "    let mut out: Vec<(String, usize)> = counts.into_iter().collect();\n"
            "    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));\n"
            "    out\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let got = word_frequencies_sorted(\"Rust, rust! Safe & fast; fast.\");\n"
            "    assert_eq!(got, vec![(\"fast\".into(), 2), (\"rust\".into(), 2), (\"safe\".into(), 1)]);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_bitset_u64",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement `pub struct BitSet` backed by `Vec<u64>` with `new(n_bits: usize)`, "
            "`set(&mut self, idx: usize)`, `clear(&mut self, idx: usize)`, `get(&self, idx: usize) -> bool`, "
            "and `count_ones(&self) -> usize`. Out-of-bounds `idx >= n_bits` must be ignored / return `false`."
        ),
        reference_solution=(
            "pub struct BitSet {\n"
            "    n_bits: usize,\n"
            "    words: Vec<u64>,\n"
            "}\n\n"
            "impl BitSet {\n"
            "    pub fn new(n_bits: usize) -> Self {\n"
            "        Self { n_bits, words: vec![0; n_bits.div_ceil(64)] }\n"
            "    }\n"
            "    pub fn set(&mut self, idx: usize) {\n"
            "        if idx < self.n_bits {\n"
            "            self.words[idx / 64] |= 1u64 << (idx % 64);\n"
            "        }\n"
            "    }\n"
            "    pub fn clear(&mut self, idx: usize) {\n"
            "        if idx < self.n_bits {\n"
            "            self.words[idx / 64] &= !(1u64 << (idx % 64));\n"
            "        }\n"
            "    }\n"
            "    pub fn get(&self, idx: usize) -> bool {\n"
            "        idx < self.n_bits && (self.words[idx / 64] & (1u64 << (idx % 64))) != 0\n"
            "    }\n"
            "    pub fn count_ones(&self) -> usize {\n"
            "        self.words.iter().map(|w| w.count_ones() as usize).sum()\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut bs = BitSet::new(130);\n"
            "    bs.set(0); bs.set(63); bs.set(64); bs.set(129); bs.set(500);\n"
            "    assert!(bs.get(64) && !bs.get(500));\n"
            "    assert_eq!(bs.count_ones(), 4);\n"
            "    bs.clear(63);\n"
            "    assert!(!bs.get(63));\n"
            "    assert_eq!(bs.count_ones(), 3);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_longest_common_prefix_borrow",
        category="lifetimes",
        difficulty="easy",
        prompt=(
            "Implement `pub fn longest_common_prefix<'a>(items: &[&'a str]) -> &'a str` returning a "
            "zero-copy slice of `items[0]` that is the longest UTF-8-safe prefix shared by all strings "
            "in `items` (or `\"\"` if `items` is empty)."
        ),
        reference_solution=(
            "pub fn longest_common_prefix<'a>(items: &[&'a str]) -> &'a str {\n"
            "    let Some(&first) = items.first() else {\n"
            "        return \"\";\n"
            "    };\n"
            "    let mut end = first.len();\n"
            "    for &s in &items[1..] {\n"
            "        end = first\n"
            "            .char_indices()\n"
            "            .zip(s.chars())\n"
            "            .take_while(|&((idx, c1), c2)| idx < end && c1 == c2)\n"
            "            .last()\n"
            "            .map_or(0, |((idx, c1), _)| idx + c1.len_utf8());\n"
            "        if end == 0 {\n"
            "            break;\n"
            "        }\n"
            "    }\n"
            "    &first[..end]\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(longest_common_prefix(&[\"flower\", \"flow\", \"flight\"]), \"fl\");\n"
            "    assert_eq!(longest_common_prefix(&[\"café\", \"cafeteria\"]), \"caf\");\n"
            "    assert_eq!(longest_common_prefix(&[\"dog\", \"car\"]), \"\");\n"
            "    assert_eq!(longest_common_prefix(&[]), \"\");\n"
            "}"
        ),
    ),
)
