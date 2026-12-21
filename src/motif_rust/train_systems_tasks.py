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
    # --- Motif-Rust v2 Expansion (+20 disjoint Systems tasks => 40 total) ---
    RustSystemsTask(
        task_id="train_sys_zero_copy_query_pairs",
        category="lifetimes",
        difficulty="medium",
        prompt=(
            "Implement `pub fn parse_query_pairs(query: &str) -> Vec<(&str, &str)>` that splits "
            "an optional leading `'?'`, splits on `'&'`, ignores empty segments, and for each segment splits "
            "on the first `'='` into `(key, value)` (if no `'='`, value is `\"\"`), returning zero-copy slices."
        ),
        reference_solution=(
            "pub fn parse_query_pairs(query: &str) -> Vec<(&str, &str)> {\n"
            "    let trimmed = query.strip_prefix('?').unwrap_or(query);\n"
            "    trimmed\n"
            "        .split('&')\n"
            "        .filter(|seg| !seg.is_empty())\n"
            "        .map(|seg| seg.split_once('=').unwrap_or((seg, \"\")))\n"
            "        .collect()\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(parse_query_pairs(\"?a=1&b=two&flag&&c=3=4\"), vec![(\"a\", \"1\"), (\"b\", \"two\"), (\"flag\", \"\"), (\"c\", \"3=4\")]);\n"
            "    assert_eq!(parse_query_pairs(\"\"), Vec::<(&str, &str)>::new());\n"
            "    assert_eq!(parse_query_pairs(\"?\"), Vec::<(&str, &str)>::new());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_cow_collapse_slashes",
        category="ownership",
        difficulty="medium",
        prompt=(
            "Implement `pub fn collapse_slashes<'a>(path: &'a str) -> std::borrow::Cow<'a, str>` that "
            "collapses consecutive `'/'` characters into a single `'/'`. If `path` contains no `\"//\"`, "
            "return `Cow::Borrowed(path)` without allocating."
        ),
        reference_solution=(
            "use std::borrow::Cow;\n\n"
            "pub fn collapse_slashes<'a>(path: &'a str) -> Cow<'a, str> {\n"
            "    if !path.contains(\"//\") {\n"
            "        return Cow::Borrowed(path);\n"
            "    }\n"
            "    let mut out = String::with_capacity(path.len());\n"
            "    let mut prev_slash = false;\n"
            "    for ch in path.chars() {\n"
            "        if ch == '/' {\n"
            "            if !prev_slash {\n"
            "                out.push('/');\n"
            "            }\n"
            "            prev_slash = true;\n"
            "        } else {\n"
            "            out.push(ch);\n"
            "            prev_slash = false;\n"
            "        }\n"
            "    }\n"
            "    Cow::Owned(out)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    use std::borrow::Cow;\n"
            "    let clean = collapse_slashes(\"/usr/local/bin\");\n"
            "    assert!(matches!(clean, Cow::Borrowed(\"/usr/local/bin\")));\n"
            "    let fixed = collapse_slashes(\"///a//b///c/\");\n"
            "    assert_eq!(fixed.as_ref(), \"/a/b/c/\");\n"
            "    assert!(matches!(fixed, Cow::Owned(_)));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_lifetime_between_delimiters",
        category="lifetimes",
        difficulty="easy",
        prompt=(
            "Implement `pub fn extract_between(text: &str, open: char, close: char) -> Option<&str>` "
            "returning the zero-copy substring strictly between the first occurrence of `open` and the first "
            "subsequent occurrence of `close`, or `None` if not found."
        ),
        reference_solution=(
            "pub fn extract_between(text: &str, open: char, close: char) -> Option<&str> {\n"
            "    let (_, rest) = text.split_once(open)?;\n"
            "    let (inner, _) = rest.split_once(close)?;\n"
            "    Some(inner)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(extract_between(\"fn f(x: i32) -> i32\", '(', ')'), Some(\"x: i32\"));\n"
            "    assert_eq!(extract_between(\"a [one] [two]\", '[', ']'), Some(\"one\"));\n"
            "    assert_eq!(extract_between(\"no close (here\", '(', ')'), None);\n"
            "    assert_eq!(extract_between(\"empty <>\", '<', '>'), Some(\"\"));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_error_duration_parser",
        category="error_handling",
        difficulty="medium",
        prompt=(
            "Define `#[derive(Debug, PartialEq, Eq)] pub enum DurationErr { Empty, InvalidNumber, UnknownUnit }` "
            "implementing `std::fmt::Display` and `std::error::Error`, and implement "
            "`pub fn parse_duration_ms(spec: &str) -> Result<u64, DurationErr>` supporting suffixes "
            "`\"ms\"`, `\"s\"`, `\"m\"`, `\"h\"` (whitespace trimmed, checked multiplication, overflow -> `InvalidNumber`)."
        ),
        reference_solution=(
            "use std::fmt;\n\n"
            "#[derive(Debug, PartialEq, Eq)]\n"
            "pub enum DurationErr {\n"
            "    Empty,\n"
            "    InvalidNumber,\n"
            "    UnknownUnit,\n"
            "}\n\n"
            "impl fmt::Display for DurationErr {\n"
            "    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {\n"
            "        match self {\n"
            "            Self::Empty => write!(f, \"empty duration\"),\n"
            "            Self::InvalidNumber => write!(f, \"invalid number\"),\n"
            "            Self::UnknownUnit => write!(f, \"unknown unit\"),\n"
            "        }\n"
            "    }\n"
            "}\n\n"
            "impl std::error::Error for DurationErr {}\n\n"
            "pub fn parse_duration_ms(spec: &str) -> Result<u64, DurationErr> {\n"
            "    let s = spec.trim();\n"
            "    if s.is_empty() {\n"
            "        return Err(DurationErr::Empty);\n"
            "    }\n"
            "    let split_idx = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());\n"
            "    let (num_part, unit_part) = s.split_at(split_idx);\n"
            "    if num_part.is_empty() {\n"
            "        return Err(DurationErr::InvalidNumber);\n"
            "    }\n"
            "    let val: u64 = num_part.parse().map_err(|_| DurationErr::InvalidNumber)?;\n"
            "    let mult: u64 = match unit_part {\n"
            "        \"ms\" => 1,\n"
            "        \"s\" => 1_000,\n"
            "        \"m\" => 60_000,\n"
            "        \"h\" => 3_600_000,\n"
            "        _ => return Err(DurationErr::UnknownUnit),\n"
            "    };\n"
            "    val.checked_mul(mult).ok_or(DurationErr::InvalidNumber)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(parse_duration_ms(\"250ms\"), Ok(250));\n"
            "    assert_eq!(parse_duration_ms(\" 5s \"), Ok(5_000));\n"
            "    assert_eq!(parse_duration_ms(\"2m\"), Ok(120_000));\n"
            "    assert_eq!(parse_duration_ms(\"1h\"), Ok(3_600_000));\n"
            "    assert_eq!(parse_duration_ms(\"\"), Err(DurationErr::Empty));\n"
            "    assert_eq!(parse_duration_ms(\"10d\"), Err(DurationErr::UnknownUnit));\n"
            "    assert_eq!(parse_duration_ms(\"abc\"), Err(DurationErr::InvalidNumber));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_checked_rpn_eval",
        category="error_handling",
        difficulty="medium",
        prompt=(
            "Implement `pub fn eval_rpn(expr: &str) -> Result<i64, String>` evaluating whitespace-separated "
            "Reverse Polish Notation with `+`, `-`, `*`, `/` using checked `i64` arithmetic. Return `Err` on "
            "empty input, unknown token, stack underflow, division by zero, overflow, or leftover stack items."
        ),
        reference_solution=(
            "pub fn eval_rpn(expr: &str) -> Result<i64, String> {\n"
            "    let mut stack: Vec<i64> = Vec::new();\n"
            "    for tok in expr.split_whitespace() {\n"
            "        match tok {\n"
            "            \"+\" | \"-\" | \"*\" | \"/\" => {\n"
            "                let rhs = stack.pop().ok_or_else(|| \"underflow\".to_string())?;\n"
            "                let lhs = stack.pop().ok_or_else(|| \"underflow\".to_string())?;\n"
            "                let res = match tok {\n"
            "                    \"+\" => lhs.checked_add(rhs).ok_or_else(|| \"overflow\".to_string())?,\n"
            "                    \"-\" => lhs.checked_sub(rhs).ok_or_else(|| \"overflow\".to_string())?,\n"
            "                    \"*\" => lhs.checked_mul(rhs).ok_or_else(|| \"overflow\".to_string())?,\n"
            "                    \"/\" => {\n"
            "                        if rhs == 0 {\n"
            "                            return Err(\"div by zero\".to_string());\n"
            "                        }\n"
            "                        lhs.checked_div(rhs).ok_or_else(|| \"overflow\".to_string())?\n"
            "                    }\n"
            "                    _ => unreachable!(),\n"
            "                };\n"
            "                stack.push(res);\n"
            "            }\n"
            "            _ => {\n"
            "                let v = tok.parse::<i64>().map_err(|_| format!(\"bad token: {tok}\"))?;\n"
            "                stack.push(v);\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    if stack.len() != 1 {\n"
            "        return Err(\"invalid stack depth\".to_string());\n"
            "    }\n"
            "    Ok(stack[0])\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(eval_rpn(\"3 4 + 2 * 7 /\"), Ok(2));\n"
            "    assert_eq!(eval_rpn(\"5 1 2 + 4 * + 3 -\"), Ok(14));\n"
            "    assert!(eval_rpn(\"4 0 /\").is_err());\n"
            "    assert!(eval_rpn(\"1 +\").is_err());\n"
            "    assert!(eval_rpn(\"1 2\").is_err());\n"
            "    assert!(eval_rpn(\"\").is_err());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_cidr_ipv4_parser",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement `pub struct Ipv4Cidr { pub network: u32, pub prefix: u8 }` with "
            "`pub fn parse(s: &str) -> Result<Self, String>` (parses `\"a.b.c.d/p\"` with `p <= 32` and masks "
            "`network` to its network address) and `pub fn contains(&self, ip: [u8; 4]) -> bool`."
        ),
        reference_solution=(
            "#[derive(Debug, Clone, Copy, PartialEq, Eq)]\n"
            "pub struct Ipv4Cidr {\n"
            "    pub network: u32,\n"
            "    pub prefix: u8,\n"
            "}\n\n"
            "impl Ipv4Cidr {\n"
            "    fn mask_for(prefix: u8) -> u32 {\n"
            "        if prefix == 0 {\n"
            "            0\n"
            "        } else {\n"
            "            u32::MAX << (32 - u32::from(prefix))\n"
            "        }\n"
            "    }\n\n"
            "    pub fn parse(s: &str) -> Result<Self, String> {\n"
            "        let (ip_str, pre_str) = s.split_once('/').ok_or_else(|| \"missing slash\".to_string())?;\n"
            "        let parts: Vec<&str> = ip_str.split('.').collect();\n"
            "        if parts.len() != 4 {\n"
            "            return Err(\"invalid ipv4\".to_string());\n"
            "        }\n"
            "        let mut octets = [0u8; 4];\n"
            "        for (dst, src) in octets.iter_mut().zip(parts) {\n"
            "            *dst = src.parse::<u8>().map_err(|_| \"bad octet\".to_string())?;\n"
            "        }\n"
            "        let prefix = pre_str.parse::<u8>().map_err(|_| \"bad prefix\".to_string())?;\n"
            "        if prefix > 32 {\n"
            "            return Err(\"prefix > 32\".to_string());\n"
            "        }\n"
            "        let mask = Self::mask_for(prefix);\n"
            "        Ok(Self {\n"
            "            network: u32::from_be_bytes(octets) & mask,\n"
            "            prefix,\n"
            "        })\n"
            "    }\n\n"
            "    pub fn contains(&self, ip: [u8; 4]) -> bool {\n"
            "        (u32::from_be_bytes(ip) & Self::mask_for(self.prefix)) == self.network\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let cidr = Ipv4Cidr::parse(\"192.168.1.42/24\").unwrap();\n"
            "    assert!(cidr.contains([192, 168, 1, 1]));\n"
            "    assert!(cidr.contains([192, 168, 1, 255]));\n"
            "    assert!(!cidr.contains([192, 168, 2, 1]));\n"
            "    let all = Ipv4Cidr::parse(\"0.0.0.0/0\").unwrap();\n"
            "    assert!(all.contains([10, 20, 30, 40]));\n"
            "    assert!(Ipv4Cidr::parse(\"10.0.0.1/33\").is_err());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_generic_median_tracker",
        category="traits",
        difficulty="medium",
        prompt=(
            "Implement `pub struct RunningMedian` using two `std::collections::BinaryHeap`s (`low` max-heap "
            "and `high` min-heap via `std::cmp::Reverse`) with `pub fn new() -> Self`, "
            "`pub fn add(&mut self, value: i64)`, and `pub fn median(&self) -> Option<f64>` "
            "(average of middle two elements if even count)."
        ),
        reference_solution=(
            "use std::cmp::Reverse;\n"
            "use std::collections::BinaryHeap;\n\n"
            "#[derive(Default)]\n"
            "pub struct RunningMedian {\n"
            "    low: BinaryHeap<i64>,\n"
            "    high: BinaryHeap<Reverse<i64>>,\n"
            "}\n\n"
            "impl RunningMedian {\n"
            "    pub fn new() -> Self {\n"
            "        Self::default()\n"
            "    }\n\n"
            "    pub fn add(&mut self, value: i64) {\n"
            "        self.low.push(value);\n"
            "        if let Some(top) = self.low.pop() {\n"
            "            self.high.push(Reverse(top));\n"
            "        }\n"
            "        if self.high.len() > self.low.len() {\n"
            "            if let Some(Reverse(val)) = self.high.pop() {\n"
            "                self.low.push(val);\n"
            "            }\n"
            "        }\n"
            "    }\n\n"
            "    pub fn median(&self) -> Option<f64> {\n"
            "        let lo = *self.low.peek()?;\n"
            "        if self.low.len() > self.high.len() {\n"
            "            Some(lo as f64)\n"
            "        } else {\n"
            "            let Reverse(hi) = *self.high.peek()?;\n"
            "            Some((lo as f64 + hi as f64) / 2.0)\n"
            "        }\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut m = RunningMedian::new();\n"
            "    assert_eq!(m.median(), None);\n"
            "    m.add(5);\n"
            "    assert_eq!(m.median(), Some(5.0));\n"
            "    m.add(2);\n"
            "    assert_eq!(m.median(), Some(3.5));\n"
            "    m.add(10);\n"
            "    assert_eq!(m.median(), Some(5.0));\n"
            "    m.add(4);\n"
            "    assert_eq!(m.median(), Some(4.5));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_generic_stable_partition",
        category="traits",
        difficulty="easy",
        prompt=(
            "Implement `pub fn stable_partition_clone<T: Clone, F: FnMut(&T) -> bool>(items: &[T], pred: F) -> (Vec<T>, Vec<T>)` "
            "returning `(matching, non_matching)` while preserving original relative order in both vectors."
        ),
        reference_solution=(
            "pub fn stable_partition_clone<T: Clone, F: FnMut(&T) -> bool>(\n"
            "    items: &[T],\n"
            "    mut pred: F,\n"
            ") -> (Vec<T>, Vec<T>) {\n"
            "    let mut yes = Vec::new();\n"
            "    let mut no = Vec::new();\n"
            "    for item in items {\n"
            "        if pred(item) {\n"
            "            yes.push(item.clone());\n"
            "        } else {\n"
            "            no.push(item.clone());\n"
            "        }\n"
            "    }\n"
            "    (yes, no)\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let words = vec![\"alpha\", \"to\", \"beta\", \"go\", \"gamma\"];\n"
            "    let (long, short) = stable_partition_clone(&words, |w| w.len() >= 4);\n"
            "    assert_eq!(long, vec![\"alpha\", \"beta\", \"gamma\"]);\n"
            "    assert_eq!(short, vec![\"to\", \"go\"]);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_trait_metric_aggregator",
        category="traits",
        difficulty="medium",
        prompt=(
            "Define `pub trait Reducer { fn push(&mut self, v: f64); fn result(&self) -> Option<f64>; }` and "
            "implement two structs `SumReducer` and `MaxReducer` (with `Default`/`new()`) plus generic "
            "`pub fn fold_metric<R: Reducer + Default>(values: &[f64]) -> Option<f64>`."
        ),
        reference_solution=(
            "pub trait Reducer {\n"
            "    fn push(&mut self, v: f64);\n"
            "    fn result(&self) -> Option<f64>;\n"
            "}\n\n"
            "#[derive(Default)]\n"
            "pub struct SumReducer {\n"
            "    total: f64,\n"
            "    count: usize,\n"
            "}\n\n"
            "impl SumReducer {\n"
            "    pub fn new() -> Self {\n"
            "        Self::default()\n"
            "    }\n"
            "}\n\n"
            "impl Reducer for SumReducer {\n"
            "    fn push(&mut self, v: f64) {\n"
            "        self.total += v;\n"
            "        self.count += 1;\n"
            "    }\n"
            "    fn result(&self) -> Option<f64> {\n"
            "        (self.count > 0).then_some(self.total)\n"
            "    }\n"
            "}\n\n"
            "#[derive(Default)]\n"
            "pub struct MaxReducer {\n"
            "    best: Option<f64>,\n"
            "}\n\n"
            "impl MaxReducer {\n"
            "    pub fn new() -> Self {\n"
            "        Self::default()\n"
            "    }\n"
            "}\n\n"
            "impl Reducer for MaxReducer {\n"
            "    fn push(&mut self, v: f64) {\n"
            "        self.best = Some(match self.best {\n"
            "            Some(cur) if cur >= v => cur,\n"
            "            _ => v,\n"
            "        });\n"
            "    }\n"
            "    fn result(&self) -> Option<f64> {\n"
            "        self.best\n"
            "    }\n"
            "}\n\n"
            "pub fn fold_metric<R: Reducer + Default>(values: &[f64]) -> Option<f64> {\n"
            "    let mut r = R::default();\n"
            "    for &v in values {\n"
            "        r.push(v);\n"
            "    }\n"
            "    r.result()\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(fold_metric::<SumReducer>(&[1.5, 2.5, 3.0]), Some(7.0));\n"
            "    assert_eq!(fold_metric::<MaxReducer>(&[-5.0, -2.0, -9.0]), Some(-2.0));\n"
            "    assert_eq!(fold_metric::<SumReducer>(&[]), None);\n"
            "    assert_eq!(fold_metric::<MaxReducer>(&[]), None);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_iterator_run_length_groups",
        category="traits",
        difficulty="medium",
        prompt=(
            "Implement a zero-copy iterator `pub struct RunGroups<'a, T> { slice: &'a [T] }` with "
            "`pub fn run_groups<T: PartialEq>(slice: &[T]) -> RunGroups<'_, T>` implementing "
            "`Iterator<Item = (&'a T, usize)>` that yields consecutive equal runs as `(elem_ref, count)`."
        ),
        reference_solution=(
            "pub struct RunGroups<'a, T> {\n"
            "    slice: &'a [T],\n"
            "}\n\n"
            "pub fn run_groups<T: PartialEq>(slice: &[T]) -> RunGroups<'_, T> {\n"
            "    RunGroups { slice }\n"
            "}\n\n"
            "impl<'a, T: PartialEq> Iterator for RunGroups<'a, T> {\n"
            "    type Item = (&'a T, usize);\n\n"
            "    fn next(&mut self) -> Option<Self::Item> {\n"
            "        let first = self.slice.first()?;\n"
            "        let count = self.slice.iter().take_while(|&x| x == first).count();\n"
            "        self.slice = &self.slice[count..];\n"
            "        Some((first, count))\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let data = [1, 1, 2, 3, 3, 3, 1];\n"
            "    let got: Vec<(i32, usize)> = run_groups(&data).map(|(&v, c)| (v, c)).collect();\n"
            "    assert_eq!(got, vec![(1, 2), (2, 1), (3, 3), (1, 1)]);\n"
            "    let empty: [u8; 0] = [];\n"
            "    assert_eq!(run_groups(&empty).count(), 0);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_arena_doubly_linked_list",
        category="ownership",
        difficulty="hard",
        prompt=(
            "Implement an index-based doubly linked list `pub struct ArenaList<T>` (ZERO `unsafe`) supporting "
            "`new()`, `push_front(&mut self, val: T) -> usize`, `push_back(&mut self, val: T) -> usize`, "
            "`remove(&mut self, idx: usize) -> Option<T>`, and `to_vec(&self) -> Vec<T>` where `T: Clone`."
        ),
        reference_solution=(
            "struct Node<T> {\n"
            "    val: Option<T>,\n"
            "    prev: Option<usize>,\n"
            "    next: Option<usize>,\n"
            "}\n\n"
            "pub struct ArenaList<T> {\n"
            "    nodes: Vec<Node<T>>,\n"
            "    head: Option<usize>,\n"
            "    tail: Option<usize>,\n"
            "}\n\n"
            "impl<T> Default for ArenaList<T> {\n"
            "    fn default() -> Self {\n"
            "        Self { nodes: Vec::new(), head: None, tail: None }\n"
            "    }\n"
            "}\n\n"
            "impl<T> ArenaList<T> {\n"
            "    pub fn new() -> Self {\n"
            "        Self::default()\n"
            "    }\n\n"
            "    pub fn push_front(&mut self, val: T) -> usize {\n"
            "        let idx = self.nodes.len();\n"
            "        let old_head = self.head;\n"
            "        self.nodes.push(Node { val: Some(val), prev: None, next: old_head });\n"
            "        if let Some(h) = old_head {\n"
            "            self.nodes[h].prev = Some(idx);\n"
            "        } else {\n"
            "            self.tail = Some(idx);\n"
            "        }\n"
            "        self.head = Some(idx);\n"
            "        idx\n"
            "    }\n\n"
            "    pub fn push_back(&mut self, val: T) -> usize {\n"
            "        let idx = self.nodes.len();\n"
            "        let old_tail = self.tail;\n"
            "        self.nodes.push(Node { val: Some(val), prev: old_tail, next: None });\n"
            "        if let Some(t) = old_tail {\n"
            "            self.nodes[t].next = Some(idx);\n"
            "        } else {\n"
            "            self.head = Some(idx);\n"
            "        }\n"
            "        self.tail = Some(idx);\n"
            "        idx\n"
            "    }\n\n"
            "    pub fn remove(&mut self, idx: usize) -> Option<T> {\n"
            "        let val = self.nodes.get_mut(idx)?.val.take()?;\n"
            "        let prev = self.nodes[idx].prev.take();\n"
            "        let next = self.nodes[idx].next.take();\n"
            "        if let Some(p) = prev {\n"
            "            self.nodes[p].next = next;\n"
            "        } else {\n"
            "            self.head = next;\n"
            "        }\n"
            "        if let Some(n) = next {\n"
            "            self.nodes[n].prev = prev;\n"
            "        } else {\n"
            "            self.tail = prev;\n"
            "        }\n"
            "        Some(val)\n"
            "    }\n"
            "}\n\n"
            "impl<T: Clone> ArenaList<T> {\n"
            "    pub fn to_vec(&self) -> Vec<T> {\n"
            "        let mut out = Vec::new();\n"
            "        let mut cur = self.head;\n"
            "        while let Some(i) = cur {\n"
            "            if let Some(ref v) = self.nodes[i].val {\n"
            "                out.push(v.clone());\n"
            "            }\n"
            "            cur = self.nodes[i].next;\n"
            "        }\n"
            "        out\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut list = ArenaList::new();\n"
            "    let a = list.push_back(10);\n"
            "    let b = list.push_back(20);\n"
            "    let c = list.push_front(5);\n"
            "    assert_eq!(list.to_vec(), vec![5, 10, 20]);\n"
            "    assert_eq!(list.remove(a), Some(10));\n"
            "    assert_eq!(list.remove(a), None);\n"
            "    assert_eq!(list.to_vec(), vec![5, 20]);\n"
            "    assert_eq!(list.remove(c), Some(5));\n"
            "    assert_eq!(list.remove(b), Some(20));\n"
            "    assert_eq!(list.to_vec(), Vec::<i32>::new());\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_sliding_window_min_subarray",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn min_subarray_len_at_least(target: u64, nums: &[u64]) -> usize` returning the "
            "minimal length of a contiguous subarray whose sum is `>= target`, or `0` if none exists (O(n) two-pointer)."
        ),
        reference_solution=(
            "pub fn min_subarray_len_at_least(target: u64, nums: &[u64]) -> usize {\n"
            "    if target == 0 {\n"
            "        return 0;\n"
            "    }\n"
            "    let mut left = 0usize;\n"
            "    let mut sum = 0u64;\n"
            "    let mut best = usize::MAX;\n"
            "    for (right, &x) in nums.iter().enumerate() {\n"
            "        sum = sum.saturating_add(x);\n"
            "        while sum >= target {\n"
            "            best = best.min(right - left + 1);\n"
            "            sum -= nums[left];\n"
            "            left += 1;\n"
            "        }\n"
            "    }\n"
            "    if best == usize::MAX { 0 } else { best }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(min_subarray_len_at_least(7, &[2, 3, 1, 2, 4, 3]), 2);\n"
            "    assert_eq!(min_subarray_len_at_least(4, &[1, 4, 4]), 1);\n"
            "    assert_eq!(min_subarray_len_at_least(11, &[1, 1, 1, 1]), 0);\n"
            "    assert_eq!(min_subarray_len_at_least(5, &[]), 0);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_interval_calendar_insert",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn insert_interval(intervals: &[(i32, i32)], new_iv: (i32, i32)) -> Vec<(i32, i32)>` "
            "given sorted non-overlapping inclusive intervals `intervals`, inserting `new_iv` and merging any overlaps."
        ),
        reference_solution=(
            "pub fn insert_interval(intervals: &[(i32, i32)], new_iv: (i32, i32)) -> Vec<(i32, i32)> {\n"
            "    let mut out = Vec::with_capacity(intervals.len() + 1);\n"
            "    let (mut ns, mut ne) = new_iv;\n"
            "    let mut inserted = false;\n"
            "    for &(s, e) in intervals {\n"
            "        if e < ns {\n"
            "            out.push((s, e));\n"
            "        } else if s > ne {\n"
            "            if !inserted {\n"
            "                out.push((ns, ne));\n"
            "                inserted = true;\n"
            "            }\n"
            "            out.push((s, e));\n"
            "        } else {\n"
            "            ns = ns.min(s);\n"
            "            ne = ne.max(e);\n"
            "        }\n"
            "    }\n"
            "    if !inserted {\n"
            "        out.push((ns, ne));\n"
            "    }\n"
            "    out\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert_eq!(insert_interval(&[(1, 3), (6, 9)], (2, 5)), vec![(1, 5), (6, 9)]);\n"
            "    assert_eq!(insert_interval(&[(1, 2), (3, 5), (6, 7), (8, 10), (12, 16)], (4, 8)), vec![(1, 2), (3, 10), (12, 16)]);\n"
            "    assert_eq!(insert_interval(&[], (5, 7)), vec![(5, 7)]);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_weighted_union_find",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub struct SizedDsu` with `new(n: usize) -> Self`, `find(&mut self, x: usize) -> usize`, "
            "`union(&mut self, a: usize, b: usize) -> bool` (returns true if merged), and "
            "`component_size(&mut self, x: usize) -> usize` (returns the size of `x`'s connected component)."
        ),
        reference_solution=(
            "pub struct SizedDsu {\n"
            "    parent: Vec<usize>,\n"
            "    size: Vec<usize>,\n"
            "}\n\n"
            "impl SizedDsu {\n"
            "    pub fn new(n: usize) -> Self {\n"
            "        Self {\n"
            "            parent: (0..n).collect(),\n"
            "            size: vec![1; n],\n"
            "        }\n"
            "    }\n\n"
            "    pub fn find(&mut self, mut x: usize) -> usize {\n"
            "        while self.parent[x] != x {\n"
            "            self.parent[x] = self.parent[self.parent[x]];\n"
            "            x = self.parent[x];\n"
            "        }\n"
            "        x\n"
            "    }\n\n"
            "    pub fn union(&mut self, a: usize, b: usize) -> bool {\n"
            "        let mut ra = self.find(a);\n"
            "        let mut rb = self.find(b);\n"
            "        if ra == rb {\n"
            "            return false;\n"
            "        }\n"
            "        if self.size[ra] < self.size[rb] {\n"
            "            std::mem::swap(&mut ra, &mut rb);\n"
            "        }\n"
            "        self.parent[rb] = ra;\n"
            "        self.size[ra] += self.size[rb];\n"
            "        true\n"
            "    }\n\n"
            "    pub fn component_size(&mut self, x: usize) -> usize {\n"
            "        let r = self.find(x);\n"
            "        self.size[r]\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut dsu = SizedDsu::new(5);\n"
            "    assert!(dsu.union(0, 1));\n"
            "    assert!(dsu.union(1, 2));\n"
            "    assert!(!dsu.union(0, 2));\n"
            "    assert_eq!(dsu.component_size(0), 3);\n"
            "    assert_eq!(dsu.component_size(3), 1);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_kahn_cycle_detect",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn has_directed_cycle(n: usize, edges: &[(usize, usize)]) -> bool` using Kahn's "
            "indegree algorithm to return `true` iff the directed graph on nodes `0..n` contains at least one cycle."
        ),
        reference_solution=(
            "use std::collections::VecDeque;\n\n"
            "pub fn has_directed_cycle(n: usize, edges: &[(usize, usize)]) -> bool {\n"
            "    let mut adj = vec![Vec::new(); n];\n"
            "    let mut indeg = vec![0usize; n];\n"
            "    for &(u, v) in edges {\n"
            "        adj[u].push(v);\n"
            "        indeg[v] += 1;\n"
            "    }\n"
            "    let mut q: VecDeque<usize> = indeg\n"
            "        .iter()\n"
            "        .enumerate()\n"
            "        .filter_map(|(i, &d)| (d == 0).then_some(i))\n"
            "        .collect();\n"
            "    let mut visited = 0usize;\n"
            "    while let Some(u) = q.pop_front() {\n"
            "        visited += 1;\n"
            "        for &v in &adj[u] {\n"
            "            indeg[v] -= 1;\n"
            "            if indeg[v] == 0 {\n"
            "                q.push_back(v);\n"
            "            }\n"
            "        }\n"
            "    }\n"
            "    visited != n\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert!(!has_directed_cycle(4, &[(0, 1), (1, 2), (0, 3), (3, 2)]));\n"
            "    assert!(has_directed_cycle(3, &[(0, 1), (1, 2), (2, 0)]));\n"
            "    assert!(has_directed_cycle(2, &[(1, 1)]));\n"
            "    assert!(!has_directed_cycle(0, &[]));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_split_mut_rotate_blocks",
        category="ownership",
        difficulty="easy",
        prompt=(
            "Implement `pub fn swap_prefix_suffix<T>(slice: &mut [T], k: usize)` that swaps the first `k` "
            "elements with the last `k` elements in-place using `split_at_mut` (no-op if `k == 0` or `2 * k > slice.len()`)."
        ),
        reference_solution=(
            "pub fn swap_prefix_suffix<T>(slice: &mut [T], k: usize) {\n"
            "    let len = slice.len();\n"
            "    if k == 0 || k * 2 > len {\n"
            "        return;\n"
            "    }\n"
            "    let (left, rest) = slice.split_at_mut(k);\n"
            "    let (_, right) = rest.split_at_mut(rest.len() - k);\n"
            "    left.swap_with_slice(right);\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut a = [1, 2, 3, 4, 5];\n"
            "    swap_prefix_suffix(&mut a, 2);\n"
            "    assert_eq!(a, [4, 5, 3, 1, 2]);\n"
            "    let mut b = [1, 2, 3];\n"
            "    swap_prefix_suffix(&mut b, 2);\n"
            "    assert_eq!(b, [1, 2, 3]);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_fixed_deque_circular",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement `pub struct BoundedQueue<T>` backed by `Vec<Option<T>>` with `new(cap: usize) -> Self`, "
            "`push_overwrite(&mut self, val: T) -> Option<T>` (if full and `cap > 0`, evicts and returns oldest item; "
            "if `cap == 0`, returns `Some(val)`), `pop(&mut self) -> Option<T>`, and `len(&self) -> usize`."
        ),
        reference_solution=(
            "pub struct BoundedQueue<T> {\n"
            "    buf: Vec<Option<T>>,\n"
            "    head: usize,\n"
            "    len: usize,\n"
            "}\n\n"
            "impl<T> BoundedQueue<T> {\n"
            "    pub fn new(cap: usize) -> Self {\n"
            "        let mut buf = Vec::with_capacity(cap);\n"
            "        buf.resize_with(cap, || None);\n"
            "        Self { buf, head: 0, len: 0 }\n"
            "    }\n\n"
            "    pub fn len(&self) -> usize {\n"
            "        self.len\n"
            "    }\n\n"
            "    pub fn is_empty(&self) -> bool {\n"
            "        self.len == 0\n"
            "    }\n\n"
            "    pub fn push_overwrite(&mut self, val: T) -> Option<T> {\n"
            "        let cap = self.buf.len();\n"
            "        if cap == 0 {\n"
            "            return Some(val);\n"
            "        }\n"
            "        if self.len == cap {\n"
            "            let evicted = self.buf[self.head].replace(val);\n"
            "            self.head = (self.head + 1) % cap;\n"
            "            evicted\n"
            "        } else {\n"
            "            let idx = (self.head + self.len) % cap;\n"
            "            self.buf[idx] = Some(val);\n"
            "            self.len += 1;\n"
            "            None\n"
            "        }\n"
            "    }\n\n"
            "    pub fn pop(&mut self) -> Option<T> {\n"
            "        if self.len == 0 {\n"
            "            return None;\n"
            "        }\n"
            "        let item = self.buf[self.head].take();\n"
            "        self.head = (self.head + 1) % self.buf.len();\n"
            "        self.len -= 1;\n"
            "        item\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut q = BoundedQueue::new(2);\n"
            "    assert_eq!(q.push_overwrite(\"a\"), None);\n"
            "    assert_eq!(q.push_overwrite(\"b\"), None);\n"
            "    assert_eq!(q.push_overwrite(\"c\"), Some(\"a\"));\n"
            "    assert_eq!(q.len(), 2);\n"
            "    assert_eq!(q.pop(), Some(\"b\"));\n"
            "    assert_eq!(q.pop(), Some(\"c\"));\n"
            "    assert_eq!(q.pop(), None);\n"
            "    let mut z = BoundedQueue::new(0);\n"
            "    assert_eq!(z.push_overwrite(9), Some(9));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_scoped_parallel_word_counts",
        category="concurrency",
        difficulty="medium",
        prompt=(
            "Implement `pub fn parallel_count_matching(lines: &[&str], needle: &str, workers: usize) -> usize` "
            "using `std::thread::scope` (zero `unsafe`) to count how many lines contain `needle` across up to "
            "`workers.max(1)` threads."
        ),
        reference_solution=(
            "pub fn parallel_count_matching(lines: &[&str], needle: &str, workers: usize) -> usize {\n"
            "    if lines.is_empty() {\n"
            "        return 0;\n"
            "    }\n"
            "    let chunk_size = lines.len().div_ceil(workers.max(1));\n"
            "    std::thread::scope(|s| {\n"
            "        let handles: Vec<_> = lines\n"
            "            .chunks(chunk_size)\n"
            "            .map(|chunk| {\n"
            "                s.spawn(move || chunk.iter().filter(|&&ln| ln.contains(needle)).count())\n"
            "            })\n"
            "            .collect();\n"
            "        handles.into_iter().map(|h| h.join().unwrap_or(0)).sum()\n"
            "    })\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let lines = [\"rust safety\", \"borrow checker\", \"rust clippy\", \"tokio\", \"rust 2021\"];\n"
            "    assert_eq!(parallel_count_matching(&lines, \"rust\", 3), 3);\n"
            "    assert_eq!(parallel_count_matching(&lines, \"zig\", 2), 0);\n"
            "    assert_eq!(parallel_count_matching(&[], \"rust\", 4), 0);\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_trie_wildcard_match",
        category="systems",
        difficulty="hard",
        prompt=(
            "Implement `pub struct WildcardDict` (lowercase ASCII a-z) with `new()`, `insert(&mut self, word: &str)`, "
            "and `matches(&self, pattern: &str) -> bool` where `'.'` matches any single character."
        ),
        reference_solution=(
            "use std::collections::BTreeMap;\n\n"
            "#[derive(Default)]\n"
            "struct WNode {\n"
            "    children: BTreeMap<char, WNode>,\n"
            "    terminal: bool,\n"
            "}\n\n"
            "#[derive(Default)]\n"
            "pub struct WildcardDict {\n"
            "    root: WNode,\n"
            "}\n\n"
            "impl WildcardDict {\n"
            "    pub fn new() -> Self {\n"
            "        Self::default()\n"
            "    }\n\n"
            "    pub fn insert(&mut self, word: &str) {\n"
            "        let mut cur = &mut self.root;\n"
            "        for ch in word.chars() {\n"
            "            cur = cur.children.entry(ch).or_default();\n"
            "        }\n"
            "        cur.terminal = true;\n"
            "    }\n\n"
            "    fn dfs(node: &WNode, chars: &[char]) -> bool {\n"
            "        let Some((&first, rest)) = chars.split_first() else {\n"
            "            return node.terminal;\n"
            "        };\n"
            "        if first == '.' {\n"
            "            node.children.values().any(|child| Self::dfs(child, rest))\n"
            "        } else {\n"
            "            node.children.get(&first).is_some_and(|child| Self::dfs(child, rest))\n"
            "        }\n"
            "    }\n\n"
            "    pub fn matches(&self, pattern: &str) -> bool {\n"
            "        let chars: Vec<char> = pattern.chars().collect();\n"
            "        Self::dfs(&self.root, &chars)\n"
            "    }\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let mut d = WildcardDict::new();\n"
            "    d.insert(\"bad\");\n"
            "    d.insert(\"dad\");\n"
            "    d.insert(\"mad\");\n"
            "    assert!(!d.matches(\"pad\"));\n"
            "    assert!(d.matches(\"bad\"));\n"
            "    assert!(d.matches(\".ad\"));\n"
            "    assert!(d.matches(\"b..\"));\n"
            "    assert!(!d.matches(\"b.\"));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_balanced_bracket_pairs",
        category="algorithms",
        difficulty="easy",
        prompt=(
            "Implement `pub fn is_balanced_brackets(s: &str) -> bool` checking matching `()`, `[]`, `{}` "
            "while ignoring all non-bracket characters."
        ),
        reference_solution=(
            "pub fn is_balanced_brackets(s: &str) -> bool {\n"
            "    let mut stack = Vec::new();\n"
            "    for ch in s.chars() {\n"
            "        match ch {\n"
            "            '(' => stack.push(')'),\n"
            "            '[' => stack.push(']'),\n"
            "            '{' => stack.push('}'),\n"
            "            ')' | ']' | '}' if stack.pop() != Some(ch) => return false,\n"
            "            _ => {}\n"
            "        }\n"
            "    }\n"
            "    stack.is_empty()\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    assert!(is_balanced_brackets(\"fn f(a: [i32; 2]) { a[0] }\"));\n"
            "    assert!(!is_balanced_brackets(\"([)]\"));\n"
            "    assert!(!is_balanced_brackets(\"(((\"));\n"
            "    assert!(is_balanced_brackets(\"\"));\n"
            "}"
        ),
    ),
    RustSystemsTask(
        task_id="train_sys_btree_topk_scores",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn top_k_students(scores: &[(&str, i32)], k: usize) -> Vec<String>` aggregating "
            "total scores per student name and returning the top `k` names ordered by descending total score, "
            "breaking ties lexicographically ascending by name."
        ),
        reference_solution=(
            "use std::collections::BTreeMap;\n\n"
            "pub fn top_k_students(scores: &[(&str, i32)], k: usize) -> Vec<String> {\n"
            "    let mut totals: BTreeMap<&str, i64> = BTreeMap::new();\n"
            "    for &(name, pts) in scores {\n"
            "        *totals.entry(name).or_insert(0) += i64::from(pts);\n"
            "    }\n"
            "    let mut ranked: Vec<(&str, i64)> = totals.into_iter().collect();\n"
            "    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));\n"
            "    ranked.into_iter().take(k).map(|(name, _)| name.to_string()).collect()\n"
            "}"
        ),
        test_harness=(
            "fn main() {\n"
            "    let data = [(\"bob\", 10), (\"alice\", 15), (\"bob\", 5), (\"cara\", 15)];\n"
            "    assert_eq!(top_k_students(&data, 2), vec![\"alice\", \"bob\"]);\n"
            "    assert_eq!(top_k_students(&data, 5), vec![\"alice\", \"bob\", \"cara\"]);\n"
            "    assert_eq!(top_k_students(&data, 0), Vec::<String>::new());\n"
            "}"
        ),
    ),
)
