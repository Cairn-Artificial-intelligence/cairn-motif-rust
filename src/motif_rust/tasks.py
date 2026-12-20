"""Cairn Systems & Borrow-Checker Rust Benchmark Suite (20 idiomatic tasks).

Targets the exact domains where 2B-4B models fail in real Rust engineering:
- Explicit lifetimes (`'a`), `Cow<'a, str>`, and zero-copy slice borrowing
- Split mutable borrows (`split_at_mut` / slice partition) without `unsafe`
- Custom `Error` enums, `Display`, `From`, and `?` propagation
- Generic traits, iterator adapters, and `Ord`/`Eq` tie-breaking
- Safe concurrency (`std::thread::scope` / `Arc<Mutex<...>>`)
- Systems data structures (RingBuffer, Trie, LRU, DSU, Interval Merge, Topological Sort)

Every task includes a clean `clippy -D warnings` reference solution and hidden stress tests.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RustSystemsTask:
    task_id: str
    category: str  # lifetimes | ownership | traits | error_handling | concurrency | algorithms | systems
    difficulty: str  # easy | medium | hard
    prompt: str
    test_harness: str
    reference_solution: str

    def format_user_prompt(self) -> str:
        return (
            "Write idiomatic, safe, warning-free Rust 2021 code (no `unsafe`, no external crates, "
            "std library only) solving the specification below.\n"
            "Do NOT include `fn main()`. Return your solution inside a single ```rust code block.\n\n"
            f"{self.prompt}"
        )


RUST_SYSTEMS_TASKS: tuple[RustSystemsTask, ...] = (
    RustSystemsTask(
        task_id="rs_lifetime_longest_word",
        category="lifetimes",
        difficulty="easy",
        prompt=(
            "Implement `pub fn longest_word<'a>(a: &'a str, b: &'a str) -> Option<&'a str>`.\n"
            "Return the longest whitespace-separated word across both `a` and `b` measured by "
            "Unicode scalar count (`chars().count()`). On ties, prefer the word that appears earlier "
            "(scanning `a` first, then `b`). Return `None` if neither string has any words."
        ),
        reference_solution="""pub fn longest_word<'a>(a: &'a str, b: &'a str) -> Option<&'a str> {
    let mut best: Option<(&'a str, usize)> = None;
    for word in a.split_whitespace().chain(b.split_whitespace()) {
        let len = word.chars().count();
        if best.is_none_or(|(_, best_len)| len > best_len) {
            best = Some((word, len));
        }
    }
    best.map(|(w, _)| w)
}""",
        test_harness="""fn main() {
    assert_eq!(longest_word("   ", "\\t\\n"), None);
    assert_eq!(longest_word("rust borrow checker", "safe fast"), Some("checker"));
    assert_eq!(longest_word("alpha beta", "gamma delta"), Some("alpha"));
    assert_eq!(longest_word("hi", "привет мир"), Some("привет"));
    let s1 = String::from("short tiny");
    let s2 = String::from("zero_copy_lifetime ok");
    let res = longest_word(&s1, &s2);
    assert_eq!(res, Some("zero_copy_lifetime"));
}""",
    ),
    RustSystemsTask(
        task_id="rs_cow_normalize_spaces",
        category="lifetimes",
        difficulty="easy",
        prompt=(
            "Implement `pub fn normalize_spaces(input: &str) -> std::borrow::Cow<'_, str>`.\n"
            "Collapse runs of ASCII whitespace (`' '`, `'\\t'`, `'\\n'`, `'\\r'`) into a single `' '` "
            "and trim leading/trailing ASCII whitespace. Crucially, if `input` is already normalized, "
            "return `Cow::Borrowed(input)` without allocating; otherwise return `Cow::Owned(...)`."
        ),
        reference_solution="""use std::borrow::Cow;

pub fn normalize_spaces(input: &str) -> Cow<'_, str> {
    let bytes = input.as_bytes();
    let mut needs_alloc = false;
    if !bytes.is_empty() && (bytes[0].is_ascii_whitespace() || bytes[bytes.len() - 1].is_ascii_whitespace()) {
        needs_alloc = true;
    } else {
        let mut prev_space = false;
        for &b in bytes {
            if b.is_ascii_whitespace() {
                if b != b' ' || prev_space {
                    needs_alloc = true;
                    break;
                }
                prev_space = true;
            } else {
                prev_space = false;
            }
        }
    }
    if !needs_alloc {
        return Cow::Borrowed(input);
    }
    let mut out = String::with_capacity(input.len());
    for (i, part) in input.split_ascii_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(part);
    }
    Cow::Owned(out)
}""",
        test_harness=r"""fn main() {
    use std::borrow::Cow;
    assert!(matches!(normalize_spaces(""), Cow::Borrowed("")));
    assert!(matches!(normalize_spaces("hello world"), Cow::Borrowed("hello world")));
    assert_eq!(normalize_spaces("  hello\t\nworld  "), Cow::<str>::Owned("hello world".into()));
    assert_eq!(normalize_spaces("a  b   c"), Cow::<str>::Owned("a b c".into()));
    assert_eq!(normalize_spaces("   \t  "), Cow::<str>::Owned(String::new()));
    assert!(matches!(normalize_spaces("single"), Cow::Borrowed("single")));
}""",
    ),
    RustSystemsTask(
        task_id="rs_split_mut_swap_halves",
        category="ownership",
        difficulty="easy",
        prompt=(
            "Implement `pub fn swap_halves<T>(slice: &mut [T])`.\n"
            "Swap element `i` with element `mid + i` for `i in 0..len/2`, where `mid = len - len/2` "
            "(leaving the middle element untouched if `len` is odd). Must work for non-`Copy`, "
            "non-`Clone` types `T` using safe Rust borrowing."
        ),
        reference_solution="""pub fn swap_halves<T>(slice: &mut [T]) {
    let half = slice.len() / 2;
    let mid = slice.len() - half;
    let (left, right) = slice.split_at_mut(mid);
    for (a, b) in left.iter_mut().zip(right.iter_mut()) {
        std::mem::swap(a, b);
    }
}""",
        test_harness="""#[derive(Debug, PartialEq, Eq)]
struct NoClone(i32);

fn main() {
    let mut empty: Vec<NoClone> = vec![];
    swap_halves(&mut empty);
    assert!(empty.is_empty());

    let mut even: Vec<NoClone> = (1..=4).map(NoClone).collect();
    swap_halves(&mut even);
    assert_eq!(even, vec![NoClone(3), NoClone(4), NoClone(1), NoClone(2)]);

    let mut odd: Vec<NoClone> = (1..=5).map(NoClone).collect();
    swap_halves(&mut odd);
    assert_eq!(odd, vec![NoClone(4), NoClone(5), NoClone(3), NoClone(1), NoClone(2)]);

    let mut single = vec![NoClone(42)];
    swap_halves(&mut single);
    assert_eq!(single, vec![NoClone(42)]);
}""",
    ),
    RustSystemsTask(
        task_id="rs_error_kv_parser",
        category="error_handling",
        difficulty="medium",
        prompt=(
            "Define `#[derive(Debug, PartialEq, Eq)] pub enum ParseKvError { MissingEquals(usize), EmptyKey(usize), InvalidInt { line: usize, value: String } }` "
            "implementing `std::fmt::Display` and `std::error::Error`.\n"
            "Implement `pub fn parse_kv_ints(input: &str) -> Result<std::collections::BTreeMap<String, i64>, ParseKvError>`.\n"
            "Ignore empty lines and lines whose trimmed text starts with `'#'`. Line numbers are 1-based. "
            "Split each data line on the first `'='`; trim key and value. Return `MissingEquals(line)` if no `'='`, "
            "`EmptyKey(line)` if key is empty, or `InvalidInt { line, value }` if value fails `i64` parsing. "
            "Duplicate keys overwrite previous values."
        ),
        reference_solution="""use std::collections::BTreeMap;
use std::fmt;

#[derive(Debug, PartialEq, Eq)]
pub enum ParseKvError {
    MissingEquals(usize),
    EmptyKey(usize),
    InvalidInt { line: usize, value: String },
}

impl fmt::Display for ParseKvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingEquals(line) => write!(f, "line {line}: missing '='"),
            Self::EmptyKey(line) => write!(f, "line {line}: empty key"),
            Self::InvalidInt { line, value } => write!(f, "line {line}: invalid integer '{value}'"),
        }
    }
}

impl std::error::Error for ParseKvError {}

pub fn parse_kv_ints(input: &str) -> Result<BTreeMap<String, i64>, ParseKvError> {
    let mut map = BTreeMap::new();
    for (idx, raw) in input.lines().enumerate() {
        let line = idx + 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            return Err(ParseKvError::MissingEquals(line));
        };
        let key = k.trim();
        if key.is_empty() {
            return Err(ParseKvError::EmptyKey(line));
        }
        let val_str = v.trim();
        let val = val_str.parse::<i64>().map_err(|_| ParseKvError::InvalidInt {
            line,
            value: val_str.to_string(),
        })?;
        map.insert(key.to_string(), val);
    }
    Ok(map)
}""",
        test_harness="""fn main() {
    let cfg = "# comment\\n\\n port = 8080 \\nworkers = 4\\nport = 9090\\n";
    let parsed = parse_kv_ints(cfg).unwrap();
    assert_eq!(parsed.get("port"), Some(&9090));
    assert_eq!(parsed.get("workers"), Some(&4));

    assert_eq!(parse_kv_ints("a=1\\nbadline"), Err(ParseKvError::MissingEquals(2)));
    assert_eq!(parse_kv_ints("  = 5"), Err(ParseKvError::EmptyKey(1)));
    assert_eq!(
        parse_kv_ints("ok=1\\nnum = nope"),
        Err(ParseKvError::InvalidInt { line: 2, value: "nope".into() })
    );
    let err: Box<dyn std::error::Error> = Box::new(ParseKvError::EmptyKey(3));
    assert!(!err.to_string().is_empty());
}""",
    ),
    RustSystemsTask(
        task_id="rs_ring_buffer",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement a fixed-capacity generic ring buffer `pub struct RingBuffer<T>` with:\n"
            "- `pub fn new(capacity: usize) -> Self` (capacity 0 is valid and drops all pushes)\n"
            "- `pub fn len(&self) -> usize` and `pub fn is_empty(&self) -> bool`\n"
            "- `pub fn push(&mut self, value: T) -> Option<T>` — inserts at back; if full (and cap > 0), "
            "evicts and returns the oldest item; if cap == 0, returns `Some(value)`.\n"
            "- `pub fn pop(&mut self) -> Option<T>` — removes and returns oldest item.\n"
            "- `pub fn to_vec_cloned(&self) -> Vec<T> where T: Clone` — oldest to newest.\n"
            "Must work for non-`Copy`, non-`Default` types `T`."
        ),
        reference_solution="""use std::collections::VecDeque;

pub struct RingBuffer<T> {
    cap: usize,
    buf: VecDeque<T>,
}

impl<T> RingBuffer<T> {
    pub fn new(capacity: usize) -> Self {
        Self {
            cap: capacity,
            buf: VecDeque::with_capacity(capacity),
        }
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn push(&mut self, value: T) -> Option<T> {
        if self.cap == 0 {
            return Some(value);
        }
        let evicted = if self.buf.len() == self.cap {
            self.buf.pop_front()
        } else {
            None
        };
        self.buf.push_back(value);
        evicted
    }

    pub fn pop(&mut self) -> Option<T> {
        self.buf.pop_front()
    }

    pub fn to_vec_cloned(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.buf.iter().cloned().collect()
    }
}""",
        test_harness="""#[derive(Debug, PartialEq, Eq, Clone)]
struct Item(String);

fn main() {
    let mut zero = RingBuffer::new(0);
    assert_eq!(zero.push(Item("x".into())), Some(Item("x".into())));
    assert!(zero.is_empty());

    let mut rb = RingBuffer::new(3);
    assert_eq!(rb.push(Item("a".into())), None);
    assert_eq!(rb.push(Item("b".into())), None);
    assert_eq!(rb.push(Item("c".into())), None);
    assert_eq!(rb.push(Item("d".into())), Some(Item("a".into())));
    assert_eq!(rb.len(), 3);
    assert_eq!(rb.to_vec_cloned(), vec![Item("b".into()), Item("c".into()), Item("d".into())]);
    assert_eq!(rb.pop(), Some(Item("b".into())));
    assert_eq!(rb.pop(), Some(Item("c".into())));
    assert_eq!(rb.pop(), Some(Item("d".into())));
    assert_eq!(rb.pop(), None);
}""",
    ),
    RustSystemsTask(
        task_id="rs_trait_window_stats",
        category="traits",
        difficulty="medium",
        prompt=(
            "Implement a custom iterator adapter `pub struct RunningMean<I>` created by:\n"
            "`pub fn running_mean<I>(iter: I, window: usize) -> RunningMean<I> where I: Iterator<Item = f64>`.\n"
            "For each element yielded by `iter`, `RunningMean` yields the arithmetic mean of the last "
            "`min(seen_so_far, window)` elements. If `window == 0`, yield nothing (`None` immediately). "
            "Must run in O(1) per step using a sliding sum (not O(window) rescanning)."
        ),
        reference_solution="""use std::collections::VecDeque;

pub struct RunningMean<I> {
    iter: I,
    window: usize,
    buf: VecDeque<f64>,
    sum: f64,
}

pub fn running_mean<I>(iter: I, window: usize) -> RunningMean<I>
where
    I: Iterator<Item = f64>,
{
    RunningMean {
        iter,
        window,
        buf: VecDeque::with_capacity(window),
        sum: 0.0,
    }
}

impl<I> Iterator for RunningMean<I>
where
    I: Iterator<Item = f64>,
{
    type Item = f64;

    fn next(&mut self) -> Option<Self::Item> {
        if self.window == 0 {
            return None;
        }
        let val = self.iter.next()?;
        if self.buf.len() == self.window {
            if let Some(old) = self.buf.pop_front() {
                self.sum -= old;
            }
        }
        self.buf.push_back(val);
        self.sum += val;
        Some(self.sum / self.buf.len() as f64)
    }
}""",
        test_harness="""fn main() {
    let empty: Vec<f64> = running_mean([1.0, 2.0, 3.0].into_iter(), 0).collect();
    assert!(empty.is_empty());

    let out: Vec<f64> = running_mean([2.0, 4.0, 6.0, 8.0, 10.0].into_iter(), 3).collect();
    let expected = [2.0, 3.0, 4.0, 6.0, 8.0];
    assert_eq!(out.len(), expected.len());
    for (a, b) in out.iter().zip(expected.iter()) {
        assert!((a - b).abs() < 1e-9, "got {a}, expected {b}");
    }

    // Stress O(1) performance on 100k items with window=5000
    let big: Vec<f64> = running_mean((0..100_000).map(|_| 5.0), 5000).collect();
    assert_eq!(big.len(), 100_000);
    assert!((big[99_999] - 5.0).abs() < 1e-6);
}""",
    ),
    RustSystemsTask(
        task_id="rs_lifetime_csv_zero_copy",
        category="lifetimes",
        difficulty="medium",
        prompt=(
            "Implement `pub fn split_csv_line(line: &str) -> Result<Vec<std::borrow::Cow<'_, str>>, &'static str>`.\n"
            "Parse a single RFC-4180 CSV line with comma delimiter `','` and double-quote `'\"'` escaping:\n"
            "- Unquoted fields are returned as `Cow::Borrowed` slices (no allocation).\n"
            "- Quoted fields with NO escaped quotes (`\"\"`) are also returned as `Cow::Borrowed` slices.\n"
            "- Quoted fields containing `\"\"` unescape `\"\"` -> `\"` as `Cow::Owned`.\n"
            "- Return `Err(...)` if a quoted field is unclosed or has trailing characters after the closing quote."
        ),
        reference_solution="""use std::borrow::Cow;

pub fn split_csv_line(line: &str) -> Result<Vec<Cow<'_, str>>, &'static str> {
    if line.is_empty() {
        return Ok(Vec::new());
    }
    let bytes = line.as_bytes();
    let mut fields = Vec::new();
    let mut i = 0;
    loop {
        if i < bytes.len() && bytes[i] == b'"' {
            i += 1;
            let start = i;
            let mut has_escape = false;
            let mut closed = false;
            let mut owned = String::new();
            while i < bytes.len() {
                if bytes[i] == b'"' {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                        if !has_escape {
                            has_escape = true;
                            owned.push_str(&line[start..i]);
                        }
                        owned.push('"');
                        i += 2;
                        continue;
                    }
                    if has_escape {
                        fields.push(Cow::Owned(owned));
                    } else {
                        fields.push(Cow::Borrowed(&line[start..i]));
                    }
                    i += 1;
                    closed = true;
                    break;
                }
                if has_escape {
                    let ch = line[i..].chars().next().ok_or("utf8 error")?;
                    owned.push(ch);
                    i += ch.len_utf8();
                } else {
                    i += 1;
                }
            }
            if !closed {
                return Err("unclosed quote");
            }
            if i == bytes.len() {
                break;
            }
            if bytes[i] != b',' {
                return Err("trailing characters after closing quote");
            }
            i += 1;
            if i == bytes.len() {
                fields.push(Cow::Borrowed(""));
                break;
            }
        } else {
            let start = i;
            while i < bytes.len() && bytes[i] != b',' {
                if bytes[i] == b'"' {
                    return Err("quote inside unquoted field");
                }
                i += 1;
            }
            fields.push(Cow::Borrowed(&line[start..i]));
            if i == bytes.len() {
                break;
            }
            i += 1;
            if i == bytes.len() {
                fields.push(Cow::Borrowed(""));
                break;
            }
        }
    }
    Ok(fields)
}""",
        test_harness=r"""fn main() {
    use std::borrow::Cow;
    let f = split_csv_line("a,b,c").unwrap();
    assert!(matches!(&f[0], Cow::Borrowed("a")));
    assert_eq!(f, vec!["a", "b", "c"]);

    let q = split_csv_line("\"hello, world\",plain,\"say \"\"hi\"\"\"").unwrap();
    assert!(matches!(&q[0], Cow::Borrowed("hello, world")));
    assert!(matches!(&q[1], Cow::Borrowed("plain")));
    assert!(matches!(&q[2], Cow::Owned(s) if s == "say \"hi\""));

    let trailing = split_csv_line("x,").unwrap();
    assert_eq!(trailing, vec!["x", ""]);

    assert!(split_csv_line("\"unclosed").is_err());
    assert!(split_csv_line("\"abc\"def,1").is_err());
}""",
    ),
    RustSystemsTask(
        task_id="rs_concurrency_parallel_freq",
        category="concurrency",
        difficulty="medium",
        prompt=(
            "Implement `pub fn parallel_word_freq(chunks: &[&str]) -> std::collections::HashMap<String, usize>`.\n"
            "Process all slices in `chunks` concurrently using `std::thread::scope` (no `'static` cloning of "
            "input slices required), counting lowercase ASCII-trimmed alphanumeric words (`split_whitespace()`, "
            "converted with `to_ascii_lowercase()`). Return the merged frequency map."
        ),
        reference_solution="""use std::collections::HashMap;
use std::thread;

pub fn parallel_word_freq(chunks: &[&str]) -> HashMap<String, usize> {
    let locals: Vec<HashMap<String, usize>> = thread::scope(|s| {
        let handles: Vec<_> = chunks
            .iter()
            .map(|&chunk| {
                s.spawn(move || {
                    let mut map = HashMap::new();
                    for w in chunk.split_whitespace() {
                        *map.entry(w.to_ascii_lowercase()).or_insert(0) += 1;
                    }
                    map
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut total = HashMap::new();
    for map in locals {
        for (k, v) in map {
            *total.entry(k).or_insert(0) += v;
        }
    }
    total
}""",
        test_harness="""fn main() {
    let s1 = String::from("Rust rust Safe fast");
    let s2 = String::from("FAST borrow Rust");
    let s3 = String::from("   ");
    let chunks = [s1.as_str(), s2.as_str(), s3.as_str()];
    let freq = parallel_word_freq(&chunks);
    assert_eq!(freq.get("rust"), Some(&3));
    assert_eq!(freq.get("fast"), Some(&2));
    assert_eq!(freq.get("safe"), Some(&1));
    assert_eq!(freq.get("borrow"), Some(&1));
    assert_eq!(freq.len(), 4);
    assert!(parallel_word_freq(&[]).is_empty());
}""",
    ),
    RustSystemsTask(
        task_id="rs_merge_intervals",
        category="algorithms",
        difficulty="easy",
        prompt=(
            "Implement `pub fn merge_intervals(mut intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)>`.\n"
            "Normalize any inverted pair `(a, b)` where `a > b` to `(b, a)`, then merge all overlapping "
            "or touching closed intervals (`next.0 <= cur.1`), returning the result sorted by start."
        ),
        reference_solution="""pub fn merge_intervals(mut intervals: Vec<(i64, i64)>) -> Vec<(i64, i64)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    for (a, b) in &mut intervals {
        if *a > *b {
            std::mem::swap(a, b);
        }
    }
    intervals.sort_unstable();
    let mut merged: Vec<(i64, i64)> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                if end > last.1 {
                    last.1 = end;
                }
                continue;
            }
        }
        merged.push((start, end));
    }
    merged
}""",
        test_harness="""fn main() {
    assert_eq!(merge_intervals(vec![]), vec![]);
    assert_eq!(merge_intervals(vec![(5, 1), (6, 8), (5, 6)]), vec![(1, 8)]);
    assert_eq!(merge_intervals(vec![(10, 12), (1, 3), (2, 4), (15, 13)]), vec![(1, 4), (10, 12), (13, 15)]);
    assert_eq!(merge_intervals(vec![(-10, -5), (-5, 0), (1, 2)]), vec![(-10, 0), (1, 2)]);
}""",
    ),
    RustSystemsTask(
        task_id="rs_top_k_frequent_lex",
        category="algorithms",
        difficulty="easy",
        prompt=(
            "Implement `pub fn top_k_frequent(words: &[&str], k: usize) -> Vec<String>`.\n"
            "Return the `k` most frequent words sorted by frequency descending, breaking ties "
            "lexicographically ascending. If `k == 0`, return an empty vector; if `k` exceeds unique words, "
            "return all unique words."
        ),
        reference_solution="""use std::collections::HashMap;

pub fn top_k_frequent(words: &[&str], k: usize) -> Vec<String> {
    if k == 0 || words.is_empty() {
        return Vec::new();
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for &w in words {
        *counts.entry(w).or_insert(0) += 1;
    }
    let mut items: Vec<(&str, usize)> = counts.into_iter().collect();
    items.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    items.into_iter().take(k).map(|(w, _)| w.to_string()).collect()
}""",
        test_harness="""fn main() {
    assert_eq!(top_k_frequent(&["a", "b"], 0), Vec::<String>::new());
    assert_eq!(
        top_k_frequent(&["rust", "go", "rust", "zig", "go", "c"], 2),
        vec!["go", "rust"]
    );
    assert_eq!(
        top_k_frequent(&["delta", "beta", "alpha", "beta", "alpha", "alpha"], 5),
        vec!["alpha", "beta", "delta"]
    );
}""",
    ),
    RustSystemsTask(
        task_id="rs_rle_codec",
        category="algorithms",
        difficulty="easy",
        prompt=(
            "Implement `pub fn rle_encode(input: &[u8]) -> Vec<(u8, usize)>` and "
            "`pub fn rle_decode(runs: &[(u8, usize)]) -> Result<Vec<u8>, &'static str>`.\n"
            "`rle_encode` groups consecutive equal bytes into `(byte, count)` pairs. "
            "`rle_decode` rejects any run with `count == 0` or total decoded length exceeding `1_000_000` bytes."
        ),
        reference_solution="""pub fn rle_encode(input: &[u8]) -> Vec<(u8, usize)> {
    let mut out = Vec::new();
    for &b in input {
        if let Some((last_b, count)) = out.last_mut() {
            if *last_b == b {
                *count += 1;
                continue;
            }
        }
        out.push((b, 1));
    }
    out
}

pub fn rle_decode(runs: &[(u8, usize)]) -> Result<Vec<u8>, &'static str> {
    let mut total: usize = 0;
    for &(_, count) in runs {
        if count == 0 {
            return Err("zero-length run");
        }
        total = total.checked_add(count).ok_or("length overflow")?;
        if total > 1_000_000 {
            return Err("decoded output exceeds safety cap");
        }
    }
    let mut out = Vec::with_capacity(total);
    for &(b, count) in runs {
        out.resize(out.len() + count, b);
    }
    Ok(out)
}""",
        test_harness="""fn main() {
    assert_eq!(rle_encode(b""), vec![]);
    let enc = rle_encode(b"aaabbcdddda");
    assert_eq!(enc, vec![(b'a', 3), (b'b', 2), (b'c', 1), (b'd', 4), (b'a', 1)]);
    assert_eq!(rle_decode(&enc).unwrap(), b"aaabbcdddda");
    assert!(rle_decode(&[(b'a', 0)]).is_err());
    assert!(rle_decode(&[(b'a', 1_000_001)]).is_err());
    assert!(rle_decode(&[(b'a', usize::MAX), (b'b', 1)]).is_err());
}""",
    ),
    RustSystemsTask(
        task_id="rs_lru_cache",
        category="systems",
        difficulty="hard",
        prompt=(
            "Implement `pub struct LruCache<K, V>` with:\n"
            "- `pub fn new(capacity: usize) -> Self`\n"
            "- `pub fn get(&mut self, key: &K) -> Option<&V> where K: Eq + std::hash::Hash + Clone`\n"
            "- `pub fn put(&mut self, key: K, value: V) where K: Eq + std::hash::Hash + Clone`\n"
            "- `pub fn len(&self) -> usize` and `pub fn is_empty(&self) -> bool`\n"
            "Capacity 0 stores nothing. Updating an existing key refreshes its recency without growing size. "
            "Safe Rust only (no `unsafe` raw pointer linked lists — use index-based arena or similar O(1) structure)."
        ),
        reference_solution="""use std::collections::HashMap;
use std::hash::Hash;

struct Node<K, V> {
    key: K,
    val: V,
    prev: Option<usize>,
    next: Option<usize>,
}

pub struct LruCache<K, V> {
    cap: usize,
    map: HashMap<K, usize>,
    nodes: Vec<Option<Node<K, V>>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
}

impl<K, V> LruCache<K, V>
where
    K: Eq + Hash + Clone,
{
    pub fn new(capacity: usize) -> Self {
        Self {
            cap: capacity,
            map: HashMap::with_capacity(capacity),
            nodes: Vec::with_capacity(capacity),
            free: Vec::new(),
            head: None,
            tail: None,
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    fn detach(&mut self, idx: usize) {
        let (prev, next) = {
            let n = self.nodes[idx].as_ref().unwrap();
            (n.prev, n.next)
        };
        if let Some(p) = prev {
            self.nodes[p].as_mut().unwrap().next = next;
        } else {
            self.head = next;
        }
        if let Some(nx) = next {
            self.nodes[nx].as_mut().unwrap().prev = prev;
        } else {
            self.tail = prev;
        }
        let n = self.nodes[idx].as_mut().unwrap();
        n.prev = None;
        n.next = None;
    }

    fn push_front(&mut self, idx: usize) {
        let old_head = self.head;
        {
            let n = self.nodes[idx].as_mut().unwrap();
            n.prev = None;
            n.next = old_head;
        }
        if let Some(h) = old_head {
            self.nodes[h].as_mut().unwrap().prev = Some(idx);
        } else {
            self.tail = Some(idx);
        }
        self.head = Some(idx);
    }

    pub fn get(&mut self, key: &K) -> Option<&V> {
        let &idx = self.map.get(key)?;
        self.detach(idx);
        self.push_front(idx);
        self.nodes[idx].as_ref().map(|n| &n.val)
    }

    pub fn put(&mut self, key: K, value: V) {
        if self.cap == 0 {
            return;
        }
        if let Some(&idx) = self.map.get(&key) {
            self.nodes[idx].as_mut().unwrap().val = value;
            self.detach(idx);
            self.push_front(idx);
            return;
        }
        if self.map.len() == self.cap {
            if let Some(evict_idx) = self.tail {
                self.detach(evict_idx);
                if let Some(old) = self.nodes[evict_idx].take() {
                    self.map.remove(&old.key);
                }
                self.free.push(evict_idx);
            }
        }
        let node = Node {
            key: key.clone(),
            val: value,
            prev: None,
            next: None,
        };
        let idx = if let Some(slot) = self.free.pop() {
            self.nodes[slot] = Some(node);
            slot
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        };
        self.map.insert(key, idx);
        self.push_front(idx);
    }
}""",
        test_harness="""fn main() {
    let mut z = LruCache::new(0);
    z.put("a", 1);
    assert!(z.is_empty());
    assert_eq!(z.get(&"a"), None);

    let mut c = LruCache::new(2);
    c.put(1, "one");
    c.put(2, "two");
    assert_eq!(c.get(&1), Some(&"one"));
    c.put(3, "three"); // evicts 2
    assert_eq!(c.get(&2), None);
    assert_eq!(c.get(&3), Some(&"three"));
    c.put(1, "ONE"); // refresh 1
    c.put(4, "four"); // evicts 3
    assert_eq!(c.get(&3), None);
    assert_eq!(c.get(&1), Some(&"ONE"));
    assert_eq!(c.get(&4), Some(&"four"));
    assert_eq!(c.len(), 2);

    // Stress 20k operations (verifies O(1))
    let mut big = LruCache::new(256);
    for i in 0..20_000usize {
        big.put(i, i * 2);
        if i % 3 == 0 {
            let _ = big.get(&(i.saturating_sub(5)));
        }
    }
    assert_eq!(big.len(), 256);
}""",
    ),
    RustSystemsTask(
        task_id="rs_prefix_trie",
        category="systems",
        difficulty="medium",
        prompt=(
            "Implement a safe Rust `pub struct Trie` supporting:\n"
            "- `pub fn new() -> Self` (also implement `Default`)\n"
            "- `pub fn insert(&mut self, word: &str)`\n"
            "- `pub fn contains(&self, word: &str) -> bool`\n"
            "- `pub fn count_with_prefix(&self, prefix: &str) -> usize` — number of distinct inserted words "
            "starting with `prefix` (re-inserting an existing word must NOT double-count it!)."
        ),
        reference_solution="""use std::collections::BTreeMap;

#[derive(Default)]
struct TrieNode {
    children: BTreeMap<char, TrieNode>,
    is_end: bool,
    subtree_words: usize,
}

#[derive(Default)]
pub struct Trie {
    root: TrieNode,
}

impl Trie {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, word: &str) {
        if self.contains(word) {
            return;
        }
        let mut cur = &mut self.root;
        cur.subtree_words += 1;
        for ch in word.chars() {
            cur = cur.children.entry(ch).or_default();
            cur.subtree_words += 1;
        }
        cur.is_end = true;
    }

    pub fn contains(&self, word: &str) -> bool {
        let mut cur = &self.root;
        for ch in word.chars() {
            let Some(next) = cur.children.get(&ch) else {
                return false;
            };
            cur = next;
        }
        cur.is_end
    }

    pub fn count_with_prefix(&self, prefix: &str) -> usize {
        let mut cur = &self.root;
        for ch in prefix.chars() {
            let Some(next) = cur.children.get(&ch) else {
                return 0;
            };
            cur = next;
        }
        cur.subtree_words
    }
}""",
        test_harness="""fn main() {
    let mut t = Trie::new();
    t.insert("rust");
    t.insert("rustacean");
    t.insert("rust"); // duplicate!
    t.insert("run");
    t.insert("cargo");
    assert!(t.contains("rust"));
    assert!(!t.contains("rus"));
    assert_eq!(t.count_with_prefix("ru"), 3);
    assert_eq!(t.count_with_prefix("rust"), 2);
    assert_eq!(t.count_with_prefix(""), 4);
    assert_eq!(t.count_with_prefix("xyz"), 0);
}""",
    ),
    RustSystemsTask(
        task_id="rs_topo_sort_lex",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn topo_sort_lex(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>>`.\n"
            "Nodes are `0..n`. Each directed edge `(u, v)` requires `u` before `v`. Ignore duplicate edges "
            "but detect cycles (including self-loops) and return `None` if a cycle exists or any node >= `n`. "
            "Among all valid topological orders, return the lexicographically smallest one."
        ),
        reference_solution="""use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};

pub fn topo_sort_lex(n: usize, edges: &[(usize, usize)]) -> Option<Vec<usize>> {
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    let mut seen = HashSet::with_capacity(edges.len());

    for &(u, v) in edges {
        if u >= n || v >= n {
            return None;
        }
        if seen.insert((u, v)) {
            adj[u].push(v);
            indeg[v] += 1;
        }
    }

    let mut heap = BinaryHeap::new();
    for (node, &d) in indeg.iter().enumerate() {
        if d == 0 {
            heap.push(Reverse(node));
        }
    }

    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(u)) = heap.pop() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                heap.push(Reverse(v));
            }
        }
    }

    if order.len() == n {
        Some(order)
    } else {
        None
    }
}""",
        test_harness="""fn main() {
    assert_eq!(topo_sort_lex(4, &[(2, 0), (2, 1), (1, 3), (0, 3), (2, 0)]), Some(vec![2, 0, 1, 3]));
    assert_eq!(topo_sort_lex(3, &[(0, 1), (1, 2), (2, 0)]), None);
    assert_eq!(topo_sort_lex(2, &[(0, 0)]), None);
    assert_eq!(topo_sort_lex(2, &[(0, 5)]), None);
    assert_eq!(topo_sort_lex(3, &[]), Some(vec![0, 1, 2]));
}""",
    ),
    RustSystemsTask(
        task_id="rs_dsu_components",
        category="systems",
        difficulty="easy",
        prompt=(
            "Implement a Disjoint Set Union `pub struct Dsu` with path compression and union by size:\n"
            "- `pub fn new(n: usize) -> Self`\n"
            "- `pub fn find(&mut self, x: usize) -> usize`\n"
            "- `pub fn union(&mut self, a: usize, b: usize) -> bool` (returns `true` iff two distinct components merged)\n"
            "- `pub fn components(&self) -> usize` (current number of disjoint sets)\n"
            "- `pub fn size_of(&mut self, x: usize) -> usize`"
        ),
        reference_solution="""pub struct Dsu {
    parent: Vec<usize>,
    size: Vec<usize>,
    comps: usize,
}

impl Dsu {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            comps: n,
        }
    }

    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let grand = self.parent[self.parent[x]];
            self.parent[x] = grand;
            x = grand;
        }
        x
    }

    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.size[ra] < self.size[rb] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb] = ra;
        self.size[ra] += self.size[rb];
        self.comps -= 1;
        true
    }

    pub fn components(&self) -> usize {
        self.comps
    }

    pub fn size_of(&mut self, x: usize) -> usize {
        let r = self.find(x);
        self.size[r]
    }
}""",
        test_harness="""fn main() {
    let mut d = Dsu::new(6);
    assert_eq!(d.components(), 6);
    assert!(d.union(0, 1));
    assert!(d.union(1, 2));
    assert!(!d.union(0, 2));
    assert_eq!(d.components(), 4);
    assert_eq!(d.size_of(2), 3);
    assert!(d.union(3, 4));
    assert!(d.union(2, 4));
    assert_eq!(d.size_of(0), 5);
    assert_eq!(d.components(), 2);
}""",
    ),
    RustSystemsTask(
        task_id="rs_expr_eval_precedence",
        category="error_handling",
        difficulty="hard",
        prompt=(
            "Implement `pub fn eval_expr(input: &str) -> Result<i64, &'static str>`.\n"
            "Evaluate arithmetic expressions containing non-negative integers, `+`, `-`, `*`, `/` "
            "(truncating integer division toward zero), unary `-` and `+`, parentheses `( )`, and whitespace.\n"
            "Return `Err(...)` on division by zero, mismatched parentheses, empty input, integer overflow "
            "(use `checked_*` ops!), or invalid tokens."
        ),
        reference_solution="""struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(s: &'a str) -> Self {
        Self { bytes: s.as_bytes(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<i64, &'static str> {
        let mut lhs = self.parse_term()?;
        while let Some(op) = self.peek() {
            match op {
                b'+' => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = lhs.checked_add(rhs).ok_or("overflow")?;
                }
                b'-' => {
                    self.pos += 1;
                    let rhs = self.parse_term()?;
                    lhs = lhs.checked_sub(rhs).ok_or("overflow")?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<i64, &'static str> {
        let mut lhs = self.parse_unary()?;
        while let Some(op) = self.peek() {
            match op {
                b'*' => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    lhs = lhs.checked_mul(rhs).ok_or("overflow")?;
                }
                b'/' => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    if rhs == 0 {
                        return Err("division by zero");
                    }
                    lhs = lhs.checked_div(rhs).ok_or("overflow")?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<i64, &'static str> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                let v = self.parse_unary()?;
                v.checked_neg().ok_or("overflow")
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<i64, &'static str> {
        match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("missing ')'");
                }
                self.pos += 1;
                Ok(v)
            }
            Some(b) if b.is_ascii_digit() => {
                let mut val: i64 = 0;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    let d = i64::from(self.bytes[self.pos] - b'0');
                    val = val
                        .checked_mul(10)
                        .and_then(|x| x.checked_add(d))
                        .ok_or("integer overflow")?;
                    self.pos += 1;
                }
                Ok(val)
            }
            _ => Err("unexpected token"),
        }
    }
}

pub fn eval_expr(input: &str) -> Result<i64, &'static str> {
    let mut p = Parser::new(input);
    let val = p.parse_expr()?;
    if p.peek().is_some() {
        return Err("trailing tokens");
    }
    Ok(val)
}""",
        test_harness="""fn main() {
    assert_eq!(eval_expr("1 + 2 * 3"), Ok(7));
    assert_eq!(eval_expr("(1 + 2) * (4 - 9)"), Ok(-15));
    assert_eq!(eval_expr("-(-5) + -7 / 2"), Ok(2));
    assert_eq!(eval_expr("  42 "), Ok(42));
    assert!(eval_expr("10 / (3 - 3)").is_err());
    assert!(eval_expr("(1 + 2").is_err());
    assert!(eval_expr("").is_err());
    assert!(eval_expr("999999999999999999999999").is_err());
}""",
    ),
    RustSystemsTask(
        task_id="rs_sliding_window_k_distinct",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn longest_k_distinct(s: &str, k: usize) -> usize`.\n"
            "Return the length (in Unicode scalar values `char`, NOT bytes!) of the longest contiguous "
            "substring of `s` containing at most `k` distinct `char`s. Must run in O(n) time."
        ),
        reference_solution="""use std::collections::HashMap;

pub fn longest_k_distinct(s: &str, k: usize) -> usize {
    if k == 0 || s.is_empty() {
        return 0;
    }
    let chars: Vec<char> = s.chars().collect();
    let mut freq: HashMap<char, usize> = HashMap::new();
    let mut left = 0usize;
    let mut best = 0usize;

    for (right, &ch) in chars.iter().enumerate() {
        *freq.entry(ch).or_insert(0) += 1;
        while freq.len() > k {
            let lch = chars[left];
            if let Some(cnt) = freq.get_mut(&lch) {
                *cnt -= 1;
                if *cnt == 0 {
                    freq.remove(&lch);
                }
            }
            left += 1;
        }
        best = best.max(right - left + 1);
    }
    best
}""",
        test_harness="""fn main() {
    assert_eq!(longest_k_distinct("eceba", 2), 3);
    assert_eq!(longest_k_distinct("aa", 1), 2);
    assert_eq!(longest_k_distinct("abc", 0), 0);
    assert_eq!(longest_k_distinct("аббаввва", 2), 5); // "баввв" or "аввва" -> 5 chars
    let big = "ab".repeat(50_000);
    assert_eq!(longest_k_distinct(&big, 2), 100_000);
}""",
    ),
    RustSystemsTask(
        task_id="rs_subarray_sum_k",
        category="algorithms",
        difficulty="medium",
        prompt=(
            "Implement `pub fn count_subarrays_sum_k(nums: &[i64], k: i64) -> usize`.\n"
            "Return the number of non-empty contiguous subarrays whose sum equals `k`. "
            "Handles negative numbers and zeros in O(n) time using prefix-sum hashing."
        ),
        reference_solution="""use std::collections::HashMap;

pub fn count_subarrays_sum_k(nums: &[i64], k: i64) -> usize {
    let mut seen: HashMap<i64, usize> = HashMap::with_capacity(nums.len() + 1);
    seen.insert(0, 1);
    let mut prefix: i64 = 0;
    let mut total: usize = 0;
    for &x in nums {
        prefix += x;
        if let Some(&cnt) = seen.get(&(prefix - k)) {
            total += cnt;
        }
        *seen.entry(prefix).or_insert(0) += 1;
    }
    total
}""",
        test_harness="""fn main() {
    assert_eq!(count_subarrays_sum_k(&[1, 1, 1], 2), 2);
    assert_eq!(count_subarrays_sum_k(&[1, -1, 0], 0), 3);
    assert_eq!(count_subarrays_sum_k(&[0, 0, 0, 0], 0), 10);
    assert_eq!(count_subarrays_sum_k(&[], 0), 0);
    let big = vec![1i64; 50_000];
    assert_eq!(count_subarrays_sum_k(&big, 5), 49_996);
}""",
    ),
    RustSystemsTask(
        task_id="rs_generic_dedup_preserve_order",
        category="traits",
        difficulty="easy",
        prompt=(
            "Implement `pub fn dedup_preserve_order<'a, T>(items: &'a [T]) -> Vec<&'a T> where T: Eq + std::hash::Hash`.\n"
            "Return references to the first occurrence of each distinct element in `items`, preserving "
            "original order without cloning `T`."
        ),
        reference_solution="""use std::collections::HashSet;
use std::hash::Hash;

pub fn dedup_preserve_order<'a, T>(items: &'a [T]) -> Vec<&'a T>
where
    T: Eq + Hash,
{
    let mut seen: HashSet<&'a T> = HashSet::with_capacity(items.len());
    let mut out = Vec::new();
    for item in items {
        if seen.insert(item) {
            out.push(item);
        }
    }
    out
}""",
        test_harness="""#[derive(Debug, PartialEq, Eq, Hash)]
struct Key(String);

fn main() {
    let data = vec![Key("b".into()), Key("a".into()), Key("b".into()), Key("c".into()), Key("a".into())];
    let refs = dedup_preserve_order(&data);
    assert_eq!(refs, vec![&data[0], &data[1], &data[3]]);
    let empty: Vec<Key> = vec![];
    assert!(dedup_preserve_order(&empty).is_empty());
}""",
    ),
    RustSystemsTask(
        task_id="rs_bracket_max_depth",
        category="algorithms",
        difficulty="easy",
        prompt=(
            "Implement `pub fn valid_bracket_max_depth(s: &str) -> Option<usize>`.\n"
            "Check that all brackets `( )`, `[ ]`, `{ }` in `s` are properly balanced (ignoring non-bracket chars). "
            "If valid, return `Some(max_nesting_depth)`; if invalid, return `None`."
        ),
        reference_solution="""pub fn valid_bracket_max_depth(s: &str) -> Option<usize> {
    let mut stack = Vec::new();
    let mut max_depth = 0usize;
    for ch in s.chars() {
        match ch {
            '(' | '[' | '{' => {
                stack.push(ch);
                max_depth = max_depth.max(stack.len());
            }
            ')' | ']' | '}' => {
                let expected = match ch {
                    ')' => '(',
                    ']' => '[',
                    _ => '{',
                };
                if stack.pop() != Some(expected) {
                    return None;
                }
            }
            _ => {}
        }
    }
    stack.is_empty().then_some(max_depth)
}""",
        test_harness="""fn main() {
    assert_eq!(valid_bracket_max_depth(""), Some(0));
    assert_eq!(valid_bracket_max_depth("fn f(x: [i32; 2]) { (x[0]) }"), Some(3));
    assert_eq!(valid_bracket_max_depth("([{}])"), Some(3));
    assert_eq!(valid_bracket_max_depth("([)]"), None);
    assert_eq!(valid_bracket_max_depth("((("), None);
    assert_eq!(valid_bracket_max_depth("]"), None);
}""",
    ),
    RustSystemsTask(
        task_id="rs_ownership_min_heap_scheduler",
        category="ownership",
        difficulty="hard",
        prompt=(
            "Implement a deterministic task scheduler `pub fn schedule_order(tasks: Vec<(String, u64, u32)>) -> Vec<String>`.\n"
            "Each tuple is `(name, release_time, duration)`. A single worker starts at `t = 0`. Whenever free, "
            "it picks from all available tasks (`release_time <= t`) the one with the shortest `duration`, "
            "breaking ties by lexicographically smallest `name`. If no task is available at `t`, jump `t` to "
            "the earliest next `release_time`. Return task names in execution order (moving Strings cleanly)."
        ),
        reference_solution="""use std::cmp::Reverse;
use std::collections::BinaryHeap;

pub fn schedule_order(mut tasks: Vec<(String, u64, u32)>) -> Vec<String> {
    tasks.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.0.cmp(&b.0)));
    let mut iter = tasks.into_iter().peekable();
    let mut ready: BinaryHeap<Reverse<(u32, String)>> = BinaryHeap::new();
    let mut order = Vec::new();
    let mut now: u64 = 0;

    while iter.peek().is_some() || !ready.is_empty() {
        if ready.is_empty() {
            if let Some(next) = iter.peek() {
                if next.1 > now {
                    now = next.1;
                }
            }
        }
        while let Some(next) = iter.peek() {
            if next.1 <= now {
                let (name, _, dur) = iter.next().unwrap();
                ready.push(Reverse((dur, name)));
            } else {
                break;
            }
        }
        if let Some(Reverse((dur, name))) = ready.pop() {
            now = now.saturating_add(u64::from(dur));
            order.push(name);
        }
    }
    order
}""",
        test_harness="""fn main() {
    assert_eq!(schedule_order(vec![]), Vec::<String>::new());
    let tasks = vec![
        ("b".into(), 0, 5),
        ("a".into(), 0, 5),
        ("c".into(), 2, 1),
        ("d".into(), 20, 2),
    ];
    // At t=0: a and b ready -> tie dur=5 -> pick "a" (ends t=5).
    // At t=5: b (5) and c (1) ready -> pick "c" (ends t=6) -> pick "b" (ends t=11).
    // Jump to t=20 -> pick "d".
    assert_eq!(schedule_order(tasks), vec!["a", "c", "b", "d"]);
}""",
    ),
)


def select_systems_tasks(
    *,
    difficulties: list[str] | tuple[str, ...] | None = None,
    categories: list[str] | tuple[str, ...] | None = None,
    limit: int | None = None,
) -> list[RustSystemsTask]:
    tasks = list(RUST_SYSTEMS_TASKS)
    if difficulties:
        allowed = set(difficulties)
        tasks = [t for t in tasks if t.difficulty in allowed]
    if categories:
        allowed_c = set(categories)
        tasks = [t for t in tasks if t.category in allowed_c]
    if limit is not None:
        tasks = tasks[:limit]
    return tasks
