//! Shared helpers for the bench-ffi baseline benches: fixture CSV loading and
//! a timing protocol that mirrors `scripts/bench_baseline.py` (5 warm-up
//! calls, then >= 30 timed repetitions targeting ~1 s per point, capped at
//! 500; p50/median reported; wall clock via `std::time::Instant`).

/// Minimal comma-separated f64 CSV reader (same format as the parity
/// fixtures' X.csv / expected.csv).
pub fn read_csv(path: &str) -> Vec<Vec<f64>> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            l.split(',')
                .map(|v| {
                    v.trim()
                        .parse::<f64>()
                        .unwrap_or_else(|e| panic!("parse {v:?}: {e}"))
                })
                .collect()
        })
        .collect()
}

/// Rows cycled from the fixture so tree paths vary (mirrors the Rust
/// criterion `scale` groups and the python baseline).
pub fn cycled_rows<'a>(fixture: &'a [Vec<f64>], n: usize) -> Vec<&'a [f64]> {
    (0..n)
        .map(|i| fixture[i % fixture.len()].as_slice())
        .collect()
}

/// Time `f` and return `(p50 seconds, repetitions used)`: 5 warm-up calls,
/// then adaptively >= 30 repetitions targeting ~1 s total (capped at 500).
pub fn time_p50(mut f: impl FnMut()) -> (f64, usize) {
    for _ in 0..5 {
        f();
    }
    let t0 = std::time::Instant::now();
    f();
    let est = t0.elapsed().as_secs_f64();
    let reps = ((1.0 / est.max(1e-7)) as usize).clamp(30, 500);
    let mut samples = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = std::time::Instant::now();
        f();
        samples.push(t.elapsed().as_secs_f64());
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (samples[samples.len() / 2], reps)
}

/// Format seconds as a human-readable string with adaptive units.
pub fn fmt_us(secs: f64) -> String {
    let us = secs * 1e6;
    if us >= 1000.0 {
        format!("{:.2} ms", us / 1e3)
    } else {
        format!("{:.2} us", us)
    }
}
