//! Eigenvalues of a dense symmetric matrix: Householder reduction to
//! tridiagonal form, then bisection on the Sturm sequence.
//!
//! A tree's eigenvalues come in pairs `+x` and `-x`, which power iteration
//! cannot separate; this method does not care.

/// The `count` smallest and `count` largest eigenvalues (each once) of the
/// symmetric row-major `n` by `n` matrix.
pub(crate) fn extreme_eigenvalues(matrix: &[f64], n: usize, count: usize) -> Vec<f64> {
    // Entries this small would underflow when squared; their eigenvalues are
    // far below the size that counts as zero anyway.
    let tiny = |x: &f64| if x.abs() < 1e-100 { 0.0 } else { *x };
    let (diag, off) = tridiagonalize(matrix.iter().map(tiny).collect(), n);
    let radius = (0..n)
        .map(|i| {
            let before = if i > 0 { off[i - 1].abs() } else { 0.0 };
            let after = if i + 1 < n { off[i].abs() } else { 0.0 };
            diag[i].abs() + before + after
        })
        .fold(0.0, f64::max)
        + 1.0;
    (0..n)
        .filter(|&k| k < count || k + count >= n)
        .map(|k| {
            let (mut low, mut high) = (-radius, radius);
            for _ in 0..200 {
                let mid = 0.5 * (low + high);
                if mid <= low || mid >= high || high - low <= radius * 1e-15 {
                    break;
                }
                if count_below(&diag, &off, mid) > k {
                    high = mid;
                } else {
                    low = mid;
                }
            }
            0.5 * (low + high)
        })
        .collect()
}

/// Number of eigenvalues of the tridiagonal matrix below `x`.
fn count_below(diag: &[f64], off: &[f64], x: f64) -> usize {
    let mut below = 0;
    let mut pivot = 1.0;
    for (i, d) in diag.iter().enumerate() {
        let coupling = if i > 0 {
            off[i - 1] * off[i - 1] / pivot
        } else {
            0.0
        };
        pivot = d - x - coupling;
        if pivot == 0.0 {
            pivot = -1e-300;
        }
        if pivot < 0.0 {
            below += 1;
        }
    }
    below
}

/// Returns the diagonal and the off-diagonal.
fn tridiagonalize(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<f64>) {
    for k in 0..n.saturating_sub(2) {
        let start = k + 1;
        let mut v: Vec<f64> = (start..n).map(|i| a[i * n + k]).collect();
        if v[1..].iter().all(|&x| x == 0.0) {
            continue;
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        let alpha = if v[0] > 0.0 { -norm } else { norm };
        v[0] -= alpha;
        let beta = 2.0 / v.iter().map(|x| x * x).sum::<f64>();
        let p: Vec<f64> = (start..n)
            .map(|i| {
                let row = &a[i * n + start..(i + 1) * n];
                beta * row.iter().zip(&v).map(|(m, x)| m * x).sum::<f64>()
            })
            .collect();
        let half = 0.5 * beta * v.iter().zip(&p).map(|(x, y)| x * y).sum::<f64>();
        let w: Vec<f64> = p.iter().zip(&v).map(|(y, x)| y - half * x).collect();
        for (i, (vi, wi)) in v.iter().zip(&w).enumerate() {
            let row = &mut a[(start + i) * n + start..(start + i + 1) * n];
            for ((m, vj), wj) in row.iter_mut().zip(&v).zip(&w) {
                *m -= vi * wj + wi * vj;
            }
        }
        a[start * n + k] = alpha;
    }
    let diag = (0..n).map(|i| a[i * n + i]).collect();
    let off = (1..n).map(|i| a[i * n + i - 1]).collect();
    (diag, off)
}
