//! Frozen whitener applied in microvolt space (W @ x, row-major 7x7).

use crate::DspError;

pub const N_CHANNELS: usize = 7;

/// Apply the frozen whitener to a window.
///
/// `matrix` is 7x7 row-major (49 f64). `window` is row-major channels x samples
/// as f64. `input_scale` converts the input to microvolts before whitening
/// (V -> uV = 1000000.0; uV -> uV = 1.0). Returns the whitened window as f64
/// row-major channels x samples.
pub fn apply(
    matrix: &[f64; 49],
    window: &[f64],
    input_scale: f64,
    n_samples: usize,
) -> Result<Vec<f64>, DspError> {
    if window.len() != N_CHANNELS * n_samples {
        return Err(DspError("InvalidShape"));
    }
    if n_samples == 0 {
        return Err(DspError("InvalidShape"));
    }
    for v in window {
        if !v.is_finite() {
            return Err(DspError("NonFiniteInput"));
        }
    }
    let mut out = vec![0.0f64; N_CHANNELS * n_samples];
    for s in 0..n_samples {
        // column vector x (length 7) in microvolts
        let mut x = [0.0f64; N_CHANNELS];
        for c in 0..N_CHANNELS {
            x[c] = window[c * n_samples + s] * input_scale;
        }
        // y = W @ x
        let mut y = [0.0f64; N_CHANNELS];
        for r in 0..N_CHANNELS {
            let mut acc = 0.0f64;
            for c in 0..N_CHANNELS {
                acc += matrix[r * N_CHANNELS + c] * x[c];
            }
            y[r] = acc;
        }
        for c in 0..N_CHANNELS {
            out[c * n_samples + s] = y[c];
        }
    }
    Ok(out)
}

/// Check that a 7x7 symmetric matrix is positive definite via Cholesky.
pub fn cholesky_ok(m: &[f64; 49]) -> bool {
    let mut a = *m;
    for k in 0..N_CHANNELS {
        if a[k * N_CHANNELS + k] <= 0.0 {
            return false;
        }
        let sqrt = a[k * N_CHANNELS + k].sqrt();
        a[k * N_CHANNELS + k] = sqrt;
        for i in (k + 1)..N_CHANNELS {
            a[i * N_CHANNELS + k] /= sqrt;
            a[k * N_CHANNELS + i] = 0.0;
        }
        for i in (k + 1)..N_CHANNELS {
            for j in (k + 1)..N_CHANNELS {
                a[i * N_CHANNELS + j] -= a[i * N_CHANNELS + k] * a[j * N_CHANNELS + k];
            }
        }
    }
    true
}

/// Verify that all eigenvalues of a 7x7 symmetric matrix lie in [lo, hi].
pub fn eigenvalues_in_range(m: &[f64; 49], lo: f64, hi: f64) -> bool {
    // C - lo*I must be SPD
    let mut a = *m;
    for i in 0..N_CHANNELS {
        a[i * N_CHANNELS + i] -= lo;
    }
    if !cholesky_ok(&a) {
        return false;
    }
    // hi*I - C must be SPD
    let mut b = [0.0f64; 49];
    for i in 0..N_CHANNELS {
        for j in 0..N_CHANNELS {
            b[i * N_CHANNELS + j] = if i == j { hi } else { 0.0 } - m[i * N_CHANNELS + j];
        }
    }
    cholesky_ok(&b)
}
