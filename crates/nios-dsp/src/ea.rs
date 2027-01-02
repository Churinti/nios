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
