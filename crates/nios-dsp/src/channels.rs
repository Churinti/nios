//! Channel routing by name.

use crate::{DspError, EA_CHANNELS};

/// Return, for each canonical channel, the index into `channels`.
/// Fail-closed on wrong count or unknown/duplicate channels.
pub fn route(channels: &[String]) -> Result<Vec<usize>, DspError> {
    if channels.len() != EA_CHANNELS.len() {
        return Err(DspError("InvalidChannels"));
    }
    let mut indices = Vec::with_capacity(EA_CHANNELS.len());
    let mut used = vec![false; channels.len()];
    for &name in EA_CHANNELS.iter() {
        let pos = channels
            .iter()
            .position(|c| c == name)
            .ok_or(DspError("InvalidChannels"))?;
        if used[pos] {
            return Err(DspError("InvalidChannels"));
        }
        used[pos] = true;
        indices.push(pos);
    }
    Ok(indices)
}

/// Reorder a flat row-major window (channels x samples) into canonical order.
pub fn reorder_window(
    window: &[f32],
    channels: &[String],
    n_samples: usize,
) -> Result<Vec<f32>, DspError> {
    let indices = route(channels)?;
    if window.len() != channels.len() * n_samples {
        return Err(DspError("InvalidShape"));
    }
    let mut out = vec![0.0f32; EA_CHANNELS.len() * n_samples];
    for (new_c, &old_c) in indices.iter().enumerate() {
        for s in 0..n_samples {
            out[new_c * n_samples + s] = window[old_c * n_samples + s];
        }
    }
    Ok(out)
}
