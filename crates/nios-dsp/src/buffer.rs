//! Sample accumulator (ring window) for a full channels x samples window.

use crate::DspError;

#[derive(Clone)]
pub struct WindowBuffer {
    n_channels: usize,
    n_samples: usize,
    /// rows: channel -> samples collected so far
    data: Vec<Vec<f32>>,
}

impl WindowBuffer {
    pub fn new(n_channels: usize, n_samples: usize) -> Self {
        let n_channels = n_channels.max(1);
        let n_samples = n_samples.max(1);
        Self {
            n_channels,
            n_samples,
            data: vec![Vec::with_capacity(n_samples); n_channels],
        }
    }

    /// Push one multichannel sample (length == n_channels). Fail-closed otherwise.
    pub fn push_sample(&mut self, sample: &[f32]) -> Result<(), DspError> {
        if sample.len() != self.n_channels {
            return Err(DspError("InvalidShape"));
        }
        for v in sample {
            if !v.is_finite() {
                return Err(DspError("NonFiniteInput"));
            }
        }
        for (c, &v) in sample.iter().enumerate() {
            if self.data[c].len() >= self.n_samples {
                // drop-oldest: keep last n_samples
                self.data[c].remove(0);
            }
            self.data[c].push(v);
        }
        Ok(())
    }

    pub fn ready(&self) -> bool {
        self.data.iter().all(|v| v.len() >= self.n_samples)
    }

    /// Flattened row-major window if ready, else None.
    pub fn window(&self) -> Option<Vec<f32>> {
        if !self.ready() {
            return None;
        }
        let mut out = vec![0.0f32; self.n_channels * self.n_samples];
        for c in 0..self.n_channels {
            for s in 0..self.n_samples {
                out[c * self.n_samples + s] = self.data[c][self.data[c].len() - self.n_samples + s];
            }
        }
        Some(out)
    }

    pub fn reset(&mut self) {
        for v in &mut self.data {
            v.clear();
        }
    }

    pub fn n_channels(&self) -> usize {
        self.n_channels
    }

    pub fn n_samples(&self) -> usize {
        self.n_samples
    }
}
