//! nios-dsp: DSP pre-ONNX for execution in WASM/browser.
//! No ONNX here — this crate only prepares the window.

use crate::buffer::WindowBuffer;

pub mod buffer;
pub mod channels;
pub mod ea;

pub const EA_CHANNELS: [&str; 7] = ["C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4"];

/// Input unit for the frozen whitener. The crate fails closed if it is not
/// provided: 1 V = 1e6 uV.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputUnit {
    Volt,
    Microvolt,
}

impl InputUnit {
    pub fn scale(self) -> f64 {
        match self {
            InputUnit::Volt => 1e6,
            InputUnit::Microvolt => 1.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DspError(pub &'static str);

#[derive(Clone)]
pub struct EaWhitener {
    pub matrix: [f64; 49], // 7x7 row-major
    pub input_scale: f64,  // V->uV = 1000000.0; uV->uV = 1.0
}

pub type RingBuffer = WindowBuffer;

#[derive(Clone)]
pub struct NeuralDsp {
    whitener: Option<EaWhitener>,
    buffer: RingBuffer,
    channels: Vec<String>,
}

impl NeuralDsp {
    /// Constructor. `whitener_bytes` = 49 f64 little-endian (raw matrix).
    /// `input_unit` declares the input unit; the crate fails closed (no
    /// whitener) if it is missing. `n_samples` comes from model metadata.
    pub fn new(whitener_bytes: &[u8], input_unit: InputUnit, n_samples: usize) -> Self {
        let matrix = parse_matrix(whitener_bytes);
        let samples = if n_samples == 0 { 1001 } else { n_samples };
        Self {
            whitener: matrix.map(|m| EaWhitener {
                matrix: m,
                input_scale: input_unit.scale(),
            }),
            buffer: RingBuffer::new(EA_CHANNELS.len(), samples),
            channels: EA_CHANNELS.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    pub fn with_channels(mut self, channels: Vec<String>) -> Self {
        self.channels = channels;
        self
    }

    pub fn window_ready(&self) -> bool {
        self.buffer.ready()
    }

    pub fn push_sample(&mut self, sample: &[f32]) -> Result<(), DspError> {
        self.buffer.push_sample(sample)
    }

    pub fn window(&self) -> Option<Vec<f32>> {
        self.buffer.window()
    }

    /// Empurra uma janela inteira (channels x samples, row-major) e devolve
    /// a janela branqueada em uV-space, pronta para o onnxruntime-web.
    /// Retorna Err se canais/shape errados — fail-closed.
    pub fn process_window(
        &mut self,
        window: &[f32],
        _sample_rate: f64,
    ) -> Result<Vec<f32>, DspError> {
        let whitener = self.whitener.as_ref().ok_or(DspError("WhitenerMissing"))?;
        let n_channels = self.channels.len();
        if n_channels != EA_CHANNELS.len() {
            return Err(DspError("InvalidChannels"));
        }
        if window.is_empty() || !window.len().is_multiple_of(n_channels) {
            return Err(DspError("InvalidShape"));
        }
        for v in window {
            if !v.is_finite() {
                return Err(DspError("NonFiniteInput"));
            }
        }
        let n_samples = window.len() / n_channels;
        let routed = channels::reorder_window(window, &self.channels, n_samples)?;
        let routed64: Vec<f64> = routed.iter().map(|v| *v as f64).collect();
        let whitened = ea::apply(&whitener.matrix, &routed64, whitener.input_scale, n_samples)?;
        Ok(whitened.into_iter().map(|v| v as f32).collect())
    }
}

fn parse_matrix(bytes: &[u8]) -> Option<[f64; 49]> {
    if bytes.len() != 49 * 8 {
        return None;
    }
    let mut m = [0.0f64; 49];
    for i in 0..49 {
        let mut b = [0u8; 8];
        b.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
        m[i] = f64::from_le_bytes(b);
    }
    Some(m)
}

#[cfg(feature = "wasm")]
use wasm_bindgen::prelude::*;

#[cfg(feature = "wasm")]
#[wasm_bindgen]
pub struct WasmDsp {
    inner: NeuralDsp,
}

#[cfg(feature = "wasm")]
#[wasm_bindgen]
impl WasmDsp {
    #[wasm_bindgen(constructor)]
    pub fn new(
        whitener_bytes: &[u8],
        input_unit: &str,
        n_samples: usize,
    ) -> Result<WasmDsp, JsValue> {
        let unit = match input_unit {
            "Volt" => InputUnit::Volt,
            "Microvolt" => InputUnit::Microvolt,
            _ => return Err(JsValue::from_str("InvalidInputUnit")),
        };
        Ok(WasmDsp {
            inner: NeuralDsp::new(whitener_bytes, unit, n_samples),
        })
    }

    pub fn with_channels(&mut self, channels: Vec<String>) {
        self.inner = self.inner.clone().with_channels(channels);
    }

    pub fn window_ready(&self) -> bool {
        self.inner.window_ready()
    }

    pub fn push_sample(&mut self, sample: &[f32]) -> Result<(), JsValue> {
        self.inner
            .push_sample(sample)
            .map_err(|e| JsValue::from_str(e.0))
    }

    pub fn window(&self) -> Option<Vec<f32>> {
        self.inner.window()
    }

    pub fn process_window(
        &mut self,
        window: &[f32],
        sample_rate: f64,
    ) -> Result<Vec<f32>, JsValue> {
        self.inner
            .process_window(window, sample_rate)
            .map_err(|e| JsValue::from_str(e.0))
    }
}
