import init, { WasmDsp } from "./wasm/nios_dsp.js";

let wasmReady = false;
let session = null;

async function ensureInit(modelUrl) {
  if (!wasmReady) {
    await init();
    wasmReady = true;
  }
  if (!session) {
    session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
  }
}

function toFloat32Array2D(arr) {
  const ch = arr.length;
  const sm = arr[0].length;
  const out = new Float32Array(ch * sm);
  for (let c = 0; c < ch; c++) {
    for (let s = 0; s < sm; s++) {
      out[c * sm + s] = arr[c][s];
    }
  }
  return out;
}

function bytesFromMatrix(mat) {
  const buf = new ArrayBuffer(mat.length * mat[0].length * 8);
  const view = new DataView(buf);
  let off = 0;
  for (let r = 0; r < mat.length; r++) {
    for (let c = 0; c < mat[r].length; c++) {
      view.setFloat64(off, mat[r][c], true);
      off += 8;
    }
  }
  return new Uint8Array(buf);
}

async function runSet(sess, dsp, channels, nSamples, rate, abstThreshold, windows) {
  const results = [];
  const ch = channels.length;
  const sm = nSamples;
  const labels = sess.labels || ["left_hand", "right_hand"];
  for (const w of windows) {
    const raw = w.samples;
    let aligned;
    const t0 = performance.now();
    try {
      const flat = toFloat32Array2D(raw);
      aligned = dsp.process_window(flat, rate);
    } catch (e) {
      results.push({ id: w.id, error: String(e), aligned: null, probabilities: null, label: "idle_observe", final_label: "idle_observe", confidence: 0.0, abstained: false, prob_margin: 0.0, margin_raw: null, non_finite: true });
      continue;
    }
    const aligned2D = [];
    for (let c = 0; c < ch; c++) {
      const row = [];
      for (let s = 0; s < sm; s++) row.push(aligned[c * sm + s]);
      aligned2D.push(row);
    }

    const tensor = new ort.Tensor("float32", aligned, [1, ch, sm]);
    const feeds = {};
    feeds[session.inputNames[0]] = tensor;
    const out = await session.run(feeds);
    const probName = session.outputNames[0];
    const labelName = session.outputNames[1];
    const marginName = session.outputNames.length >= 3 ? session.outputNames[2] : null;
    const probs = Array.from(out[probName].data);
    const nonFinite = !probs.every((x) => Number.isFinite(x));
    if (nonFinite) {
      const timing = performance.now() - t0;
      results.push({
        id: w.id,
        label_expected: w.label !== undefined ? w.label : null,
        timing_ms: timing,
        aligned: aligned2D,
        probabilities: probs,
        label: "idle_observe",
        final_label: "idle_observe",
        confidence: 0.0,
        abstained: false,
        prob_margin: 0.0,
        margin_raw: null,
        non_finite: true,
      });
      continue;
    }
    const labelIdx = Number(Array.from(out[labelName].data)[0]);
    const label = labels[Math.min(labelIdx, labels.length - 1)];
    let margin = null;
    if (marginName) margin = Number(Array.from(out[marginName].data)[0]);
    let confidence;
    if (margin !== null && !Number.isNaN(margin)) {
      confidence = 0.5 + 0.5 * Math.min(1.0, Math.max(0.0, margin));
    } else {
      confidence = probs[labelIdx];
    }
    let abstained = false;
    let finalLabel = label;
    if (abstThreshold > 0 && label !== "idle_observe" && confidence < abstThreshold) {
      abstained = true;
      finalLabel = "idle_observe";
    }
    const sorted = [...probs].sort((a, b) => b - a);
    const probMargin = sorted.length >= 2 ? sorted[0] - sorted[1] : 0;

    const timing = performance.now() - t0;
    results.push({
      id: w.id,
      label_expected: w.label !== undefined ? w.label : null,
      timing_ms: timing,
      aligned: aligned2D,
      probabilities: probs,
      label: label,
      final_label: finalLabel,
      confidence: confidence,
      abstained: abstained,
      prob_margin: probMargin,
      margin_raw: margin,
      non_finite: false,
    });
  }
  return results;
}

window.runReplay = async function (payload) {
  const { modelUrl, sessionUrl, session: sessIn } = payload;
  await ensureInit(modelUrl);
  let sess = sessIn;
  if (!sess && sessionUrl) {
    const r = await fetch(sessionUrl);
    sess = await r.json();
  }
  const channels = sess.channels;
  const nSamples = sess.n_samples;
  const rate = sess.sampling_rate;
  const W = sess.whitener_matrix;
  const bytes = bytesFromMatrix(W);
  const unit = sess.input_unit || "Volt";
  const dsp = new WasmDsp(bytes, unit, nSamples);
  dsp.with_channels(channels);
  const polyLo = sess.poly_lo || 0.03979787963684565;
  const polyHi = sess.poly_hi || 23.226540512396692;
  dsp.set_poly_bounds(polyLo, polyHi);

  const abstThreshold = sess.abstention_threshold || 0.0;

  const session_results = await runSet(sess, dsp, channels, nSamples, rate, abstThreshold, sess.session_windows || []);
  const pressure_results = await runSet(sess, dsp, channels, nSamples, rate, abstThreshold, sess.pressure_windows || []);

  return { session_results, pressure_results };
};

window.__ready__ = true;
