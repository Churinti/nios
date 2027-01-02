use std::fs;
use std::path::PathBuf;

use nios_dsp::{channels, ea, InputUnit, NeuralDsp};

fn data_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("tests")
        .join("data")
        .join("wasm_reference")
}

fn read_npy_f64(path: &std::path::Path) -> (Vec<usize>, Vec<f64>) {
    let bytes = fs::read(path).expect("read npy");
    assert_eq!(&bytes[0..6], b"\x93NUMPY");
    let major = bytes[6];
    let (header_len, data_off) = if major == 1 {
        let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        (hl, 10 + hl)
    } else {
        let hl = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        (hl, 12 + hl)
    };
    let header = std::str::from_utf8(&bytes[data_off - header_len..data_off]).expect("header");
    let shape_start = header.find("'shape':").expect("shape");
    let rest = &header[shape_start..];
    let open = rest.find('(').unwrap();
    let close = rest.find(')').unwrap();
    let inside = &rest[open + 1..close];
    let mut shape = Vec::new();
    for part in inside.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        shape.push(p.parse::<usize>().expect("shape int"));
    }
    assert!(
        header.contains("f8") || header.contains("float64"),
        "not float64: {}",
        header
    );
    let mut out = Vec::new();
    let mut i = data_off;
    while i + 8 <= bytes.len() {
        let v = f64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        out.push(v);
        i += 8;
    }
    (shape, out)
}

#[test]
fn inv_wasm_01_whitened_parity() {
    let dir = data_dir();
    let (w_shape, w_flat) = read_npy_f64(&dir.join("whitener_matrix.npy"));
    assert_eq!(w_shape, vec![7, 7]);
    let mut matrix = [0.0f64; 49];
    matrix.copy_from_slice(&w_flat[..49]);

    let (raw_shape, raw_v) = read_npy_f64(&dir.join("raw_window_v.npy"));
    assert_eq!(raw_shape, vec![7, 1001]);
    let n_samples = raw_shape[1];
    let (exp_shape, exp_v) = read_npy_f64(&dir.join("whitened_window_v.npy"));
    assert_eq!(exp_shape, vec![7, 1001]);
    let got_v = ea::apply(&matrix, &raw_v, 1e6, n_samples).expect("apply v");
    let mut maxrel = 0.0f64;
    for (g, e) in got_v.iter().zip(exp_v.iter()) {
        let r = if e.abs() > 0.0 {
            (g - e).abs() / e.abs()
        } else {
            (g - e).abs()
        };
        if r > maxrel {
            maxrel = r;
        }
    }
    assert!(maxrel <= 1e-6, "V path maxrel {} > 1e-6", maxrel);

    let (_, raw_uv) = read_npy_f64(&dir.join("raw_window_uv.npy"));
    let (_, exp_uv) = read_npy_f64(&dir.join("whitened_window_uv.npy"));
    let got_uv = ea::apply(&matrix, &raw_uv, 1.0, n_samples).expect("apply uv");
    let mut maxrel2 = 0.0f64;
    for (g, e) in got_uv.iter().zip(exp_uv.iter()) {
        let r = if e.abs() > 0.0 {
            (g - e).abs() / e.abs()
        } else {
            (g - e).abs()
        };
        if r > maxrel2 {
            maxrel2 = r;
        }
    }
    assert!(maxrel2 <= 1e-6, "uV path maxrel {} > 1e-6", maxrel2);
}

#[test]
fn inv_wasm_02_determinism() {
    let dir = data_dir();
    let (_, w_flat) = read_npy_f64(&dir.join("whitener_matrix.npy"));
    let mut matrix = [0.0f64; 49];
    matrix.copy_from_slice(&w_flat[..49]);
    let (_, raw_v) = read_npy_f64(&dir.join("raw_window_v.npy"));
    let w1 = ea::apply(&matrix, &raw_v, 1e6, 1001).unwrap();
    let w2 = ea::apply(&matrix, &raw_v, 1e6, 1001).unwrap();
    for (a, b) in w1.iter().zip(w2.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn inv_wasm_03_fail_closed() {
    let dir = data_dir();
    let (_, w_flat) = read_npy_f64(&dir.join("whitener_matrix.npy"));
    let bytes: Vec<u8> = w_flat.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut dsp = NeuralDsp::new(&[0u8; 10], InputUnit::Volt, 1001);
    let buf = vec![0.0f32; 7 * 1001];
    assert!(dsp.process_window(&buf, 250.0).is_err());

    let mut dsp = NeuralDsp::new(&bytes, InputUnit::Volt, 1001);
    assert!(dsp.process_window(&[0.0f32; 10], 250.0).is_err());

    let mut dsp = NeuralDsp::new(&bytes, InputUnit::Volt, 1001).with_channels(vec!["X".into(); 7]);
    assert!(dsp.process_window(&vec![0.0f32; 7 * 1001], 250.0).is_err());

    // Eigenvalue gate: an all-zero window whitens to zero covariance, whose
    // eigenvalues (0) fall below poly_lo -> EigenvalueOutOfRange.
    let mut dsp = NeuralDsp::new(&bytes, InputUnit::Volt, 1001);
    dsp.set_poly_bounds(0.03979787963684565, 23.226540512396692);
    let err = dsp
        .process_window(&vec![0.0f32; 7 * 1001], 250.0)
        .unwrap_err();
    assert_eq!(err.0, "EigenvalueOutOfRange");
}

#[test]
fn inv_wasm_04_buffer() {
    let dir = data_dir();
    let (_, w_flat) = read_npy_f64(&dir.join("whitener_matrix.npy"));
    let bytes: Vec<u8> = w_flat.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut dsp = NeuralDsp::new(&bytes, InputUnit::Volt, 1001);
    assert!(!dsp.window_ready());
    for i in 0..1001 {
        let sample = vec![0.0f32; 7];
        dsp.push_sample(&sample).expect("push");
        if i < 1000 {
            assert!(!dsp.window_ready());
        }
    }
    assert!(dsp.window_ready());
    let w = dsp.window().expect("window");
    assert_eq!(w.len(), 7 * 1001);
}

#[test]
fn inv_wasm_channels_routing() {
    let channels = vec![
        "C4".to_string(),
        "C3".to_string(),
        "Cz".to_string(),
        "FC4".to_string(),
        "FC3".to_string(),
        "CP4".to_string(),
        "CP3".to_string(),
    ];
    let idx = channels::route(&channels).expect("route");
    assert_eq!(idx[0], 1);
    assert_eq!(idx[1], 0);
}

#[test]
fn inv_wasm_input_unit_scale() {
    assert_eq!(InputUnit::Volt.scale(), 1e6);
    assert_eq!(InputUnit::Microvolt.scale(), 1.0);
    // 10 uV = 1e-5 V
    let v = 1e-5_f64;
    let uv = v * InputUnit::Volt.scale();
    assert_eq!(uv, 10.0);
}

#[test]
fn inv_wasm_static_ea() {
    // Frozen W applied as matrix multiply; parity with whitened vectors.
    let dir = data_dir();
    let (_, w_flat) = read_npy_f64(&dir.join("whitener_matrix.npy"));
    let mut matrix = [0.0f64; 49];
    matrix.copy_from_slice(&w_flat[..49]);
    let (_, raw_v) = read_npy_f64(&dir.join("raw_window_v.npy"));
    let (_, exp_v) = read_npy_f64(&dir.join("whitened_window_v.npy"));
    let got = ea::apply(&matrix, &raw_v, 1e6, 1001).unwrap();
    for (g, e) in got.iter().zip(exp_v.iter()) {
        assert!((g - e).abs() <= 1e-6 * e.abs().max(1.0));
    }
}
