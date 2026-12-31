"""Digital twin generation (P9)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pyriemann.geometry.base import invsqrtm, sqrtm  # type: ignore[import-untyped]
from pyriemann.geometry.tangentspace import (  # type: ignore[import-untyped]
    tangent_space,
    untangent_space,
)
from sklearn.covariance import LedoitWolf

from .metrics import log_euclidean_distance as log_euclid_dist
from .profile import DigitalTwinProfile


def _band_covariance(trial: np.ndarray[Any, Any], sr: float, lo: float, hi: float) -> np.ndarray[Any, Any]:
    _, n_samples = trial.shape
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    spectrum = np.fft.rfft(trial, axis=1)
    mask = (freqs >= lo) & (freqs < hi)
    if not mask.any():
        return np.cov(trial)
    # Zero out non-band frequencies.
    filt = np.fft.irfft(spectrum * mask[None, :], n=n_samples, axis=1)
    return np.cov(filt)


def _band_filter(signal: np.ndarray[Any, Any], sr: float, lo: float, hi: float) -> np.ndarray[Any, Any]:
    n_samples = signal.shape[1]
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sr)
    spectrum = np.fft.rfft(signal, axis=1)
    mask = (freqs >= lo) & (freqs < hi)
    return np.fft.irfft(spectrum * mask[None, :], n=n_samples, axis=1)




def _make_spd(m: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    m = np.asarray(m, dtype=float)
    if m.ndim != 2:
        m = np.atleast_2d(m)
    m = (m + m.T) / 2.0
    mean_diag = float(np.mean(np.abs(np.diag(m)))) if m.shape[0] else 1.0
    eps = max(1e-15, 1e-12 * mean_diag)
    m = m + np.eye(m.shape[0]) * eps
    return m


def mean_preserving_factor(
    M: np.ndarray[Any, Any],
    Sigma: np.ndarray[Any, Any],
    rng: np.random.Generator,
    n_ref: int = 20000,
) -> np.ndarray[Any, Any]:
    """Compute G such that E[G exp(s) G^T] approximates M."""
    s = rng.multivariate_normal(np.zeros(len(Sigma)), np.asarray(Sigma, dtype=float), size=n_ref)
    E = np.mean(untangent_space(s, np.eye(len(M))), axis=0)
    E = (E + E.T) / 2.0
    E = _make_spd(E)
    M = _make_spd(M)
    return np.asarray(sqrtm(M) @ invsqrtm(E), dtype=float)


def sample_class_band_cov(
    G: np.ndarray[Any, Any],
    Sigma: np.ndarray[Any, Any],
    n: int,
    rng: np.random.Generator,
) -> list[np.ndarray[Any, Any]]:
    s = rng.multivariate_normal(np.zeros(len(Sigma)), np.asarray(Sigma, dtype=float), size=int(n))
    out: list[np.ndarray[Any, Any]] = []
    for i in range(int(n)):
        c = G @ untangent_space(s[i], np.eye(len(G))) @ G.T
        out.append(_make_spd(c))
    return out


def _color_to_band(
    rng: np.random.Generator,
    target_cov: np.ndarray[Any, Any],
    sr: float,
    lo: float,
    hi: float,
    n_samples: int,
    n_ch: int,
) -> np.ndarray[Any, Any]:
    """Generate a band-limited signal whose band covariance approximates target_cov."""
    w = rng.normal(size=(n_ch, n_samples))
    filt = _band_filter(w, sr, lo, hi)
    fcov = _make_spd(np.cov(filt))
    tcov = _make_spd(target_cov)
    wf, vf = np.linalg.eigh(fcov)
    wt, vt = np.linalg.eigh(tcov)
    wf = np.clip(wf, 1e-30, None)
    wt = np.clip(wt, 1e-30, None)
    a = (vt * np.sqrt(wt)) @ vt.T @ (vf * (1.0 / np.sqrt(wf))) @ vf.T
    return np.asarray(a @ filt, dtype=float)


@dataclass
class DigitalTwin:
    profile: DigitalTwinProfile = field(default_factory=DigitalTwinProfile)

    @classmethod
    def fit(
        cls,
        epochs: np.ndarray[Any, Any],
        labels: list[Any],
        channels: list[str],
        sampling_rate: float,
        bands: list[list[float]] | None = None,
        fit_split: str = "",
        seed: int = 42,
    ) -> DigitalTwin:
        epochs = np.asarray(epochs, dtype=float)
        if bands is None:
            bands = [[8.0, 13.0], [13.0, 30.0]]
        classes = sorted(set(labels), key=lambda x: str(x))
        covs: dict[str, Any] = {}
        disps: dict[str, Any] = {}
        tangent_disps: dict[str, Any] = {}
        mean_preserving: dict[str, Any] = {}
        means: dict[str, Any] = {}
        n_ch = len(channels)
        rng = np.random.default_rng(seed)
        for c in classes:
            idx = [i for i, lab in enumerate(labels) if lab == c]
            ce = epochs[idx]
            band_covs = []
            band_disps = []
            band_tangent = []
            band_mp = []
            for band in bands:
                lo, hi = float(band[0]), float(band[1])
                bs = [_band_covariance(t, sampling_rate, lo, hi) for t in ce]
                mc = np.mean(bs, axis=0)
                ds = [log_euclid_dist(b, mc) for b in bs]
                band_covs.append(mc.tolist())
                band_disps.append(float(np.mean(ds)))
                d = n_ch * (n_ch + 1) // 2
                if len(bs) >= 2:
                    try:
                        s_mat = tangent_space(np.asarray(bs, dtype=float), mc)
                        sigma = LedoitWolf().fit(np.asarray(s_mat, dtype=float)).covariance_
                        sigma = np.asarray(sigma, dtype=float)
                        if sigma.shape != (d, d):
                            sigma = np.zeros((d, d))
                        else:
                            sigma = sigma * 0.7
                    except Exception:
                        sigma = np.zeros((d, d))
                else:
                    sigma = np.zeros((d, d))
                band_tangent.append(sigma.tolist())
                # mean-preserving factor (only if tangent sigma valid)
                if sigma.shape == (d, d) and np.any(sigma != 0):
                    try:
                        G = mean_preserving_factor(mc, sigma, rng)
                        band_mp.append(np.asarray(G, dtype=float).tolist())
                    except Exception:
                        band_mp.append(np.eye(n_ch).tolist())
                else:
                    band_mp.append(np.eye(n_ch).tolist())
            covs[str(c)] = band_covs
            disps[str(c)] = band_disps
            tangent_disps[str(c)] = band_tangent
            mean_preserving[str(c)] = band_mp
            means[str(c)] = np.mean(ce, axis=(0, 2)).tolist()
        prof = DigitalTwinProfile(
            channels=list(channels),
            sampling_rate=float(sampling_rate),
            bands_hz=[list(b) for b in bands],
            class_band_covariances=covs,
            class_band_dispersion=disps,
            class_band_tangent_dispersion=tangent_disps,
            class_band_mean_preserving=mean_preserving,
            class_means=means,
            fit_split=fit_split,
            n_trials_fit=len(labels),
            seed=int(seed),
            evidence_class="synthetic",
            contains_raw_signal=False,
        )
        return cls(profile=prof)

    def generate(
        self,
        n_trials: int,
        label: Any,
        seed: int | None = None,
        n_samples: int | None = None,
    ) -> np.ndarray[Any, Any]:
        prof = self.profile
        seed = prof.seed if seed is None else seed
        rng = np.random.default_rng(seed)
        key = str(label)
        band_covs = prof.class_band_covariances.get(key)
        bands = prof.bands_hz or [[8.0, 13.0], [13.0, 30.0]]
        n_ch = len(prof.channels)
        td = prof.class_band_tangent_dispersion
        tangent_list = td.get(key) if isinstance(td, dict) else None
        scalar_disps = prof.class_band_dispersion.get(key) if isinstance(prof.class_band_dispersion, dict) else []
        mean = np.asarray(prof.class_means.get(key, np.zeros(n_ch)), dtype=float)
        if mean.ndim != 1:
            mean = np.ravel(mean)[:n_ch]
        if n_samples is None:
            n_samples = int(prof.sampling_rate)
        sr = float(prof.sampling_rate)

        target_covs: list[np.ndarray[Any, Any]] = []
        for bi, _band in enumerate(bands):
            if band_covs and bi < len(band_covs) and band_covs[bi] is not None:
                c = np.asarray(band_covs[bi], dtype=float)
            else:
                c = np.eye(n_ch)
            target_covs.append(_make_spd(c))

        # Precompute sampled target cov per trial per band.
        # anisotropic: sample tangent vectors, center them, untangent.
        sampled_targets: list[list[np.ndarray[Any, Any]]] = [[] for _ in bands]
        for bi, _band in enumerate(bands):
            use_tangent = (
                isinstance(tangent_list, list)
                and bi < len(tangent_list)
                and tangent_list[bi] is not None
            )
            sigma = None
            if use_tangent:
                sigma = np.asarray(tangent_list[bi], dtype=float)  # type: ignore
                d = n_ch * (n_ch + 1) // 2
                if sigma.shape != (d, d) or not np.any(sigma != 0):
                    use_tangent = False
            if use_tangent:
                assert sigma is not None
                M = target_covs[bi]
                Sigma = np.asarray(sigma, dtype=float)
                mp_list = prof.class_band_mean_preserving.get(key) if isinstance(prof.class_band_mean_preserving, dict) else None
                G = None
                if isinstance(mp_list, list) and bi < len(mp_list) and mp_list[bi] is not None:
                    G = np.asarray(mp_list[bi], dtype=float)
                if G is None or G.shape != (n_ch, n_ch):
                    try:
                        G = mean_preserving_factor(M, Sigma, rng)
                    except Exception:
                        G = np.eye(n_ch)
                try:
                    cs = sample_class_band_cov(G, Sigma, int(n_trials), rng)
                    sampled_targets[bi].extend(cs)
                except Exception:
                    s_vecs = np.asarray(
                        [rng.multivariate_normal(np.zeros(Sigma.shape[0]), Sigma) for _ in range(int(n_trials))],
                        dtype=float,
                    )
                    if int(n_trials) >= 2:
                        s_vecs = s_vecs - s_vecs.mean(axis=0, keepdims=True)
                    for j in range(int(n_trials)):
                        try:
                            c = untangent_space(s_vecs[j], M)
                            c = _make_spd(c)
                        except Exception:
                            c = M.copy()
                        sampled_targets[bi].append(c)
            else:
                for _ in range(int(n_trials)):
                    disp_bi = 0.0
                    if isinstance(scalar_disps, list) and bi < len(scalar_disps) and scalar_disps[bi] is not None:
                        disp_bi = float(scalar_disps[bi])
                    tcov2 = target_covs[bi].copy()
                    if disp_bi > 0:
                        w, v = np.linalg.eigh(tcov2)
                        noise = rng.normal(0.0, disp_bi, size=w.shape)
                        w_t = np.clip(w * (1.0 + noise), 1e-30, None)
                        tcov2 = _make_spd((v * w_t) @ v.T)
                    sampled_targets[bi].append(tcov2)

        trials: list[np.ndarray[Any, Any]] = []
        for ti in range(int(n_trials)):
            signal = np.zeros((n_ch, n_samples), dtype=float)
            for bi, band in enumerate(bands):
                lo, hi = float(band[0]), float(band[1])
                comp = _color_to_band(rng, sampled_targets[bi][ti], sr, lo, hi, n_samples, n_ch)
                signal = signal + comp
            signal = signal + mean[:, None]
            trials.append(np.asarray(signal, dtype=float))
        return np.asarray(trials, dtype=float)

    def generate_trials(self, n_trials: int, label: Any, seed: int | None = None) -> np.ndarray[Any, Any]:
        return self.generate(n_trials, label, seed)


def generate_twin_signal(
    profile: DigitalTwinProfile,
    n_trials: int,
    label: Any,
    seed: int | None = None,
    n_samples: int | None = None,
) -> np.ndarray[Any, Any]:
    return DigitalTwin(profile=profile).generate(n_trials, label, seed, n_samples)
