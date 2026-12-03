"""
feedback_stabilizer_m45.py
M4.5 — MIMO Small-Gain / Generalized Nyquist Feedback-Stabilized Causal Controller
for AAS-Bar Acoustic Research V4.1 Phase C.

Directly solves the Phase B NO-GO acoustic feedback howling discovery WITHOUT hiding feedback:
  1. Computes exact MIMO closed-loop return matrix L(f) = F_res(f) @ W(f) in C^{R x R}
     across all frequencies f in [0, fs/2].
  2. Computes MIMO spectral norm sigma_max(L(f)) and MIMO stability gain margin:
         GM_MIMO = -20 * log10( max_f sigma_max(L(f)) )  [dB]
     (Explicitly MIMO singular-value small-gain margin — NEVER SISO margin!)
  3. Solves Feedback-Stabilized Causal Multichannel Wiener FIR by selecting optimal ridge
     regularization lambda + optional uniform loop-gain scaling strictly guaranteeing:
         max_f sigma_max(F_res(f) @ W(f)) <= gamma_max  (default 0.50 => >= 6.02 dB MIMO margin)
  4. Compares TWO physical reference architectures on identical rooms:
     (a) Interior ref mic (hard un-isolated 5% & 15% feedback stress — same case that howled in Phase B)
     (b) Exterior glass-isolated ref mic (physical 18 dB door/glass isolation + 5% FBN residual)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.signal as signal

from src.dsp.causal_wiener_m4 import (
    _accumulate_exact_gram_fft,
    _design_modal_bandpass,
    apply_effective_secondary_chain,
    evaluate_causal_wiener_scenario,
)
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


def compute_mimo_nyquist_stability_margin(
    W: np.ndarray,
    F_fb: np.ndarray,
    fs_sim: int,
    nfft: int = 1024,
) -> dict[str, Any]:
    """
    Compute exact MIMO Small-Gain / Generalized Nyquist stability metrics for closed-loop
    return matrix L(f) = F_fb(f) @ W(f) of shape (K_f, R, R).

    Parameters
    ----------
    W    : (B, R, L_w) causal controller FIR
    F_fb : (R, B, L_fb) causal residual feedback path (including ref band-limiter)
    """
    W_f = np.fft.rfft(W, n=nfft, axis=2)          # (B, R, K_f)
    F_f = np.fft.rfft(F_fb, n=nfft, axis=2)       # (R, B, K_f)
    freqs = np.fft.rfftfreq(nfft, d=1.0 / fs_sim)

    # L[k, r1, r2] = sum_b F_f[r1, b, k] * W_f[b, r2, k]
    L_mat = np.einsum("rbk,bqk->krq", F_f, W_f)   # (K_f, R, R)

    sv_max = np.zeros(freqs.size, dtype=np.float64)
    eig_rad = np.zeros(freqs.size, dtype=np.float64)
    for k in range(freqs.size):
        s = np.linalg.svd(L_mat[k], compute_uv=False)
        sv_max[k] = float(s[0]) if s.size else 0.0
        eigs = np.linalg.eigvals(L_mat[k])
        eig_rad[k] = float(np.max(np.abs(eigs))) if eigs.size else 0.0

    peak_idx = int(np.argmax(sv_max))
    peak_sv = float(sv_max[peak_idx])
    peak_eig = float(np.max(eig_rad))
    mimo_gm_db = float(-20.0 * np.log10(max(peak_sv, 1e-12)))

    return {
        "peak_mimo_singular_value": round(peak_sv, 5),
        "peak_spectral_radius": round(peak_eig, 5),
        "peak_freq_hz": round(float(freqs[peak_idx]), 2),
        "mimo_gain_margin_db": round(mimo_gm_db, 2),
        "small_gain_stable": bool(peak_sv < 1.0),
        "freqs_hz": freqs,
        "sv_max_curve": sv_max,
    }


def fit_feedback_stabilized_wiener_fir(
    x_ref_train: np.ndarray,
    d_ctrl_train: np.ndarray,
    G_ctrl_eff: np.ndarray,
    F_fb_design: np.ndarray,
    fir_len: int,
    reg_lambda_grid: list[float],
    fs_sim: int,
    max_mimo_loop_gain: float = 0.50,
    band_hz: tuple[float, float] = (80.0, 250.0),
    q_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Solve Causal Multichannel Wiener FIR subject to strict MIMO Small-Gain stability:
        max_f sigma_max( F_fb_design(f) @ W(f) ) <= max_mimo_loop_gain  (default 0.50 => >= 6 dB GM).

    Evaluates the entire `reg_lambda_grid` from a single exact SVD/eigendecomposition of the
    filtered-X Gram matrix, choosing the best internal-validation controller that strictly
    satisfies the MIMO small-gain margin (with exact norm back-off if even the largest lambda
    exceeds `max_mimo_loop_gain`).
    """
    R, N_tr = x_ref_train.shape
    M_c, B, L_rir = G_ctrl_eff.shape
    P = B * R * fir_len

    if q_weights is None:
        q = np.full(M_c, 1.0 / M_c, dtype=np.float64)
    else:
        q = np.asarray(q_weights, dtype=np.float64).ravel()
        q = q / np.sum(q)

    sos_bp = _design_modal_bandpass(fs_sim, band_hz=band_hz)
    d_bp = signal.sosfilt(sos_bp, d_ctrl_train, axis=1)

    warmup = min(L_rir + fir_len, N_tr // 5)
    split_idx = warmup + int(0.80 * (N_tr - warmup))

    A_fit = np.zeros((P, P), dtype=np.float64)
    b_fit = np.zeros(P, dtype=np.float64)
    A_val = np.zeros((P, P), dtype=np.float64)
    b_val = np.zeros(P, dtype=np.float64)
    d_val_energy = 0.0

    nfft_tr = 1 << int(np.ceil(np.log2(N_tr + L_rir - 1)))
    X_ref_f = np.fft.rfft(x_ref_train, n=nfft_tr, axis=1)
    G_ctrl_f = np.fft.rfft(G_ctrl_eff, n=nfft_tr, axis=2)

    for m in range(M_c):
        xf_raw = np.fft.irfft(
            G_ctrl_f[m, :, None, :] * X_ref_f[None, :, :], n=nfft_tr, axis=2
        )[:, :, :N_tr].reshape(B * R, N_tr)
        xf_flat = signal.sosfilt(sos_bp, xf_raw, axis=1)

        _accumulate_exact_gram_fft(A_fit, b_fit, xf_flat, d_bp[m], warmup, split_idx, fir_len, float(q[m]))
        _accumulate_exact_gram_fft(A_val, b_val, xf_flat, d_bp[m], split_idx, N_tr, fir_len, float(q[m]))
        d_val_m = d_bp[m, split_idx:N_tr]
        d_val_energy += float(q[m]) * float(np.dot(d_val_m, d_val_m))

    A_fit = 0.5 * (A_fit + A_fit.T)
    eigvals, eigvecs = np.linalg.eigh(A_fit)
    eigvals = np.maximum(eigvals, 0.0)
    scale_trace = max(float(np.mean(eigvals)), 1e-18)
    vt_b = eigvecs.T @ b_fit

    best_stable_obj = float("inf")
    best_stable_w = None
    best_stable_lam = None
    best_stable_margin = None
    fallback_w = None
    fallback_lam = None
    fallback_sv = float("inf")

    for lam_rel in sorted(reg_lambda_grid):
        lam_abs = float(lam_rel) * scale_trace
        w_cand = -(eigvecs @ (vt_b / (eigvals + lam_abs)))
        W_3d = w_cand.reshape((B, R, fir_len))
        stab = compute_mimo_nyquist_stability_margin(W_3d, F_fb_design, fs_sim)

        if stab["peak_mimo_singular_value"] < fallback_sv:
            fallback_sv = stab["peak_mimo_singular_value"]
            fallback_w = w_cand
            fallback_lam = float(lam_rel)

        if stab["peak_mimo_singular_value"] <= max_mimo_loop_gain:
            val_obj = d_val_energy + 2.0 * float(np.dot(b_val, w_cand)) + float(w_cand @ (A_val @ w_cand))
            if val_obj < best_stable_obj:
                best_stable_obj = val_obj
                best_stable_w = w_cand
                best_stable_lam = float(lam_rel)
                best_stable_margin = stab

    backoff_applied = False
    if best_stable_w is not None:
        W_opt = best_stable_w.reshape((B, R, fir_len))
        lam_chosen = best_stable_lam
        stab_final = best_stable_margin
    else:
        # Exact proportional back-off to strictly satisfy MIMO small-gain margin
        backoff_applied = True
        W_fb = fallback_w.reshape((B, R, fir_len))  # type: ignore[union-attr]
        scale_down = max_mimo_loop_gain / max(fallback_sv, 1e-12)
        W_opt = W_fb * scale_down
        lam_chosen = fallback_lam
        stab_final = compute_mimo_nyquist_stability_margin(W_opt, F_fb_design, fs_sim)

    return {
        "W": W_opt,
        "best_lambda_rel": lam_chosen,
        "backoff_applied": backoff_applied,
        "mimo_stability": {
            "peak_mimo_singular_value": stab_final["peak_mimo_singular_value"],  # type: ignore[index]
            "peak_spectral_radius": stab_final["peak_spectral_radius"],          # type: ignore[index]
            "peak_freq_hz": stab_final["peak_freq_hz"],                          # type: ignore[index]
            "mimo_gain_margin_db": stab_final["mimo_gain_margin_db"],            # type: ignore[index]
            "small_gain_stable": stab_final["small_gain_stable"],                # type: ignore[index]
        },
    }


def evaluate_feedback_stabilized_scenario(
    scene_rirs: dict[str, Any],
    speaker: SpeakerDigitalTwinV2,
    source_audio_sim: np.ndarray,
    train_samples: int,
    eval_samples: int,
    fir_len: int = 64,
    dsp_loop_delay_us: float = 100.0,
    adc_dac_antialias_us: float = 250.0,
    reg_lambda_grid: list[float] | None = None,
    ref_snr_db: float = 40.0,
    fb_residual_gain: float = 0.05,
    exterior_glass_isolation_db: float = 0.0,
    max_mimo_loop_gain: float = 0.50,
    band_hz: tuple[float, float] = (80.0, 250.0),
    plant_mismatch_seed: int | None = None,
    dropout_bar_idx: int | None = None,
    precomputed_W: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Fit & evaluate MIMO Nyquist-stabilized causal Wiener FIR under realistic closed-loop
    acoustic feedback (either un-isolated interior ref `exterior_glass_isolation_db=0` or
    physically isolated exterior ref `exterior_glass_isolation_db=18 dB`).
    """
    if reg_lambda_grid is None:
        reg_lambda_grid = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0]

    fs_sim = int(scene_rirs["fs_sim"])
    L_rir = int(scene_rirs["L_rir"])
    total_delay_us = float(dsp_loop_delay_us + adc_dac_antialias_us)
    # Effective physical feedback gain after glass isolation + FBN residual
    eff_fb_gain = float(fb_residual_gain * (10.0 ** (-exterior_glass_isolation_db / 20.0)))

    G_ctrl_eff, _ = apply_effective_secondary_chain(scene_rirs["bar_to_ctrl"], speaker, total_delay_us, fs_sim)
    G_ref_eff, _ = apply_effective_secondary_chain(scene_rirs["bar_to_ref"], speaker, total_delay_us, fs_sim)

    sos_ref_lim = signal.butter(4, [40.0 / (fs_sim / 2.0), 450.0 / (fs_sim / 2.0)], btype="bandpass", output="sos")
    fb_len = min(L_rir, 64)
    # Design conservative feedback envelope (1.25x nominal feedback for margin against plant drift!)
    F_fb_actual = signal.sosfilt(sos_ref_lim, eff_fb_gain * G_ref_eff[:, :, :fb_len], axis=2)
    F_fb_design = 1.25 * F_fb_actual

    if precomputed_W is None:
        N_tot = train_samples + eval_samples
        src = np.asarray(source_audio_sim[:N_tot], dtype=np.float64)
        R = scene_rirs["prim_to_ref"].shape[0]
        M_c = scene_rirs["prim_to_ctrl"].shape[0]
        x_ref_clean = np.array([signal.oaconvolve(src, scene_rirs["prim_to_ref"][r])[:N_tot] for r in range(R)])
        d_ctrl = np.array([signal.oaconvolve(src, scene_rirs["prim_to_ctrl"][m])[:N_tot] for m in range(M_c)])

        rng_n = np.random.default_rng(20261202)
        ref_rms = float(np.sqrt(np.mean(x_ref_clean ** 2)))
        x_ref_meas = x_ref_clean + rng_n.standard_normal(x_ref_clean.shape) * (ref_rms * 10.0 ** (-ref_snr_db / 20.0))
        x_ref_ctrl = signal.sosfilt(sos_ref_lim, x_ref_meas, axis=1)

        fit_res = fit_feedback_stabilized_wiener_fir(
            x_ref_ctrl[:, :train_samples],
            d_ctrl[:, :train_samples],
            G_ctrl_eff,
            F_fb_design,
            fir_len=fir_len,
            reg_lambda_grid=reg_lambda_grid,
            fs_sim=fs_sim,
            max_mimo_loop_gain=max_mimo_loop_gain,
            band_hz=band_hz,
        )
        W_stab = fit_res["W"]
        stab_actual = compute_mimo_nyquist_stability_margin(W_stab, F_fb_actual, fs_sim)
    else:
        W_stab = precomputed_W
        fit_res = {"best_lambda_rel": None, "backoff_applied": None}
        stab_actual = compute_mimo_nyquist_stability_margin(W_stab, F_fb_actual, fs_sim)

    ev = evaluate_causal_wiener_scenario(
        scene_rirs=scene_rirs,
        speaker=speaker,
        source_audio_sim=source_audio_sim,
        train_samples=train_samples,
        eval_samples=eval_samples,
        fir_len=fir_len,
        dsp_loop_delay_us=dsp_loop_delay_us,
        adc_dac_antialias_us=adc_dac_antialias_us,
        band_hz=band_hz,
        ref_snr_db=ref_snr_db,
        acoustic_feedback_residual_gain=eff_fb_gain,
        plant_mismatch_seed=plant_mismatch_seed,
        dropout_bar_idx=dropout_bar_idx,
        precomputed_W=W_stab,
    )
    ev["m45_fit"] = {
        "best_lambda_rel": fit_res["best_lambda_rel"],
        "backoff_applied": fit_res["backoff_applied"],
        "effective_fb_gain": round(eff_fb_gain, 5),
        "exterior_glass_isolation_db": exterior_glass_isolation_db,
        "mimo_gain_margin_db": stab_actual["mimo_gain_margin_db"],
        "peak_mimo_singular_value": stab_actual["peak_mimo_singular_value"],
        "peak_spectral_radius": stab_actual["peak_spectral_radius"],
        "peak_freq_hz": stab_actual["peak_freq_hz"],
        "small_gain_stable": stab_actual["small_gain_stable"],
    }
    return ev
