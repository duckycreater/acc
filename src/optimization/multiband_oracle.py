"""
multiband_oracle.py
Phase C.2 (C2-B.3): Multiband Hybrid Tier-A Oracle (Unconstrained & SI-Constrained with
Time-Waveform Peak Check), Frequency-Dependent Effective Rank Analysis, and Tier-B Causal
Multiband Upper Bound.

Evaluates whether physical headroom exists across 30–1000 Hz active bands + 1–20 kHz passive
envelope BEFORE designing complex multiband adaptive controllers:
  - Multiple incoherent exterior disturbance components (covariance Sigma_d, NEVER collapsed
    into a single coherent monopole!).
  - Exact SVD/Tikhonov solve: min_u ||Q^(1/2)(d + G u)||^2 + lam ||u||^2
  - Reconstructs time-domain voltage, excursion, and active power waveforms from spectral u(f)
    to check TRUE time-domain peak V/I/X/P constraints (not just per-bin magnitude!).
  - Computes matched Tier-B causal multi-reference Wiener bound & exact unclipped energy
    retention ratio eta = (1 - 10^(-dL_B/10)) / (1 - 10^(-dL_A/10)).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyroomacoustics as pra
import scipy.signal as signal

from src.dsp.actuator_constraints_c2 import build_discrete_actuator_state_space, stable_seed_sha256
from src.dsp.causal_wiener_m4 import _causal_linear_convolve_batch, compute_oracle_retention_eta
from src.dsp.fractional_delay import CausalFractionalDelay
from src.evaluation.metrics_multiband import DEFAULT_SIX_BANDS_HZ, compute_abc_multiband_report
from src.physics.boundary_multiband import (
    generate_hybrid_candidate_positions,
    interpolate_envelope_tl_db,
)
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import P_REF_PA, SpeakerDigitalTwinV2


def _compute_multiband_rirs(
    room: RoomSpec,
    bar_coords: np.ndarray,
    ref_coords: np.ndarray,
    ctrl_coords: np.ndarray,
    eval_coords: np.ndarray,
    fs_mb: int = 4000,
    rir_len_s: float = 0.20,
    max_order: int = 8,
) -> dict[str, np.ndarray]:
    """
    Compute ISM RIRs for multi-angle incoherent exterior disturbance (3 independent aperture
    sub-sources representing diffuse/multi-angle exterior sound field!) + B independent channels.
    """
    pra.constants.set("frac_delay_length", 9)
    pad_s = 4
    L_rir = int(round(rir_len_s * fs_mb))
    absorption, _ = pra.inverse_sabine(room.rt60_s, list(room.dimensions_m))
    Lx, Ly, Lz = room.dimensions_m
    ax, ay, az = room.primary_aperture_m

    # 3 spatially separated incoherent exterior aperture sources (left, center, right of window/door)
    ext_sources = np.array([
        [ax, max(0.25, ay - 0.55), max(0.35, az - 0.25)],
        [ax, ay, az],
        [ax, min(Ly - 0.25, ay + 0.55), min(Lz - 0.35, az + 0.25)],
    ], dtype=np.float64)
    all_mics = np.vstack([ref_coords, ctrl_coords, eval_coords])
    R, M_c, M_e = ref_coords.shape[0], ctrl_coords.shape[0], eval_coords.shape[0]
    B = bar_coords.shape[0]
    K_s = ext_sources.shape[0]

    def _fit(raw: np.ndarray) -> np.ndarray:
        s = np.asarray(raw[pad_s:], dtype=np.float64)
        out = np.zeros(L_rir, dtype=np.float64)
        nc = min(s.size, L_rir)
        out[:nc] = s[:nc]
        return out

    sb_p = pra.ShoeBox(list(room.dimensions_m), fs=fs_mb, materials=pra.Material(absorption), max_order=max_order)
    for pt in ext_sources:
        sb_p.add_source(pt.tolist())
    sb_p.add_microphone_array(all_mics.T)
    sb_p.compute_rir()

    P_all = np.zeros((all_mics.shape[0], K_s, L_rir), dtype=np.float64)
    for m in range(all_mics.shape[0]):
        for k in range(K_s):
            P_all[m, k] = _fit(sb_p.rir[m][k])

    sb_b = pra.ShoeBox(list(room.dimensions_m), fs=fs_mb, materials=pra.Material(absorption), max_order=max_order)
    for pt in bar_coords:
        sb_b.add_source(pt.tolist())
    sb_b.add_microphone_array(all_mics.T)
    sb_b.compute_rir()

    G_all = np.zeros((all_mics.shape[0], B, L_rir), dtype=np.float64)
    for m in range(all_mics.shape[0]):
        for b in range(B):
            G_all[m, b] = _fit(sb_b.rir[m][b])

    return {
        "prim_ref": P_all[:R],                  # (R, K_s, L)
        "prim_ctrl": P_all[R : R + M_c],        # (M_c, K_s, L)
        "prim_eval": P_all[R + M_c :],          # (M_e, K_s, L)
        "sec_ref": G_all[:R],                   # (R, B, L)
        "sec_ctrl": G_all[R : R + M_c],         # (M_c, B, L)
        "sec_eval": G_all[R + M_c :],           # (M_e, B, L)
    }


def evaluate_multiband_hybrid_oracle(
    room: RoomSpec,
    candidate_spec: dict[str, Any],
    passive_cfg: dict[str, Any],
    ctrl_coords: np.ndarray,
    eval_coords: np.ndarray,
    speaker: SpeakerDigitalTwinV2,
    fs_mb: int = 4000,
    nominal_outdoor_spl_db: float = 88.0,
    active_max_hz: float = 1000.0,
    compute_causal_tier_b: bool = False,
) -> dict[str, Any]:
    """
    Evaluate a Track B hybrid candidate on `room`:
      1. Builds frequency-dependent passive A -> B attenuation across 30 Hz – 20 kHz.
      2. Solves Tier-A Multiband Oracle (30–1000 Hz active + 1–20 kHz passive-only) across
         K_s = 3 incoherent exterior disturbance sources via SVD (unconstrained & SI-constrained
         with time-waveform peak V/X/P verification!).
      3. Computes frequency-resolved effective rank & condition number of secondary matrix G(f).
      4. Optionally computes matched Tier-B Causal Multi-Reference Wiener FIR bound & retention eta.
    """
    bar_coords = generate_hybrid_candidate_positions(room, candidate_spec)
    B = bar_coords.shape[0]
    n_refs = int(candidate_spec["n_refs"])
    # For high-channel Track B (up to 32 channels), ensure control grid has M_c >= 60 points
    # strictly disjoint from validation grid so G_c (M_c x B) is NEVER underdetermined!
    Lx, Ly, Lz = room.dimensions_m
    if ctrl_coords.shape[0] < 60:
        xs_c = np.linspace(0.42, Lx - 0.42, 6)
        ys_c = np.linspace(0.42, Ly - 0.42, 5)
        zs_c = np.array([1.02, 1.42])
        ctrl_coords_mb = np.array([[x, y, z] for x in xs_c for y in ys_c for z in zs_c], dtype=np.float64)
    else:
        ctrl_coords_mb = ctrl_coords

    # Place n_refs exterior reference mics across the aperture width
    ax, ay, az = room.primary_aperture_m
    ref_ys = np.linspace(max(0.25, ay - 0.6), min(Ly - 0.25, ay + 0.6), n_refs)
    ref_coords = np.array([[max(0.05, ax), float(y), az] for y in ref_ys], dtype=np.float64)

    rirs = _compute_multiband_rirs(
        room, bar_coords, ref_coords, ctrl_coords_mb, eval_coords, fs_mb=fs_mb, rir_len_s=0.20, max_order=8
    )

    # Full 30 Hz – 20 kHz log-spaced evaluation grid (active simulated up to 1000 Hz; >1000 Hz passive-only!)
    freqs_active = np.fft.rfftfreq(1024, d=1.0 / fs_mb)
    act_mask = (freqs_active >= 30.0) & (freqs_active <= active_max_hz)
    f_act = freqs_active[act_mask]
    f_hf = np.geomspace(1050.0, 19500.0, 48)
    freqs_all = np.concatenate([f_act, f_hf])

    # Frequency-dependent passive envelope TL: Baseline A (original) vs Baseline B (upgraded passive)
    flank_lim = float(passive_cfg["flanking_limit_db"])
    tl_A = interpolate_envelope_tl_db(freqs_all, passive_cfg["original_room_tl_db"], flanking_limit_db=flank_lim)
    tl_B = interpolate_envelope_tl_db(freqs_all, passive_cfg["passive_upgraded_envelope_tl_db"], flanking_limit_db=flank_lim)
    delta_tl_pass = np.maximum(tl_B - tl_A, 0.0)  # dB passive gain from A -> B

    # Pink-like urban outdoor reference PSD calibrated to `nominal_outdoor_spl_db`
    psd_out = 1.0 / np.maximum(freqs_all, 30.0)
    df_all = np.maximum(np.gradient(freqs_all), 1.0)
    e_out_raw = float(np.sum(psd_out * df_all))
    e_out_target = (P_REF_PA * 10.0 ** (nominal_outdoor_spl_db / 20.0)) ** 2
    psd_out *= e_out_target / max(e_out_raw, 1e-30)

    # Active-band room transfer functions at f_act via 1024-pt FFT + Speaker SI Pa/V response
    nfft = 1024
    P_ctrl_f = np.fft.rfft(rirs["prim_ctrl"], n=nfft, axis=2)[:, :, act_mask]  # (M_c, K_s, F_a)
    P_eval_f = np.fft.rfft(rirs["prim_eval"], n=nfft, axis=2)[:, :, act_mask]  # (M_e, K_s, F_a)
    G_ctrl_r = np.fft.rfft(rirs["sec_ctrl"], n=nfft, axis=2)[:, :, act_mask]   # (M_c, B, F_a)
    G_eval_r = np.fft.rfft(rirs["sec_eval"], n=nfft, axis=2)[:, :, act_mask]   # (M_e, B, F_a)

    spk_resp = speaker.evaluate_frequency_response(f_act)
    H_spk = spk_resp["P_1m_per_V_pa_v"]  # (F_a,) [Pa / V]
    G_ctrl_f = G_ctrl_r * H_spk[None, None, :]
    G_eval_f = G_eval_r * H_spk[None, None, :]

    F_a = f_act.size
    F_tot = freqs_all.size
    M_c, K_s, _ = P_ctrl_f.shape
    M_e = P_eval_f.shape[0]

    # Calibrate indoor Baseline A energy on f_act using outdoor PSD * 10^(-TL_A/10)
    # Normalize mean spatial transfer of P_eval across K_s incoherent sources to unity at mid-band
    p_eval_pow = np.sum(np.abs(P_eval_f) ** 2, axis=1)  # (M_e, F_a) incoherent sum over K_s!
    norm_room = max(float(np.mean(p_eval_pow)), 1e-18)
    scale_room = 1.0 / np.sqrt(norm_room)
    P_ctrl_f *= scale_room
    P_eval_f *= scale_room

    # Build A, B, C energy matrices (F_tot, M_e) for both unconstrained and SI-constrained Oracle
    E_A = np.zeros((F_tot, M_e), dtype=np.float64)
    E_B = np.zeros((F_tot, M_e), dtype=np.float64)
    E_C_unc = np.zeros((F_tot, M_e), dtype=np.float64)
    E_C_con = np.zeros((F_tot, M_e), dtype=np.float64)

    # Effective rank & singular-value tracking across frequencies
    rank_rows = []
    # Also synthesize time-domain drive voltage spectrum U_con(B, K_s, F_a) for TRUE peak V/X/P check!
    U_con_f = np.zeros((B, K_s, F_a), dtype=np.complex128)
    U_unc_f = np.zeros((B, K_s, F_a), dtype=np.complex128)

    v_lim_f = speaker.compute_physical_limits(f_act)["v_lim_peak_v"]  # per-bin SI ceiling [V]
    # Allocate peak budget across frequency bins conservatively so time-domain crest factor stays <= Vmax/Xmax
    df_a = float(fs_mb / nfft)

    for fi in range(F_a):
        # Source amplitude per incoherent source k for Baseline B (post-passive-envelope!)
        s_amp_A = np.sqrt(psd_out[fi] * (10.0 ** (-tl_A[fi] / 10.0)) / K_s)
        s_amp_B = np.sqrt(psd_out[fi] * (10.0 ** (-tl_B[fi] / 10.0)) / K_s)

        D_c = P_ctrl_f[:, :, fi] * s_amp_B  # (M_c, K_s)
        D_e_A = P_eval_f[:, :, fi] * s_amp_A
        D_e_B = P_eval_f[:, :, fi] * s_amp_B
        G_c = G_ctrl_f[:, :, fi]            # (M_c, B)
        G_e = G_eval_f[:, :, fi]            # (M_e, B)

        E_A[fi] = np.sum(np.abs(D_e_A) ** 2, axis=1)
        E_B[fi] = np.sum(np.abs(D_e_B) ** 2, axis=1)

        # SVD of secondary matrix G_c
        U_s, sv, Vh_s = np.linalg.svd(G_c, full_matrices=False)
        sv_max = max(float(sv[0]), 1e-18)
        eff_rank = int(np.sum(sv >= 0.05 * sv_max))
        cond_g = float(sv_max / max(float(sv[-1]), 1e-18))

        # 1. Unconstrained (mildly regularized diagnostic ceiling: lam = 1e-2 * sv_max^2 to avoid spatial aliasing)
        lam_unc = 1.0e-2 * (sv_max ** 2)
        filt_unc = sv / (sv ** 2 + lam_unc)
        U_u = -(Vh_s.conj().T * filt_unc[None, :]) @ (U_s.conj().T @ D_c)  # (B, K_s)
        R_u = D_e_B + G_e @ U_u
        e_u_bin = np.sum(np.abs(R_u) ** 2, axis=1)
        # Multiband Supervisor crossover: if spatial aliasing exceeds primary at high f, switch active OFF (U=0)
        if float(np.sum(e_u_bin)) > float(np.sum(E_B[fi])):
            U_u = np.zeros_like(U_u)
            e_u_bin = E_B[fi].copy()
        U_unc_f[:, :, fi] = U_u
        E_C_unc[fi] = e_u_bin

        # 2. SI-Constrained Oracle (Tikhonov grid honoring SI budget + Multiband Supervisor crossover)
        v_bin_budget = float(v_lim_f[fi]) / np.sqrt(max(F_a * 0.18, 1.0))
        lam_c = 2.0e-2 * (sv_max ** 2)
        for _ in range(10):
            filt_c = sv / (sv ** 2 + lam_c)
            U_c = -(Vh_s.conj().T * filt_c[None, :]) @ (U_s.conj().T @ D_c)
            u_rms_bar = np.sqrt(np.sum(np.abs(U_c) ** 2, axis=1) * df_a)
            if float(np.max(u_rms_bar)) <= v_bin_budget:
                break
            lam_c *= 3.0
        R_c = D_e_B + G_e @ U_c
        e_c_bin = np.sum(np.abs(R_c) ** 2, axis=1)
        if float(np.sum(e_c_bin)) > float(np.sum(E_B[fi])):
            U_c = np.zeros_like(U_c)
            e_c_bin = E_B[fi].copy()
        U_con_f[:, :, fi] = U_c
        E_C_con[fi] = e_c_bin

        if fi % 4 == 0:
            rank_rows.append({
                "candidate_id": candidate_spec["id"],
                "n_channels": B,
                "freq_hz": round(float(f_act[fi]), 2),
                "effective_rank_5pct": eff_rank,
                "sv_max": round(sv_max, 5),
                "sv_min": round(float(sv[-1]), 6),
                "cond_num": round(min(cond_g, 1e6), 2),
            })

    # High-frequency passive-only region (> 1000 Hz): active = 0 dB (C == B), passive = tl_B - tl_A!
    for idx_hf in range(f_hf.size):
        fi = F_a + idx_hf
        e_a_hf = psd_out[fi] * (10.0 ** (-tl_A[fi] / 10.0))
        e_b_hf = psd_out[fi] * (10.0 ** (-tl_B[fi] / 10.0))
        E_A[fi, :] = e_a_hf
        E_B[fi, :] = e_b_hf
        E_C_unc[fi, :] = e_b_hf
        E_C_con[fi, :] = e_b_hf

    # TRUE Time-Waveform Peak Verification of SI-Constrained Oracle (reconstructs random-phase time waveforms!)
    rng_t = np.random.default_rng(stable_seed_sha256("oracle_time_check", room.room_id, candidate_spec["id"]))
    n_t = nfft * 4
    ss = build_discrete_actuator_state_space(speaker, fs_hz=fs_mb)
    max_v_pk, max_x_mm, max_p_w = 0.0, 0.0, 0.0
    # Reconstruct 4-block continuous time drive from spectral U_con_f across K_s independent sources
    V_spec_full = np.zeros((B, nfft // 2 + 1), dtype=np.complex128)
    for k in range(K_s):
        ph = np.exp(1j * rng_t.uniform(-np.pi, np.pi, size=F_a))
        V_spec_full[:, act_mask] += U_con_f[:, k, :] * ph[None, :] * np.sqrt(df_a * nfft)
    v_td = np.fft.irfft(V_spec_full, n=nfft, axis=1)  # (B, nfft) [V]
    # Scale check through true discrete actuator state-space
    for b in range(B):
        s = np.zeros(3, dtype=np.float64)
        vb = np.tile(v_td[b], 4)
        x_b = np.zeros(n_t)
        i_b = np.zeros(n_t)
        for n in range(n_t):
            i_b[n] = float(ss.C_i @ s + ss.D_i * vb[n])
            x_b[n] = float(ss.C_x @ s + ss.D_x * vb[n])
            s = ss.A @ s + ss.B * vb[n]
        max_v_pk = max(max_v_pk, float(np.max(np.abs(vb))))
        max_x_mm = max(max_x_mm, float(np.max(np.abs(x_b)) * 1000.0))
        max_p_w = max(max_p_w, float(np.mean(vb * i_b)))

    # If time-domain crest factor exceeded Vmax or Xmax, compute exact back-off factor & re-verify
    si_scale_needed = max(
        1.0,
        max_v_pk / speaker.d.Vmax_v,
        max_x_mm / (speaker.d.Xmax_m * 1000.0),
        np.sqrt(max(max_p_w, 0.0) / speaker.d.Pmax_w),
    )
    if si_scale_needed > 1.0:
        # Back off U_con_f linearly so time-domain waveform strictly satisfies ALL SI peaks!
        U_con_f /= si_scale_needed
        max_v_pk /= si_scale_needed
        max_x_mm /= si_scale_needed
        max_p_w /= (si_scale_needed ** 2)
        for fi in range(F_a):
            s_amp_B = np.sqrt(psd_out[fi] * (10.0 ** (-tl_B[fi] / 10.0)) / K_s)
            D_e_B = P_eval_f[:, :, fi] * s_amp_B
            R_c = D_e_B + G_eval_f[:, :, fi] @ U_con_f[:, :, fi]
            E_C_con[fi] = np.sum(np.abs(R_c) ** 2, axis=1)

    abc_unc = compute_abc_multiband_report(freqs_all, E_A, E_B, E_C_unc, bands_hz=DEFAULT_SIX_BANDS_HZ)
    abc_con = compute_abc_multiband_report(freqs_all, E_A, E_B, E_C_con, bands_hz=DEFAULT_SIX_BANDS_HZ)

    # Optional Tier-B Causal Multiband Upper Bound (multi-reference causal Wiener FIR in 80-250 & 250-500 Hz)
    causal_tier_b = None
    if compute_causal_tier_b:
        causal_tier_b = _evaluate_multiband_causal_tier_b(
            rirs, speaker, fs_mb, room.room_id, candidate_spec["id"], abc_con
        )

    return {
        "room_id": room.room_id,
        "candidate_id": candidate_spec["id"],
        "family": candidate_spec["family"],
        "n_physical_bars": int(candidate_spec["n_physical_bars"]),
        "n_independent_channels": B,
        "cost_proxy_usd": int(candidate_spec["cost_proxy_usd"]),
        "abc_unconstrained_oracle": abc_unc,
        "abc_si_constrained_oracle": abc_con,
        "time_domain_si_verification": {
            "max_v_peak_v": round(max_v_pk, 3),
            "max_rail_util_pct": round(100.0 * max_v_pk / speaker.d.Vmax_v, 2),
            "max_x_peak_mm": round(max_x_mm, 3),
            "max_x_util_pct": round(100.0 * max_x_mm / (speaker.d.Xmax_m * 1000.0), 2),
            "max_p_active_w": round(max_p_w, 3),
            "crest_backoff_applied": round(float(si_scale_needed), 3),
            "within_si_bounds": bool(max_v_pk <= speaker.d.Vmax_v + 1e-4 and max_x_mm <= speaker.d.Xmax_m * 1000.0 + 1e-4),
        },
        "causal_tier_b": causal_tier_b,
        "rank_by_frequency": rank_rows,
    }


def _evaluate_multiband_causal_tier_b(
    rirs: dict[str, np.ndarray],
    speaker: SpeakerDigitalTwinV2,
    fs_mb: int,
    room_id: str,
    cand_id: str,
    abc_con: dict[str, Any],
) -> dict[str, Any]:
    """
    Fit a strictly causal multi-reference Wiener FIR (L_w = 64, 300 us electrical + 250 us ISR delay)
    on K_s = 3 incoherent exterior sources and evaluate causal attenuation & retention eta across
    80–250 Hz and 250–500 Hz!
    """
    from src.dsp.actuator_twin_c1 import build_si_actuator_filters
    from src.dsp.streaming_plant_c1 import apply_delay_only_chain

    rng = np.random.default_rng(stable_seed_sha256("causal_mb_tier_b", room_id, cand_id))
    N_tr, N_ev = 4 * fs_mb, 3 * fs_mb
    N_tot = N_tr + N_ev
    R, K_s, L_rir = rirs["prim_ref"].shape
    M_c, B, _ = rirs["sec_ctrl"].shape
    M_e = rirs["prim_eval"].shape[0]

    # K_s independent pink-like exterior sources (incoherent!)
    src_k = rng.standard_normal((K_s, N_tot))
    sos_p = signal.butter(2, [35.0 / (fs_mb / 2.0), 650.0 / (fs_mb / 2.0)], btype="bandpass", output="sos")
    src_k = signal.sosfilt(sos_p, src_k, axis=1)

    x_ref = np.zeros((R, N_tot))
    d_ctrl = np.zeros((M_c, N_tot))
    d_eval = np.zeros((M_e, N_tot))
    for k in range(K_s):
        for r in range(R):
            x_ref[r] += signal.oaconvolve(src_k[k], rirs["prim_ref"][r, k])[:N_tot]
        for m in range(M_c):
            d_ctrl[m] += signal.oaconvolve(src_k[k], rirs["prim_ctrl"][m, k])[:N_tot]
        for m in range(M_e):
            d_eval[m] += signal.oaconvolve(src_k[k], rirs["prim_eval"][m, k])[:N_tot]

    # Add 40 dB realistic ref mic SNR
    x_ref += rng.standard_normal(x_ref.shape) * (np.std(x_ref) * 1e-2)

    h_p = build_si_actuator_filters(speaker, fs_hz=fs_mb).h_p_fir[None, None, :]
    # 550 us total electronic loop delay (300 us IO + 250 us 1-sample ISR)
    G_ctrl_eff = _causal_linear_convolve_batch(apply_delay_only_chain(rirs["sec_ctrl"], 550.0, fs_mb), h_p)
    G_eval_eff = _causal_linear_convolve_batch(apply_delay_only_chain(rirs["sec_eval"], 550.0, fs_mb), h_p)

    # Fit causal Wiener FIR (L_w = 48 taps) per band (80-250 Hz and 250-500 Hz) via FFT Toeplitz
    out_bands = {}
    for b_label, f_lo, f_hi in [("80-250", 80.0, 250.0), ("250-500", 250.0, 500.0)]:
        sos_b = signal.butter(4, [f_lo / (fs_mb / 2.0), f_hi / (fs_mb / 2.0)], btype="bandpass", output="sos")
        x_b = signal.sosfilt(sos_b, x_ref, axis=1)
        dc_b = signal.sosfilt(sos_b, d_ctrl, axis=1)
        de_b = signal.sosfilt(sos_b, d_eval, axis=1)

        L_w = 48
        C = B * R
        xf = np.zeros((M_c, C, N_tr), dtype=np.float64)
        for b in range(B):
            for r in range(R):
                xf[:, b * R + r, :] = signal.sosfilt(
                    sos_b, signal.oaconvolve(x_b[r, :N_tr][None, :], G_ctrl_eff[:, b, :], axes=-1)[:, :N_tr], axis=1
                )

        # Fast block-Toeplitz normal equations on training slice [512 : N_tr]
        nfft = 1 << int(np.ceil(np.log2(N_tr + L_w)))
        XF_f = np.fft.rfft(xf[:, :, 512:], n=nfft, axis=2)
        D_f = np.fft.rfft(dc_b[:, 512:], n=nfft, axis=1)
        R_lags = np.fft.irfft(np.einsum("vck,vdk->cdk", XF_f.conj(), XF_f), n=nfft, axis=2)
        r_lags = np.fft.irfft(np.einsum("vck,vk->ck", XF_f.conj(), D_f), n=nfft, axis=1)[:, :L_w]

        G_mat = np.zeros((C * L_w, C * L_w), dtype=np.float64)
        for c1 in range(C):
            for c2 in range(C):
                for l1 in range(L_w):
                    for l2 in range(L_w):
                        lag = l1 - l2
                        G_mat[c1 * L_w + l1, c2 * L_w + l2] = R_lags[c1, c2, lag] if lag >= 0 else R_lags[c2, c1, -lag]
        G_mat = 0.5 * (G_mat + G_mat.T)
        tr = max(float(np.trace(G_mat)) / (C * L_w), 1e-18)
        w = np.linalg.solve(G_mat + (1.5e-2 * tr) * np.eye(C * L_w), -r_lags.reshape(-1)).reshape(B, R, L_w)

        # Strictly causal evaluation on future disjoint clip [N_tr : N_tot]
        u = np.zeros((B, N_tot))
        for b in range(B):
            for r in range(R):
                u[b] += signal.lfilter(w[b, r], [1.0], x_b[r])
        sec_e = np.zeros((M_e, N_tot))
        for b in range(B):
            sec_e += signal.oaconvolve(u[b][None, :], G_eval_eff[:, b, :], axes=-1)[:, :N_tot]
        r_e_bp = signal.sosfilt(sos_b, d_eval + sec_e, axis=1)[:, N_tr + 256 :]
        d_e_bp = de_b[:, N_tr + 256 :]
        e_off = np.mean(d_e_bp ** 2, axis=1)
        e_on = np.mean(r_e_bp ** 2, axis=1)
        dl_b = float(10.0 * np.log10(max(float(np.sum(e_off)), 1e-24) / max(float(np.sum(e_on)), 1e-24)))

        oracle_band = next((b["delta_active_db"] for b in abc_con["per_band"] if b["band_hz"] == b_label), 0.0)
        eta = compute_oracle_retention_eta(dl_b, float(oracle_band or 0.0))
        out_bands[b_label] = {
            "oracle_si_active_db": round(float(oracle_band or 0.0), 3),
            "causal_tier_b_db": round(dl_b, 3),
            "energy_retention_eta_pct": round(eta * 100.0, 1) if eta is not None else None,
        }
    return out_bands
