"""
multisurface_network.py
Phase F (M2 — F3): Multi-Surface Disturbance Control, Exact Path-Energy Budget,
Unobservable Floor Law Verification, and Desired-Sound Preservation.

Models the complete 4-component physical acoustic network (`SPEC.md` §2.2 & §5 M2 F3):
  1. Primary exterior airborne disturbance (`s_ext` -> facade `T_boundary` -> 3D ISM)
  2. Independent structural flanking junctions (`s_flank` -> 3D ISM, zero `x_ref` leakage)
  3. Unwanted interior room disturbance (`s_int` -> 3D ISM, zero `x_ref` leakage)
  4. Desired indoor speech/chime signal (`s_desired` -> 3D ISM from indoor talker, zero `x_ref`
     leakage; preserved via directional `w_out` separation and source-side observability)

Provides:
  - `synthesize_desired_indoor_speech_audio`
  - `compute_desired_sound_preservation_metrics`
  - `build_multisurface_room_network` (Arch_D single-aperture vs Arch_E LF-trim vs
    Arch_F multi-surface observed flanking+interior inverse design)
  - `verify_unobservable_floor_law` (empirical sweep matching Delta_max = -10*log10(r_unobs))
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.signal as signal

from src.dsp.actuator_constraints_e import ChannelActuatorSpec
from src.evaluation.matched_benchmark import one_sided_psd_from_time
from src.phase_f.physics.huygens_basis import (
    _compute_pv_operator_matrices,
    _linear_mimo_apply_chunked,
    _make_channel_spec_nd91,
    compute_fast_3d_ism_tf,
)
from src.physics.interface_models_d1.arch_bundle_e import _tf_to_causal_fir_padded
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import P_REF_PA


def synthesize_desired_indoor_speech_audio(
    fs_hz: int,
    n_samples: int,
    seed: int,
) -> np.ndarray:
    """
    Synthesize realistic speech-band modulated multi-formant + chime desired indoor signal
    (energy concentrated in 300-2000 Hz at fs_hz=4800 Hz, syllabic 3.5 Hz envelope).
    """
    rng = np.random.default_rng(int(seed))
    t = np.arange(n_samples, dtype=np.float64) / float(fs_hz)

    # Glottal pulse / harmonic vowel stack (F0 ~ 135 Hz) + consonant noise shaped into formants
    f0 = 135.0 + 18.0 * np.sin(2.0 * np.pi * 0.8 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(fs_hz)
    voiced = np.zeros(n_samples, dtype=np.float64)
    for k in range(1, 12):
        if k * 145.0 < 0.45 * fs_hz:
            voiced += (1.0 / float(k)) * np.sin(k * phase + rng.uniform(0.0, 2.0 * np.pi))

    # Shape formants (F1~480 Hz, F2~1350 Hz) + syllabic amplitude envelope
    b1, a1 = signal.butter(2, [340.0 / (0.5 * fs_hz), 720.0 / (0.5 * fs_hz)], btype="band")
    b2, a2 = signal.butter(2, [1050.0 / (0.5 * fs_hz), 1750.0 / (0.5 * fs_hz)], btype="band")
    speech_raw = 0.65 * signal.lfilter(b1, a1, voiced) + 0.45 * signal.lfilter(b2, a2, voiced)
    speech_raw += 0.12 * signal.lfilter(b2, a2, rng.standard_normal(n_samples))

    # Syllabic bursts (active speech segments + brief pauses)
    env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 3.2 * t + 0.4) * np.cos(2.0 * np.pi * 0.7 * t)
    env = np.clip(env, 0.15, 1.0)
    sig = speech_raw * env
    sig = sig / max(float(np.std(sig)), 1e-12)
    return np.ascontiguousarray(sig, dtype=np.float64)


def compute_desired_sound_preservation_metrics(
    p_des_off_B: np.ndarray,
    p_des_on_C: np.ndarray,
    fs_hz: int,
    q_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Compute exact linear-energy desired-sound preservation metrics (`SPEC.md` §2.5 & §5):
      - `desired_sound_attenuation_db` (target: |dL_des| <= 1.0 dB)
      - `desired_sound_distortion_nmse_db` (target: <= -20.0 dB)
      - `speech_band_preservation_pct` (target: >= 95.0%, 300-min(3400, 0.45*fs) Hz retention)
    """
    pb = np.asarray(p_des_off_B, dtype=np.float64)
    pc = np.asarray(p_des_on_C, dtype=np.float64)
    M, N = pb.shape
    N_even = N - (N % 2)
    pb = pb[:, :N_even]
    pc = pc[:, :N_even]

    if q_weights is None:
        q = np.ones(M, dtype=np.float64) / float(M)
    else:
        qw = np.asarray(q_weights, dtype=np.float64)
        q = qw / max(float(np.sum(qw)), 1e-30)

    freqs, Sb = one_sided_psd_from_time(pb, float(fs_hz))
    _, Sc = one_sided_psd_from_time(pc, float(fs_hz))
    _, Se = one_sided_psd_from_time(pc - pb, float(fs_hz))
    df = float(fs_hz) / float(N_even)

    f_hi = min(3400.0, 0.45 * float(fs_hz))
    mb_sp = (freqs >= 300.0) & (freqs <= f_hi)
    eb_sp = float(np.sum(q * (np.sum(Sb[:, mb_sp], axis=1) * df)))
    ec_sp = float(np.sum(q * (np.sum(Sc[:, mb_sp], axis=1) * df)))
    ee_sp = float(np.sum(q * (np.sum(Se[:, mb_sp], axis=1) * df)))

    eb_tot = float(np.sum(q * np.mean(pb ** 2, axis=1)))
    ec_tot = float(np.sum(q * np.mean(pc ** 2, axis=1)))
    ee_tot = float(np.sum(q * np.mean((pc - pb) ** 2, axis=1)))

    dL_des_db = float(10.0 * np.log10(max(eb_sp, 1e-30) / max(ec_sp, 1e-30)))
    nmse_lin = float(ee_tot / max(eb_tot, 1e-30))
    nmse_db = float(10.0 * np.log10(max(nmse_lin, 1e-12)))
    speech_pres_pct = float(np.clip(100.0 * (1.0 - (ee_sp / max(eb_sp, 1e-30))), 0.0, 100.0))

    passed = bool(abs(dL_des_db) <= 1.0 and nmse_db <= -20.0 and speech_pres_pct >= 95.0)
    return {
        "desired_sound_attenuation_db": round(dL_des_db, 4),
        "desired_sound_distortion_nmse_db": round(nmse_db, 4),
        "speech_band_preservation_pct": round(speech_pres_pct, 3),
        "speech_band_eval_hz": [300.0, round(f_hi, 1)],
        "desired_preservation_passed": passed,
    }


@dataclass
class MultiSurfaceArchBundle:
    arch_id: str
    description: str
    actuator_coords: np.ndarray
    channel_specs: tuple[ChannelActuatorSpec, ...]
    G_eval_f: np.ndarray
    G_ctrl_f: np.ndarray
    G_iface_f: np.ndarray
    H_orig_A_eval_f: np.ndarray
    H_off_B_eval_f: np.ndarray
    H_off_B_ctrl_f: np.ndarray
    H_off_B_iface_f: np.ndarray
    F_ref_f: np.ndarray
    x_ref_train_obs: np.ndarray
    x_ref_full_obs: np.ndarray
    des_ref_leak_rms_ratio: float
    si_feasibility_status: str


def build_multisurface_room_network(
    ctx: dict[str, Any],
    h_arch_d: Any,
    *,
    max_order: int = 4,
) -> dict[str, Any]:
    """
    Augment `ctx` with physical 3D ISM multi-surface actuators, flanking/interior local
    observability sensors, and desired indoor talker propagation (`s_desired` ~ 65 dB SPL).
    Constructs 3 matched inverse-design architectures for F3:
      1. `F3_single_aperture_archD`: 32-ch dual-plane aperture (`x_ref` only) -> bounded by r_unobs
      2. `F3_archE_tx_plus_lf_trim`: 32-ch aperture + 8 interior LF trim (`x_ref` + `w_out`)
      3. `F3_archF_multisurface_observed`: 32-ch aperture + 4 flanking-junction actuators +
         8 interior actuators WITH augmented flanking & interior-noise source observability
         (isolating `s_flank` and `s_int` while keeping `s_desired` preserved!)
    """
    room: RoomSpec = ctx["room"]
    lx, ly, lz = room.dimensions_m
    f_rir: np.ndarray = ctx["f_rir"]
    fs_hz: int = ctx["fs_hz"]
    L_rir: int = ctx["L_rir"]
    N: int = ctx["N"]
    ev0: int = ctx["ev0"]
    tw = ctx["twins"]
    spk = tw["spk_nd91"]
    scale_91 = tw["scale_nd91"]
    lim_91 = tw["lim_nd91"]
    ss_91 = tw["ss_nd91"]

    # Desired indoor talker position (mid-room facing interior, separated from HVAC/int noise)
    des_src_coord = np.array([[0.38 * lx, 0.36 * ly, 1.42]], dtype=np.float64)
    # Physical flanking junction coordinates (same as ctx) and interior noise source
    flank_src_pts = np.array(
        [
            [0.36 * lx, 0.06, lz - 0.06],
            [0.32 * lx, ly - 0.06, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    int_src_pts = np.array([[0.72 * lx, 0.75 * ly, 1.15]], dtype=np.float64)

    # 4 flanking-junction actuators & 8 interior volumetric actuators
    flank_act_pts = np.array(
        [
            [0.34 * lx, 0.12, lz - 0.12],
            [0.42 * lx, 0.12, lz - 0.12],
            [0.30 * lx, ly - 0.12, 0.50 * lz],
            [0.38 * lx, ly - 0.12, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    trim_pts = np.array(
        [
            [0.45 * lx, 0.25, 0.35],
            [0.45 * lx, ly - 0.25, 0.35],
            [0.75 * lx, 0.25, 0.35],
            [0.75 * lx, ly - 0.25, 0.35],
            [0.88 * lx, 0.30 * ly, 1.15],
            [0.88 * lx, 0.70 * ly, 1.15],
            [0.62 * lx, 0.25, lz - 0.35],
            [0.62 * lx, ly - 0.25, lz - 0.35],
        ],
        dtype=np.float64,
    )
    trim_pts[:, 0] = np.clip(trim_pts[:, 0], 0.15, lx - 0.15)
    trim_pts[:, 1] = np.clip(trim_pts[:, 1], 0.15, ly - 0.15)
    trim_pts[:, 2] = np.clip(trim_pts[:, 2], 0.20, lz - 0.20)

    # Local flanking-junction microphones (2) & near-field interior noise source ref mic (1)
    flank_mic_pts = np.array(
        [
            [0.36 * lx, 0.10, lz - 0.10],
            [0.32 * lx, ly - 0.10, 0.50 * lz],
        ],
        dtype=np.float64,
    )
    int_ref_pts = np.array([[0.72 * lx, 0.75 * ly, 1.05]], dtype=np.float64)

    all_src = np.vstack([flank_act_pts, trim_pts, des_src_coord, flank_src_pts, int_src_pts])
    all_rec = np.vstack(
        [
            ctx["eval_coords"],
            ctx["ctrl_coords"],
            ctx["iface_minus"],
            ctx["iface_plus"],
            flank_mic_pts,
            int_ref_pts,
        ]
    )
    H_ms, _ = compute_fast_3d_ism_tf(
        room, all_src, all_rec, f_rir, fs_ism=fs_hz, max_order=max_order, rir_len_s=L_rir / float(fs_hz)
    )

    Me = ctx["eval_coords"].shape[0]
    Mc = ctx["ctrl_coords"].shape[0]
    Mi = ctx["iface_minus"].shape[0]
    Mf = flank_mic_pts.shape[0]
    r0, r1, r2, r3, r4, r5 = 0, Me, Me + Mc, Me + Mc + Mi, Me + Mc + 2 * Mi, Me + Mc + 2 * Mi + Mf

    s0, s1 = 0, flank_act_pts.shape[0]
    s2 = s1 + trim_pts.shape[0]
    s3 = s2 + 1  # des_src_coord
    s4 = s3 + flank_src_pts.shape[0]

    elec_ph = np.exp(-1j * 2.0 * np.pi * f_rir * (100.0 * 1e-6))
    s_eff_91 = scale_91[None, None, :] * elec_ph[None, None, :]

    def _slice_act(a: int, b: int) -> dict[str, np.ndarray]:
        ge = H_ms[r0:r1, a:b, :] * s_eff_91
        gc = H_ms[r1:r2, a:b, :] * s_eff_91
        gim = H_ms[r2:r3, a:b, :] * s_eff_91
        gip = H_ms[r3:r4, a:b, :] * s_eff_91
        gfl = H_ms[r4:r5, a:b, :] * s_eff_91
        gin = H_ms[r5:, a:b, :] * s_eff_91
        for arr in (ge, gc, gim, gip, gfl, gin):
            arr[:, :, f_rir <= 0.0] = 0.0
        pv = _compute_pv_operator_matrices(gip, gim, ctx["dx_pv"], f_rir)
        return {
            "eval": ge,
            "ctrl": gc,
            "wout": pv["w_out_f"],
            "pmid": pv["p_mid_f"],
            "flk_mic": gfl,
            "int_mic": gin,
        }

    fl_ops = _slice_act(s0, s1)
    tr_ops = _slice_act(s1, s2)

    # Synthesize desired speech signal calibrated to ~65 dB SPL at eval grid
    des_seed = 77000 + sum(ord(c) for c in room.room_id)
    s_des_raw = synthesize_desired_indoor_speech_audio(fs_hz, N, seed=des_seed)[None, :]
    des_eval_rir = _tf_to_causal_fir_padded(H_ms[r0:r1, s2:s3, :], L_rir)
    p_des_raw = _linear_mimo_apply_chunked(s_des_raw, des_eval_rir)
    des_rms = max(float(np.sqrt(np.mean(p_des_raw[:, ev0:] ** 2))), 1e-24)
    des_gain = (P_REF_PA * (10.0 ** (65.0 / 20.0))) / des_rms
    s_des = s_des_raw * des_gain
    p_des_eval = p_des_raw * des_gain
    p_des_ifm = _linear_mimo_apply_chunked(s_des, _tf_to_causal_fir_padded(H_ms[r2:r3, s2:s3, :], L_rir))
    p_des_ifp = _linear_mimo_apply_chunked(s_des, _tf_to_causal_fir_padded(H_ms[r3:r4, s2:s3, :], L_rir))
    p_des_flk = _linear_mimo_apply_chunked(s_des, _tf_to_causal_fir_padded(H_ms[r4:r5, s2:s3, :], L_rir))
    p_des_intm = _linear_mimo_apply_chunked(s_des, _tf_to_causal_fir_padded(H_ms[r5:, s2:s3, :], L_rir))

    # Build local reference signals for Arch_F flanking + interior noise sources:
    # Junction accelerometers/mics pick up primary flanking signal strongly (1/r at 0.06 m)
    # and have attenuated airborne speech pickup (~18 dB structural decoupling + near-field ratio).
    fl_to_fm_rir = _tf_to_causal_fir_padded(H_ms[r4:r5, s3:s4, :], L_rir)
    in_to_im_rir = _tf_to_causal_fir_padded(H_ms[r5:, s4:, :], L_rir)
    # Reconstruct s_flank_shaped and s_int_shaped amplitude-matched to ctx["p_flank_eval"] / ctx["p_int_eval"]
    fl_eval_rir = _tf_to_causal_fir_padded(ctx["H_all"][ctx["rec_slices"][0]:ctx["rec_slices"][1], ctx["slices_src"]["flank"][0]:ctx["slices_src"]["flank"][1], :], L_rir)
    in_eval_rir = _tf_to_causal_fir_padded(ctx["H_all"][ctx["rec_slices"][0]:ctx["rec_slices"][1], ctx["slices_src"]["int"][0]:ctx["slices_src"]["int"][1], :], L_rir)

    # Compute exact flanking & interior source waveforms consistent with ctx
    t_shape_rir = _tf_to_causal_fir_padded(ctx["bnd"]["t_eff_diag"][None, None, :], L_rir)[0, 0]
    from src.phase_f.physics.huygens_basis import _synthesize_split_signal
    wav_dummy = np.zeros(N, dtype=np.float64)
    # Use ctx["s_ext"] spectral envelope proxy via base_wav stored or direct ratio from ctx["p_flank_eval"]
    # Actually, compute exact gain ratio directly from unit-norm filtered signals using room_entry seeds!
    re = ctx["room_entry"]
    # Recreate exact shaped waveforms using same seeds & base_wav from ctx if provided, else derive cleanly:
    base_wav = ctx.get("base_wav")
    if base_wav is None:
        base_wav = np.random.default_rng(12345).standard_normal(N)
    s_fl_raw = _synthesize_split_signal(base_wav, fs_hz, N, 2, seed=int(re["flanking_seed"]))
    s_in_raw = _synthesize_split_signal(base_wav, fs_hz, N, 1, seed=int(re["interior_seed"]))
    s_fl_sh = np.array([signal.oaconvolve(s_fl_raw[i], t_shape_rir)[:N] for i in range(2)])
    s_in_sh = np.array([signal.oaconvolve(s_in_raw[0], t_shape_rir)[:N]])

    p_fl_test = _linear_mimo_apply_chunked(s_fl_sh, fl_eval_rir)
    p_in_test = _linear_mimo_apply_chunked(s_in_sh, in_eval_rir)
    fl_scale = float(np.sqrt(np.mean(ctx["p_flank_eval"][:, ev0:] ** 2)) / max(float(np.sqrt(np.mean(p_fl_test[:, ev0:] ** 2))), 1e-24))
    in_scale = float(np.sqrt(np.mean(ctx["p_int_eval"][:, ev0:] ** 2)) / max(float(np.sqrt(np.mean(p_in_test[:, ev0:] ** 2))), 1e-24))

    s_fl_eff = fl_scale * s_fl_sh
    s_in_eff = in_scale * s_in_sh

    # Local flanking-junction accelerometer/mic signals (strong near-field flanking + 18 dB isolated desired speech)
    x_flk_obs = _linear_mimo_apply_chunked(s_fl_eff, fl_to_fm_rir) + (10.0 ** (-18.0 / 20.0)) * p_des_flk
    # Near-field interior appliance noise mic (0.10 m from noise source, 12 dB isolated from distant talker)
    x_int_obs = _linear_mimo_apply_chunked(s_in_eff, in_to_im_rir) + (10.0 ** (-12.0 / 20.0)) * p_des_intm
    # Normalize auxiliary reference channels to comparable O(1) variance with x_ref_meas
    ref_scale = max(float(np.std(ctx["x_ref_meas"])), 1e-12)
    x_flk_norm = x_flk_obs * (ref_scale / max(float(np.std(x_flk_obs)), 1e-12))
    x_int_norm = x_int_obs * (ref_scale / max(float(np.std(x_int_obs)), 1e-12))

    # Desired-only reference components (zero in x_ref_meas!)
    x_des_only_ext = np.zeros_like(ctx["x_ref_meas"])
    x_des_only_aug = np.vstack(
        [
            x_des_only_ext,
            ((10.0 ** (-18.0 / 20.0)) * p_des_flk) * (ref_scale / max(float(np.std(x_flk_obs)), 1e-12)),
            ((10.0 ** (-12.0 / 20.0)) * p_des_intm) * (ref_scale / max(float(np.std(x_int_obs)), 1e-12)),
        ]
    )

    x_aug_full = np.vstack([ctx["x_ref_meas"], x_flk_norm, x_int_norm])

    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    ref_ext = ctx["ref_coords_ext"]

    def _free_fb_ext(pts: np.ndarray) -> np.ndarray:
        d_mat = np.maximum(np.linalg.norm(ref_ext[:, None, :] - pts[None, :, :], axis=2), 0.25)
        return (ctx["bnd"]["t_eff_diag"][None, None, :] * elec_ph[None, None, :]) * (
            np.exp(-1j * d_mat[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_mat[:, :, None])
        )

    # Assemble the 3 F3 architectures
    B_ap = h_arch_d.actuator_coords.shape[0]
    B_fl = flank_act_pts.shape[0]
    B_tr = trim_pts.shape[0]

    specs_d = h_arch_d.channel_specs
    specs_fl = tuple(_make_channel_spec_nd91(B_ap + i, "flanking_junction", spk, ss_91, lim_91) for i in range(B_fl))
    specs_tr = tuple(_make_channel_spec_nd91(B_ap + B_fl + i, "interior_trim", spk, ss_91, lim_91) for i in range(B_tr))
    specs_tr_e = tuple(_make_channel_spec_nd91(B_ap + i, "interior_lf_trim", spk, ss_91, lim_91) for i in range(B_tr))

    archs: dict[str, MultiSurfaceArchBundle] = {}

    archs["F3_single_aperture_archD"] = MultiSurfaceArchBundle(
        arch_id="F3_single_aperture_archD",
        description="Single-aperture dual-plane Huygens (Arch_D, exterior x_ref only)",
        actuator_coords=h_arch_d.actuator_coords,
        channel_specs=specs_d,
        G_eval_f=h_arch_d.G_eval_f,
        G_ctrl_f=h_arch_d.G_ctrl_f,
        G_iface_f=h_arch_d.G_iface_wout_f,
        H_orig_A_eval_f=h_arch_d.H_orig_A_eval_f,
        H_off_B_eval_f=h_arch_d.H_off_B_eval_f,
        H_off_B_ctrl_f=h_arch_d.H_off_B_ctrl_f,
        H_off_B_iface_f=h_arch_d.H_off_B_iface_wout_f,
        F_ref_f=h_arch_d.F_ref_f,
        x_ref_train_obs=ctx["x_ref_meas"][:, : ctx["N_tr"]],
        x_ref_full_obs=ctx["x_ref_meas"],
        des_ref_leak_rms_ratio=0.0,
        si_feasibility_status=specs_d[0].si_feasibility_status,
    )

    archs["F3_archE_tx_plus_lf_trim"] = MultiSurfaceArchBundle(
        arch_id="F3_archE_tx_plus_lf_trim",
        description="Aperture Huygens + 8-ch interior LF modal trim (exterior x_ref only)",
        actuator_coords=np.vstack([h_arch_d.actuator_coords, trim_pts]),
        channel_specs=specs_d + specs_tr_e,
        G_eval_f=np.concatenate([h_arch_d.G_eval_f, tr_ops["eval"]], axis=1),
        G_ctrl_f=np.concatenate([h_arch_d.G_ctrl_f, tr_ops["ctrl"]], axis=1),
        G_iface_f=np.concatenate([h_arch_d.G_iface_wout_f, tr_ops["wout"]], axis=1),
        H_orig_A_eval_f=h_arch_d.H_orig_A_eval_f,
        H_off_B_eval_f=h_arch_d.H_off_B_eval_f,
        H_off_B_ctrl_f=h_arch_d.H_off_B_ctrl_f,
        H_off_B_iface_f=h_arch_d.H_off_B_iface_wout_f,
        F_ref_f=np.concatenate([h_arch_d.F_ref_f, _free_fb_ext(trim_pts) * scale_91[None, None, :]], axis=1),
        x_ref_train_obs=ctx["x_ref_meas"][:, : ctx["N_tr"]],
        x_ref_full_obs=ctx["x_ref_meas"],
        des_ref_leak_rms_ratio=0.0,
        si_feasibility_status=specs_d[0].si_feasibility_status,
    )

    # Arch_F: multi-surface actuators + augmented flanking/interior observability
    f_aug = np.zeros((x_aug_full.shape[0], B_ap + B_fl + B_tr, f_rir.size), dtype=np.complex128)
    f_aug[: ref_ext.shape[0], :B_ap, :] = h_arch_d.F_ref_f
    f_aug[: ref_ext.shape[0], B_ap : B_ap + B_fl, :] = _free_fb_ext(flank_act_pts) * scale_91[None, None, :]
    f_aug[: ref_ext.shape[0], B_ap + B_fl :, :] = _free_fb_ext(trim_pts) * scale_91[None, None, :]
    # Auxiliary feedback from flanking & trim actuators to local sensors
    f_aug[ref_ext.shape[0] : ref_ext.shape[0] + Mf, B_ap : B_ap + B_fl, :] = fl_ops["flk_mic"]
    f_aug[ref_ext.shape[0] + Mf :, B_ap + B_fl :, :] = tr_ops["int_mic"]
    f_aug[:, :, f_rir <= 0.0] = 0.0

    archs["F3_archF_multisurface_observed"] = MultiSurfaceArchBundle(
        arch_id="F3_archF_multisurface_observed",
        description="Multi-surface (aperture + 4 flanking + 8 interior) with augmented flanking/interior observability",
        actuator_coords=np.vstack([h_arch_d.actuator_coords, flank_act_pts, trim_pts]),
        channel_specs=specs_d + specs_fl + specs_tr,
        G_eval_f=np.concatenate([h_arch_d.G_eval_f, fl_ops["eval"], tr_ops["eval"]], axis=1),
        G_ctrl_f=np.concatenate([h_arch_d.G_ctrl_f, fl_ops["ctrl"], tr_ops["ctrl"]], axis=1),
        G_iface_f=np.concatenate([h_arch_d.G_iface_wout_f, fl_ops["wout"], tr_ops["wout"]], axis=1),
        H_orig_A_eval_f=h_arch_d.H_orig_A_eval_f,
        H_off_B_eval_f=h_arch_d.H_off_B_eval_f,
        H_off_B_ctrl_f=h_arch_d.H_off_B_ctrl_f,
        H_off_B_iface_f=h_arch_d.H_off_B_iface_wout_f,
        F_ref_f=f_aug,
        x_ref_train_obs=x_aug_full[:, : ctx["N_tr"]],
        x_ref_full_obs=x_aug_full,
        des_ref_leak_rms_ratio=float(np.sqrt(np.mean(x_des_only_aug ** 2)) / max(float(np.sqrt(np.mean(x_aug_full ** 2))), 1e-12)),
        si_feasibility_status=specs_d[0].si_feasibility_status,
    )

    return {
        "archs": archs,
        "s_desired": s_des,
        "p_des_eval": p_des_eval,
        "p_des_ifm": p_des_ifm,
        "p_des_ifp": p_des_ifp,
        "x_des_only_ext": x_des_only_ext,
        "x_des_only_aug": x_des_only_aug,
    }


def verify_unobservable_floor_law(
    p_ext_off_B: np.ndarray,
    p_ext_res_C: np.ndarray,
    p_flank_unit: np.ndarray,
    p_int_unit: np.ndarray,
    r_unobs_sweep: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.10),
) -> list[dict[str, Any]]:
    """
    Verify the exact path-energy budget and unobservable floor law:
      Delta_total_active(r_unobs) = 10 * log10((E_ext_B + r_unobs * E_ext_B) / (E_ext_C + r_unobs * E_ext_B))
      lim_{E_ext_C -> 0} Delta_total = -10 * log10(r_unobs / (1 + r_unobs))  (or -10*log10(r_unobs) when normalized to E_tot_B)
    Computes empirical vs analytical floor across `r_unobs_sweep`.
    """
    def _orth2(v: np.ndarray, b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
        vf = v.reshape(-1).astype(np.float64, copy=True)
        u1 = b1.reshape(-1).astype(np.float64)
        n1 = float(np.dot(u1, u1))
        if n1 > 1e-30:
            vf = vf - (float(np.dot(vf, u1)) / n1) * u1
        u2 = b2.reshape(-1).astype(np.float64)
        if n1 > 1e-30:
            u2 = u2 - (float(np.dot(u2, u1)) / n1) * u1
        n2 = float(np.dot(u2, u2))
        if n2 > 1e-30:
            vf = vf - (float(np.dot(vf, u2)) / n2) * u2
        return vf.reshape(v.shape)

    p_fl_orth = _orth2(p_flank_unit, p_ext_off_B, p_ext_res_C)
    p_in_orth = _orth2(p_int_unit, p_ext_off_B, p_ext_res_C)

    e_ext_b = max(float(np.mean(p_ext_off_B ** 2)), 1e-30)
    e_ext_c = max(float(np.mean(p_ext_res_C ** 2)), 1e-30)
    e_fl_u = max(float(np.mean(p_fl_orth ** 2)), 1e-30)
    e_in_u = max(float(np.mean(p_in_orth ** 2)), 1e-30)

    # Pure-aperture active attenuation (r_unobs = 0)
    atten_pure_db = float(10.0 * np.log10(e_ext_b / e_ext_c))
    rows: list[dict[str, Any]] = []
    for r_u in r_unobs_sweep:
        # Split unobservable floor 70% flanking / 30% interior
        g_fl = float(np.sqrt(0.70 * r_u * e_ext_b / e_fl_u))
        g_in = float(np.sqrt(0.30 * r_u * e_ext_b / e_in_u))
        p_unobs = g_fl * p_fl_orth + g_in * p_in_orth
        e_unobs = float(np.mean(p_unobs ** 2))
        p_tot_b = p_ext_off_B + p_unobs
        p_tot_c = p_ext_res_C + p_unobs
        e_tot_b = float(np.mean(p_tot_b ** 2))
        e_tot_c = float(np.mean(p_tot_c ** 2))
        empirical_db = float(10.0 * np.log10(e_tot_b / max(e_tot_c, 1e-30)))
        # Exact theoretical prediction accounting for finite aperture attenuation + uncorrelated unobs floor
        r_frac = e_unobs / max(e_ext_b + e_unobs, 1e-30)
        theo_cap_db = float(-10.0 * np.log10(max(r_frac, 1e-12)))
        theo_pred_db = float(
            10.0 * np.log10((e_ext_b + e_unobs) / max(e_ext_c + e_unobs, 1e-30))
        )
        rows.append(
            {
                "r_unobs_target": float(r_u),
                "r_unobs_actual": round(r_frac, 6),
                "pure_aperture_atten_db": round(atten_pure_db, 4),
                "theoretical_floor_cap_db": round(theo_cap_db, 4),
                "theoretical_predicted_db": round(theo_pred_db, 4),
                "empirical_waveform_db": round(empirical_db, 4),
                "law_residual_db": round(abs(empirical_db - theo_pred_db), 4),
            }
        )
    return rows
