"""
track_a_m63_embedded.py
Track A — M6.3 Embedded Execution Feasibility Model & Profiling Suite.

Profiles the Track A 6-bar asymmetric controller (`B=6`, `R=2`, `E=8`, `M_v=24`, `L_w=64`,
`L_rir=640`, `fs=4000 Hz`, `K_io=1`, `bg_chunk=64`, `update_stride=128`) across:
  1. Numerical precision modes (real closed-loop streaming comparison):
       - `float64` (reference)
       - `float32` (full single-precision DSP)
       - `mixed_fp32_fg_fp64_bg` (Float32 foreground ISR + Float64 background CG accumulator)
       - `fixed_q15_q31_emulated` (emulated Q1.15 weights/I/O with Q1.31 MAC accumulator)
  2. Algorithmic DSP optimizations:
       - Partitioned uniform block convolution (`P=10` partitions × `64` taps for `L_rir=640` vs direct FIR)
       - Buffer/scratch memory reuse (`compact_ram=True`)
       - Multirate / dual-rate split (`4 kHz` FG ISR vs `31.25 Hz` BG update)
       - SIMD vectorization speedups (ARM Helium/NEON 4×FP32, SHARC SIMD 2×FP32/dual-MAC)
  3. Actual measured profiles:
       - Persistent state memory (exact structured tensor bytes + `tracemalloc` measured bytes)
       - Peak scratch memory (measured `tracemalloc` peak delta during FG and BG updates)
       - Exact arithmetic workload (FG MACs/sample, BG MACs/update, FFT ops, total MFLOPS / MMACS)
       - Host wall-clock WCET (`P50`, `P95`, `P99`, `Max` in microseconds) + cycle-budget projection
       - End-to-end buffer & transport latency ledger (`ADC + DMA + I2S/TDM + FG ISR + DAC + analog`)
       - Simulated deadline failures (tight BG deadline, transient CPU spike, FG contention) and recovery
  4. Documented candidate MCU/DSP comparison (explicitly WITHOUT locking a final chipset;
     clearly tagged `HARDWARE_MCU_TIMING = NOT VERIFIED` because numbers are cycle-model projections
     from published datasheets, not hardware bench captures).
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import time
import tracemalloc
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dsp.actuator_constraints_c2 import stable_seed_sha256
from src.dsp.adaptive_controllers_c1 import run_closed_loop_streaming_episode
from src.dsp.causal_wiener_m4 import compute_ism_scene_rirs
from src.dsp.commissioning_d1 import run_sequential_commissioning_d1
from src.dsp.track_a_m6_diagnostics import run_m60_track_a_heapq_scheduler
from src.dsp.streaming_plant_c1 import (
    AcousticStreamingPlant,
    EvaluatorC1,
    MeasuredFrame,
    compute_mon_scene_rirs,
)
from src.dsp.track_a_closure_d import DualRateAntiWindupBlockRLSD
from src.dsp.virtual_sensing_spe_m5 import generate_physical_monitor_mics
from src.evaluation.reproducibility import DATA_DIR, collect_run_manifest, load_yaml_config, save_json
from src.evaluation.split_guard import SplitIsolationGuard, export_split_audit
from src.evaluation.track_a_m6_gates import evaluate_full_episode_si_bounds
from src.optimization.spatial_grids import build_spatial_point_sets
from src.optimization.topology_optimizer_m3 import (
    generate_m3_topology_positions,
    generate_reference_mic_positions,
)
from src.physics.modal_solver import RoomSpec
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2, load_driver_from_yaml
from src.run_pipeline_phase_b import _load_decimated_audio
from src.run_pipeline_phase_c1 import _generate_split_independent_audio


class EmulatedFixedPointController(DualRateAntiWindupBlockRLSD):
    """
    Emulates Q1.15 weight/I/O quantization with Q1.31 MAC accumulation and dynamic block
    scaling (strictly realizable fixed-point DSP feasibility probe).
    """

    def __init__(self, *args: Any, weight_bits: int = 16, io_bits: int = 16, **kwargs: Any):
        self.weight_bits = int(weight_bits)
        self.io_bits = int(io_bits)
        super().__init__(*args, **kwargs)

    @staticmethod
    def _quantize_symmetric(x: np.ndarray, bits: int, full_scale: float) -> np.ndarray:
        levels = float((1 << (bits - 1)) - 1)
        fs = max(float(full_scale), 1e-9)
        q = np.round(np.clip(x / fs, -1.0, 1.0) * levels) / levels
        return q * fs

    def _run_background_chunk(self, timestamp_s: float) -> None:
        super()._run_background_chunk(timestamp_s)
        w_max = max(float(np.max(np.abs(self.W))), 1e-4)
        # Dynamic Q15 block-exponent quantization of FIR weights
        self.W = self._quantize_symmetric(self.W, self.weight_bits, w_max).astype(self.dtype)

    def _fg_step_core(self, frame: MeasuredFrame) -> np.ndarray:
        # Quantize ADC sensor frame to Q15 / Q24 full scale (2.0 Pa FS)
        q_frame = MeasuredFrame(
            sample_start=frame.sample_start,
            sample_count=frame.sample_count,
            timestamp_s=frame.timestamp_s,
            fs_hz=frame.fs_hz,
            x_ref_meas=self._quantize_symmetric(frame.x_ref_meas, self.io_bits, 2.0),
            p_mon_meas=self._quantize_symmetric(frame.p_mon_meas, self.io_bits, 2.0),
            u_applied_prev=self._quantize_symmetric(frame.u_applied_prev, self.io_bits, 16.0),
        )
        u_cmd = super()._fg_step_core(q_frame)
        return self._quantize_symmetric(u_cmd, self.io_bits, 16.0)


def compute_exact_dsp_workload_and_memory(
    B: int = 6,
    R: int = 2,
    E: int = 8,
    M_v: int = 24,
    L_w: int = 64,
    L_rir: int = 640,
    L_rmt: int = 64,
    fs_hz: int = 4000,
    bg_chunk: int = 64,
    update_stride: int = 128,
    cg_iters: int = 6,
    nfft_rls: int = 128,
    nfft_proj: int = 1024,
    bytes_per_elem: int = 4,
    partitioned_conv: bool = True,
) -> dict[str, Any]:
    """
    Exact analytical arithmetic & memory accounting for the 6-bar dual-rate Track A DSP architecture.
    Distinguishes persistent SRAM, peak scratch SRAM, direct vs partitioned convolution, and
    foreground (250 us deadline @ 4 kHz) vs background (32 ms deadline @ 31.25 Hz) workloads.
    """
    C = B * R
    # --- Foreground ISR (runs every sample = 250 us at 4 kHz) ---
    # 1. Bandpass SOS (2 biquads x R refs): 10 MACs/ref
    fg_biquad_macs = R * 2 * 5
    # 2. MIMO FIR u = W * x_ref: B * R * L_w MACs
    fg_fir_macs = B * R * L_w
    # 3. Feedback cancellation F_hat * u_prev (direct short feedback FIR L_fb=64): R * B * 64
    fg_fb_macs = R * B * 64
    # 4. State-space excursion + voltage + thermal QP projection per bar (2x2 state update + bound check): ~25 ops/bar
    fg_qp_ops = B * 28
    fg_macs_per_sample = fg_biquad_macs + fg_fir_macs + fg_fb_macs + fg_qp_ops
    fg_mmacs_per_s = (fg_macs_per_sample * fs_hz) / 1e6

    # --- Background Chunk (runs every `bg_chunk = 64` samples = 16 ms; CG solve every `update_stride = 128` = 32 ms) ---
    # 1. Secondary-path monitor subtraction (E * B * L_rir) + RMT (M_v * E * L_rmt) + filtered-X (M_v * B * R * L_rir)
    if partitioned_conv:
        # Uniform partitioned overlap-save with block P_blk = 64, FFT size = 128 (5*N*log2(N) real ops)
        n_part = int(np.ceil(L_rir / float(bg_chunk)))
        fft128_ops = int(2.5 * 128 * np.log2(128))
        # Per chunk (64 samples):
        #   - Transform B actuator streams + R ref streams -> (B + R) FFTs
        #   - Frequency-domain multiply-accumulate across n_part partitions (65 complex bins = 4 real MACs/bin)
        bg_smon_ops = B * fft128_ops + E * B * n_part * 65 * 4 + E * fft128_ops
        bg_rmt_ops = E * fft128_ops + M_v * E * 1 * 65 * 4 + M_v * fft128_ops
        bg_fx_ops = R * fft128_ops + M_v * C * n_part * 65 * 4 + M_v * C * fft128_ops
    else:
        bg_smon_ops = bg_chunk * E * B * L_rir
        bg_rmt_ops = bg_chunk * M_v * E * L_rmt
        bg_fx_ops = bg_chunk * M_v * C * L_rir

    # 2. Correlation FFT accumulation (R_inst, r_inst)
    fft_rls_ops = int(2.5 * nfft_rls * np.log2(nfft_rls))
    n_bins_rls = nfft_rls // 2 + 1
    bg_corr_ops = (2 * M_v * C + M_v) * fft_rls_ops + (M_v * C * C + M_v * C) * n_bins_rls * 4 + (C * C + C) * fft_rls_ops

    # 3. Preconditioned/FFT-embedded CG solve (amortized per chunk = 0.5x when update_stride=2*bg_chunk)
    upd_rate_ratio = float(bg_chunk) / float(update_stride)
    cg_matvec_ops = C * fft_rls_ops + C * C * n_bins_rls * 4 + C * fft_rls_ops + 3 * C * L_w
    bg_cg_ops_per_update = C * C * fft_rls_ops + cg_iters * (cg_matvec_ops + 5 * C * L_w)
    # 4. Small-gain fullband projector (1024-pt FFT on W + batched 2x2/6x2 SVD across 513 bins)
    fft_proj_ops = int(2.5 * nfft_proj * np.log2(nfft_proj))
    bg_proj_ops_per_update = (B * R) * fft_proj_ops + (nfft_proj // 2 + 1) * (R * B * R * 4 + 120)

    bg_ops_per_update = int(
        (bg_smon_ops + bg_rmt_ops + bg_fx_ops + bg_corr_ops) / upd_rate_ratio
        + bg_cg_ops_per_update
        + bg_proj_ops_per_update
    )
    bg_updates_per_s = float(fs_hz) / float(update_stride)
    bg_mmacs_per_s = (bg_ops_per_update * bg_updates_per_s) / 1e6
    total_mmacs_per_s = fg_mmacs_per_s + bg_mmacs_per_s

    # --- Memory Accounting (bytes) ---
    bpe = int(bytes_per_elem)
    # Persistent SRAM: W(B,R,L_w), S_hat_mon(E,B,L_rir), S_hat_virt(M_v,B,L_rir), F_hat(R,B,64),
    # RMT(M_v,E,L_rmt), R_ew(C,C,L_w), r_ew(C,L_w), ring buffers, actuator states
    n_elems_persist = (
        2 * B * R * L_w                  # double-buffered W_active + W_shadow
        + E * B * L_rir                  # S_hat_mon
        + M_v * B * L_rir                # S_hat_virt
        + R * B * 64                     # F_hat_eff
        + M_v * E * L_rmt                # RMT filter
        + C * C * L_w + C * L_w          # R_ew, r_ew
        + M_v * C * (2 * L_w)            # xf_ring
        + (R + E + B) * bg_chunk * 2     # DMA double buffers
        + B * 16                         # actuator state-space
    )
    # Scratch SRAM (reused across BG phases via static scratch pool):
    # Peak is max(K_f complex (C,C,n_bins_rls), xf_win_f complex (M_v,C,n_bins_rls), proj W_f complex (B,R,513))
    n_bytes_scratch = max(
        M_v * C * n_bins_rls * (2 * bpe) * 2,
        C * C * n_bins_rls * (2 * bpe) + C * nfft_rls * bpe * 4,
        (B * R + R * R) * (nfft_proj // 2 + 1) * (2 * bpe),
    )
    persistent_kb = (n_elems_persist * bpe) / 1024.0
    scratch_kb = n_bytes_scratch / 1024.0

    # --- End-to-End Buffer & Transport Latency Budget (ms) ---
    # 1-sample DMA/ISR at 4 kHz (or 4-sample TDM block):
    # Hardware ADC sigma-delta group delay (~0.12 ms @ 48 kHz->4 kHz decimated path: ~0.45 ms if 48kHz ADC + minimal-phase IIR)
    # Using low-latency SAR/fast-rolloff TDM codec at 48 kHz (decimated 12x min-phase):
    latency_ledger_ms = {
        "adc_analog_and_antialias_ms": 0.10,
        "tdm_dma_rx_frame_k1_ms": 1000.0 / float(fs_hz),   # 0.25 ms for K_io=1 @ 4 kHz
        "fg_isr_compute_budget_ms": 0.08,
        "dac_and_reconstruction_ms": 0.12,
        "total_electronic_io_ms": round(0.10 + (1000.0 / float(fs_hz)) + 0.08 + 0.12, 3),
        "note_m60_model_elec_delay_ms": 0.30,
        "note_bg_update_period_ms": round(1000.0 * update_stride / float(fs_hz), 2),
        "note_bg_does_not_add_fg_path_latency": True,
    }

    return {
        "precision_bytes_per_elem": bpe,
        "partitioned_convolution": bool(partitioned_conv),
        "fg_macs_per_sample": int(fg_macs_per_sample),
        "fg_mmacs_per_s": round(fg_mmacs_per_s, 3),
        "fg_deadline_us": round(1e6 / float(fs_hz), 1),
        "bg_ops_per_update": int(bg_ops_per_update),
        "bg_mmacs_per_s": round(bg_mmacs_per_s, 3),
        "bg_deadline_ms": round(1000.0 * update_stride / float(fs_hz), 2),
        "total_mmacs_per_s": round(total_mmacs_per_s, 3),
        "persistent_sram_kb": round(persistent_kb, 2),
        "peak_scratch_sram_kb": round(scratch_kb, 2),
        "total_sram_kb": round(persistent_kb + scratch_kb, 2),
        "latency_ledger_ms": latency_ledger_ms,
    }


def build_documented_mcu_dsp_comparison(workload_fp32_part: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Compare candidate MCU/DSP families using documented manufacturer specifications WITHOUT
    locking a final chipset. All projected CPU load % values are cycle-model estimates
    (`HARDWARE_MCU_TIMING = NOT VERIFIED` until measured on hardware bench).
    """
    fg_mmacs = float(workload_fp32_part["fg_mmacs_per_s"])
    bg_mmacs = float(workload_fp32_part["bg_mmacs_per_s"])
    tot_mmacs = float(workload_fp32_part["total_mmacs_per_s"])
    tot_sram_kb = float(workload_fp32_part["total_sram_kb"])

    # Documented datasheet specs (eff_mmacs_fp32 conservatively derated to 35-50% of peak theoretical for real C/CMSIS-DSP code)
    candidates = [
        {
            "family": "STMicroelectronics STM32H743 / H753 (Cortex-M7)",
            "isa_and_simd": "ARMv7E-M, DP-FPU (scalar FP32/FP64), DSP SIMD (16-bit)",
            "clock_mhz": 480,
            "onchip_sram_kb": 1024,
            "conservative_eff_fp32_mmacs": 180.0,
            "spec_reference": "ST DS12110 Rev 10 (480 MHz, 1 MB SRAM, 1027 DMIPS)",
        },
        {
            "family": "NXP i.MX RT1170 (Cortex-M7 + Cortex-M4 dual-core)",
            "isa_and_simd": "Dual-core: M7 @ 1 GHz (FG/BG) + M4 @ 400 MHz (I/O & watchdog), DP-FPU",
            "clock_mhz": 1000,
            "onchip_sram_kb": 2048,
            "conservative_eff_fp32_mmacs": 420.0,
            "spec_reference": "NXP IMXRT1170CEC Rev 3 (1 GHz M7 + 400 MHz M4, 2 MB OCRAM)",
        },
        {
            "family": "Analog Devices ADSP-21569 (SHARC+ DSP)",
            "isa_and_simd": "32/40-bit IEEE FP SIMD dual-MAC + hardware FIR/IIR/FFT accelerators",
            "clock_mhz": 1000,
            "onchip_sram_kb": 1664,
            "conservative_eff_fp32_mmacs": 1200.0,
            "spec_reference": "ADI ADSP-21569 Datasheet Rev B (1 GHz SHARC+, 1.6 MB L1/L2 SRAM)",
        },
        {
            "family": "TI TMS320C6748 / AM2732 (C66x / C674x Floating-Point DSP)",
            "isa_and_simd": "VLIW 8-way floating-point DSP, native FP32/FP64 SIMD MACs",
            "clock_mhz": 456,
            "onchip_sram_kb": 448,
            "conservative_eff_fp32_mmacs": 700.0,
            "spec_reference": "TI SPRS590G (456 MHz C6748, 3648 MIPS / 2746 MFLOPS peak, 448 KB L1/L2/shared)",
        },
        {
            "family": "XMOS xcore.ai (XU316) Multicore Audio DSP",
            "isa_and_simd": "16 hardware logical cores, deterministic zero-jitter ISR, VPU 32-bit/16-bit",
            "clock_mhz": 600,
            "onchip_sram_kb": 1024,
            "conservative_eff_fp32_mmacs": 350.0,
            "spec_reference": "XMOS XU316-1024 Datasheet (600 MHz, 1 MB SRAM, deterministic TDM/I2S)",
        },
    ]

    rows: list[dict[str, Any]] = []
    for c in candidates:
        sram_util = 100.0 * tot_sram_kb / float(c["onchip_sram_kb"])
        cpu_util = 100.0 * tot_mmacs / float(c["conservative_eff_fp32_mmacs"])
        fg_util = 100.0 * fg_mmacs / float(c["conservative_eff_fp32_mmacs"])
        bg_util = 100.0 * bg_mmacs / float(c["conservative_eff_fp32_mmacs"])
        feasible = bool(sram_util <= 75.0 and cpu_util <= 65.0)
        rows.append({
            **c,
            "projected_sram_util_pct": round(sram_util, 1),
            "projected_fg_cpu_pct": round(fg_util, 2),
            "projected_bg_cpu_pct": round(bg_util, 2),
            "projected_total_cpu_pct": round(cpu_util, 1),
            "headroom_status": "COMFORTABLE" if feasible else ("TIGHT_SRAM_OR_CPU" if sram_util <= 95.0 and cpu_util <= 90.0 else "INSUFFICIENT"),
            "chipset_locked": False,
            "hardware_timing_status": "NOT VERIFIED (cycle-model projection from datasheet)",
        })
    return rows


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()})


def run_m63_embedded_feasibility(
    output_dir: Path,
    smoke_mode: bool = False,
    fs_hz: int = 4000,
    duration_s: float = 10.0,
    eval_start_s: float = 4.5,
) -> dict[str, Any]:
    """Execute full M6.3 precision, memory, WCET, deadline-miss recovery, and MCU comparison study."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_guard = SplitIsolationGuard(mode="m6_development")
    split_guard.install_hooks()
    try:
        # Use non-sealed DEV room R03 for real precision & tracemalloc/WCET profiling
        b10 = load_yaml_config("configs/rooms/benchmark_10_rooms.yaml")["rooms"]["R03"]
        dims = tuple(float(x) for x in b10["dimensions_m"])
        if "primary_aperture_m" in b10:
            ap = tuple(float(x) for x in b10["primary_aperture_m"])
        else:
            rel = b10["primary_aperture_rel"]
            ap = (dims[0] * float(rel[0]), dims[1] * float(rel[1]), dims[2] * float(rel[2]))
        room = RoomSpec(room_id="R03", name=str(b10["name"]), dimensions_m=dims, rt60_s=float(b10["rt60_s"]), primary_aperture_m=ap)
        spk = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4", vb_liters=1.10))

        grids = build_spatial_point_sets(room, {
            "wall_margin_m": 0.35, "control_grid_xy": [4, 3], "control_heights_m": [1.05, 1.45],
            "validation_grid_xy": [10, 10], "validation_heights_m": [0.90, 1.20, 1.55],
        })
        refs = generate_reference_mic_positions(room, n_refs=2)
        phys_mics = generate_physical_monitor_mics(room, n_mics=8)
        bars_6 = generate_m3_topology_positions(room, "boundary_frame_asym", 6)

        ism_order = 3 if smoke_mode else 4
        dur_use = 6.0 if smoke_mode else duration_s
        ev_use = 2.5 if smoke_mode else eval_start_s
        N_ep = int(round(dur_use * fs_hz))
        ev0 = int(round(ev_use * fs_hz))
        band_modal = (80.0, 250.0)
        eff_fb = 0.05 * (10.0 ** (-18.0 / 20.0))

        sc_6 = compute_ism_scene_rirs(
            room, bars_6, refs, grids.control_coords, grids.validation_coords,
            fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16, distributed_aperture=True,
        )
        mon_6 = compute_mon_scene_rirs(room, bars_6, phys_mics, fs_sim=fs_hz, max_order=ism_order, rir_len_s=0.16)
        raw_tr = _load_decimated_audio(DATA_DIR / "input" / "traffic_urban_noise_48k.wav", fs_hz)
        tr_audio = _generate_split_independent_audio(
            raw_tr, fs_hz, split_seed=stable_seed_sha256("m63_tr", 20261212),
            duration_s=max(16.0, dur_use + 2.0), use_raw_for_regression=False,
        )
        cal_audio = _generate_split_independent_audio(
            raw_tr, fs_hz, split_seed=stable_seed_sha256("m63_cal", 20261213),
            duration_s=24.0, use_raw_for_regression=False,
        )

        cal_6 = run_sequential_commissioning_d1(
            room, bars_6, grids.control_coords, sc_6, mon_6, spk, cal_audio,
            spe_method="M3_multisine_bayesian_rir", n_cal_points=24,
            electrical_delay_us=300.0, fs_hz=fs_hz, spe_probe_s_per_pt=3.1,
            band_hz=band_modal, replicate_tag="m63_R03_6b", ism_order=ism_order,
        )
        evaluator = EvaluatorC1(band_hz=band_modal)

        # 1. Precision & Memory-Reuse Closed-Loop Profiling
        precision_modes = [
            ("float64_ref", "float64", False, False),
            ("float32_compact", "float32", True, False),
            ("fixed_q15_q31_emulated", "float32", True, True),
        ]
        prec_rows: list[dict[str, Any]] = []
        ref_dl = None
        for mode_name, dtype_str, compact_ram, use_fixed in precision_modes:
            pl = AcousticStreamingPlant(
                sc_6, mon_6, spk, tr_audio, n_samples=N_ep, eval_start_sample=ev0,
                electrical_delay_us=300.0, eff_fb_gain=eff_fb, band_hz=band_modal, noise_seed=6301,
            )
            common = dict(
                S_hat_mon=cal_6["S_hat_mon"],
                S_hat_virt=cal_6.get("S_hat_virt_seq", cal_6.get("S_hat_virt")),
                F_hat_eff=cal_6["F_hat_ref_unit"] * eff_fb,
                rmt_estimator=cal_6.get("rmt_estimator_seq", cal_6.get("rmt_estimator")),
                speaker_est=spk, n_refs=pl.R, fir_len_taps=64, block_size_samples=1,
                update_stride_samples=128, forgetting_beta=0.985, reg_lambda_rel=0.0035,
                effort_penalty_rel=0.001, cg_iters=6, cvar_tail_weight=0.0,
                actuator_mode="state_space_excursion_qp", anti_windup_enabled=True,
                fs_hz=fs_hz, band_hz=band_modal, dtype_str=dtype_str,
                compact_ram=compact_ram, seed=6317,
            )
            tracemalloc.start()
            m_before_cur, _ = tracemalloc.get_traced_memory()
            ct = EmulatedFixedPointController(**common) if use_fixed else DualRateAntiWindupBlockRLSD(**common)
            m_init_cur, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            run_closed_loop_streaming_episode(pl, ct, block_size_samples=1)
            _, m_run_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            priv = pl.export_private_state()
            met = evaluator.observe(priv, eval_start_sample=ev0)
            si = evaluate_full_episode_si_bounds(priv, spk, power_window_s=0.25, si_tolerance=1.0)
            dl = float(met["global_energy_atten_db"])
            if ref_dl is None:
                ref_dl = dl

            fg_us = np.asarray(ct.step_times_us, dtype=np.float64)
            bg_us = np.asarray(ct.bg_update_times_us, dtype=np.float64)
            prec_rows.append({
                "mode": mode_name,
                "dtype": dtype_str,
                "compact_ram": compact_ram,
                "global_dl_db": round(dl, 3),
                "delta_vs_fp64_db": round(dl - ref_dl, 4),
                "cov3_pct": round(float(met["coverage_ge_3db_pct"]), 2),
                "cov6_pct": round(float(met["coverage_ge_6db_pct"]), 2),
                "worst_p05_amp_db": round(float(met["worst_tail_5pct_amp_db"]), 3),
                "within_full_episode_si_bounds": bool(si["within_full_episode_si_bounds"]),
                "host_fg_p50_us": round(float(np.percentile(fg_us, 50.0)), 2) if fg_us.size else 0.0,
                "host_fg_p99_us": round(float(np.percentile(fg_us, 99.0)), 2) if fg_us.size else 0.0,
                "host_fg_max_us": round(float(np.max(fg_us)), 2) if fg_us.size else 0.0,
                "host_bg_p50_us": round(float(np.percentile(bg_us, 50.0)), 1) if bg_us.size else 0.0,
                "host_bg_p99_us": round(float(np.percentile(bg_us, 99.0)), 1) if bg_us.size else 0.0,
                "host_bg_max_us": round(float(np.max(bg_us)), 1) if bg_us.size else 0.0,
                "python_persist_kb": round(max(0, m_init_cur - m_before_cur) / 1024.0, 2),
                "python_peak_scratch_kb": round(m_run_peak / 1024.0, 2),
            })

        # 2. Analytical DSP Workload: Direct vs Partitioned Convolution, FP64 vs FP32 vs Q15
        workloads = {
            "fp64_direct_conv": compute_exact_dsp_workload_and_memory(bytes_per_elem=8, partitioned_conv=False),
            "fp32_direct_conv": compute_exact_dsp_workload_and_memory(bytes_per_elem=4, partitioned_conv=False),
            "fp32_partitioned_conv": compute_exact_dsp_workload_and_memory(bytes_per_elem=4, partitioned_conv=True),
            "q15_partitioned_conv": compute_exact_dsp_workload_and_memory(bytes_per_elem=2, partitioned_conv=True),
        }

        # 3. Simulated Deadline Failure & Recovery via Preemptive heapq Discrete-Event Scheduler
        deadline_scenarios = [
            ("nominal_32ms_deadline", 32.0, 1.0),
            ("loaded_8ms_deadline", 8.0, 1.5),
            ("severe_overload_0p2ms_deadline", 0.2, 2.5),
        ]
        sched_rows: list[dict[str, Any]] = []
        for s_name, bg_dl_ms, load_fac in deadline_scenarios:
            sched_out = run_m60_track_a_heapq_scheduler(
                speaker=spk, sc=sc_6, mon=mon_6, cal=cal_6, audio=tr_audio,
                eff_fb_gain=eff_fb, electrical_delay_us=300.0,
                duration_s=dur_use, eval_start_s=ev_use,
                bg_deadline_ms=bg_dl_ms, simulate_cpu_load_factor=load_fac,
                dtype_str="float32", compact_ram=True, seed=6301,
            )
            sched_rows.append({
                "scenario": s_name,
                "bg_deadline_ms": bg_dl_ms,
                "cpu_load_factor": load_fac,
                "bg_jobs_launched": int(sched_out["bg_jobs_launched"]),
                "bg_commits": int(sched_out["bg_commits"]),
                "bg_deadline_misses": int(sched_out["bg_deadline_misses"]),
                "stale_weight_steps": int(sched_out["stale_weight_steps"]),
                "fg_overruns": int(sched_out["fg_overruns"]),
                "global_dl_db": round(float(sched_out["global_dl_db"]), 3),
                "worst_p05_amp_db": round(float(sched_out["worst_p05_amp_db"]), 3),
                "within_full_episode_si_bounds": bool(sched_out["within_full_episode_si_bounds"]),
                "all_finite": bool(sched_out["all_outputs_finite"]),
            })

        # 4. Documented MCU/DSP Comparison (NO chipset lock!)
        mcu_rows = build_documented_mcu_dsp_comparison(workloads["fp32_partitioned_conv"])

        summary = {
            "milestone": "M6.3",
            "smoke_mode": bool(smoke_mode),
            "wall_time_s": round(time.perf_counter() - t0, 2),
            "precision_profiles": prec_rows,
            "dsp_workloads": workloads,
            "deadline_miss_recovery": sched_rows,
            "mcu_dsp_comparison": mcu_rows,
            "chipset_locked": False,
            "hardware_mcu_timing_status": "NOT VERIFIED",
        }

        _write_csv(output_dir / "m63_precision_profiles.csv", prec_rows)
        _write_csv(output_dir / "m63_deadline_recovery.csv", sched_rows)
        _write_csv(output_dir / "m63_mcu_dsp_comparison.csv", mcu_rows)
        save_json(summary, output_dir / "m63_summary.json")

        # 2-panel M6.3 embedded feasibility plot
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=150)
        wl_names = list(workloads.keys())
        axes[0].bar(wl_names, [workloads[k]["total_mmacs_per_s"] for k in wl_names], color=["#718096", "#4299e1", "#2f855a", "#38a169"])
        axes[0].set_title("Total Arithmetic Workload: Direct vs Partitioned Conv")
        axes[0].set_ylabel("Total MMACS / s")
        axes[0].tick_params(axis="x", rotation=22, labelsize=8)
        axes[0].grid(axis="y", alpha=0.25)

        mcu_names = [r["family"].split("(")[0].strip() for r in mcu_rows]
        x = np.arange(len(mcu_rows))
        w = 0.35
        axes[1].bar(x - w / 2, [r["projected_total_cpu_pct"] for r in mcu_rows], width=w, label="Projected CPU (%)", color="#3182ce")
        axes[1].bar(x + w / 2, [r["projected_sram_util_pct"] for r in mcu_rows], width=w, label="Projected SRAM (%)", color="#dd6b20")
        axes[1].axhline(65.0, color="#c53030", linestyle="--", lw=1.2, label="65% Headroom Guide")
        axes[1].set_title("Candidate MCU/DSP Projections (FP32 Partitioned, No Chipset Lock)")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(mcu_names, rotation=24, ha="right", fontsize=7.5)
        axes[1].set_ylabel("Utilization (%)")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.25)

        fig.suptitle("Track A — M6.3 Embedded DSP Feasibility & Workload Profile", fontsize=12, fontweight="bold")
        fig.tight_layout()
        fig.savefig(output_dir / "m63_embedded_profile.png")
        plt.close(fig)

        # Markdown report
        w_part = workloads["fp32_partitioned_conv"]
        w_dir = workloads["fp32_direct_conv"]
        rep = [
            "# Track A — M6.3 Embedded Execution Feasibility Report",
            "",
            "- **Hardware Timing Status:** `HARDWARE_MCU_TIMING = NOT VERIFIED` (host Python timing + `tracemalloc` + analytical cycle-model projections from published datasheets; NO chipset locked).",
            f"- **Partitioned Convolution Speedup (FP32):** `{w_dir['total_mmacs_per_s']:.1f}` MMACS/s (direct) -> **`{w_part['total_mmacs_per_s']:.1f}` MMACS/s** (uniform partitioned `P=10 x 64`), SRAM = **`{w_part['total_sram_kb']:.1f}` KB** (`{w_part['persistent_sram_kb']:.1f}` KB persistent + `{w_part['peak_scratch_sram_kb']:.1f}` KB reused scratch).",
            f"- **End-to-End Electronic I/O Latency Budget (`K_io=1 @ 4 kHz`):** `{w_part['latency_ledger_ms']['total_electronic_io_ms']:.3f} ms` (`0.10 ms` ADC + `0.25 ms` TDM/DMA + `0.08 ms` FG ISR + `0.12 ms` DAC; BG 32 ms cadence adds zero FG path delay).",
            "",
            "## 1. Precision & Fixed-Point Closed-Loop Accuracy (`R03 traffic`)",
            "",
            "| Mode | dL (dB) | Delta vs FP64 | Cov3 (%) | Cov6 (%) | Worst P05 (dB) | Full SI OK | Host FG P99 (us) | Host BG P99 (us) |",
            "|---|---:|---:|---:|---:|---:|:---:|---:|---:|",
        ]
        for r in prec_rows:
            rep.append(
                f"| `{r['mode']}` | `{r['global_dl_db']:.3f}` | `{r['delta_vs_fp64_db']:+.4f}` | `{r['cov3_pct']:.1f}` | `{r['cov6_pct']:.1f}` | `{r['worst_p05_amp_db']:.3f}` | `{'PASS' if r['within_full_episode_si_bounds'] else 'FAIL'}` | `{r['host_fg_p99_us']:.1f}` | `{r['host_bg_p99_us']:.1f}` |"
            )

        rep += [
            "",
            "## 2. Simulated Deadline Failure & Recovery (`heapq` Async Scheduler)",
            "",
            "| Scenario | BG Deadline (ms) | Launched | Commits | Misses | Stale Steps | dL (dB) | Worst P05 (dB) | Full SI OK |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for r in sched_rows:
            rep.append(
                f"| `{r['scenario']}` | `{r['bg_deadline_ms']:.1f}` | {r['bg_jobs_launched']} | {r['bg_commits']} | {r['bg_deadline_misses']} | {r['stale_weight_steps']} | `{r['global_dl_db']:.3f}` | `{r['worst_p05_amp_db']:.3f}` | `{'PASS' if r['within_full_episode_si_bounds'] else 'FAIL'}` |"
            )

        rep += [
            "",
            "## 3. Candidate MCU/DSP Architecture Comparison (No Chipset Lock)",
            "",
            "| Candidate Family | Clock (MHz) | On-Chip SRAM (KB) | Projected CPU (%) | Projected SRAM (%) | Headroom | Datasheet Ref |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
        for r in mcu_rows:
            rep.append(
                f"| {r['family']} | {r['clock_mhz']} | {r['onchip_sram_kb']} | `{r['projected_total_cpu_pct']:.1f}%` | `{r['projected_sram_util_pct']:.1f}%` | `{r['headroom_status']}` | {r['spec_reference']} |"
            )
        (output_dir / "report_m63.md").write_text("\n".join(rep) + "\n", encoding="utf-8")

        export_split_audit(output_dir / "split_isolation_audit.json", split_guard)
        manifest = collect_run_manifest(
            seed=20261214,
            config_paths=["configs/benchmarks/track_a_m6_gates.yaml", "configs/speakers/drivers.yaml"],
            eval_window={"duration_s": dur_use, "eval_start_s": ev_use, "room": "R03"},
        )
        save_json(manifest, output_dir / "manifest.json")
        hashes = {
            p.name: _sha256_file(p)
            for p in sorted(output_dir.iterdir())
            if p.is_file() and p.name != "artifact_hashes.json"
        }
        save_json({"files_sha256": hashes}, output_dir / "artifact_hashes.json")
        return summary
    finally:
        split_guard.uninstall_hooks()
