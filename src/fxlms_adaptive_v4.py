"""
fxlms_adaptive_v4.py
True Adaptive MIMO Leaky Normalized FxLMS Engine — V4.0

Features:
  1. Online Secondary Path Estimation (SPE) via low-level uncorrelated probe noise
     using NLMS identification during calibration / tracking phase.
  2. Real-time sample-by-sample Numba-JIT Normalized Leaky MIMO FxLMS:
       e_e(n) = d_e(n) - sum_b (G_be * u_phys_b)(n)
       W_b(n+1) = (1 - leak) * W_b(n) + mu * sum_e (e_bp_e(n) * xf_be(n)) / norm_power
  3. Full physical loudspeaker chain inside the real-time loop:
       - Thiele-Small sealed-box HPF + 80 Hz protection HPF + 700 Hz spatial LP + Le rolloff
       - Hardware loop latency (loop_delay_us: 12 us ADAU1777 vs 100 us 96k vs 500 us)
       - Soft excursion Xmax tanh limiter
  4. Multi-bar topology support: 2, 4, 6, 8 bars seamlessly
  5. Convergence diagnostics: block-wise residual MSE (dB) + SPE normalized misalignment (dB)
"""

import os
import time
import numpy as np
import scipy.signal as signal
from numba import njit

FS = 48000


class OnlineSecondaryPathEstimator:
    """
    Identifies secondary acoustic paths G_hat[b, e] = bar_b -> speaker -> err_mic_e
    using uncorrelated pseudo-random probe noise and NLMS adaptation.
    """

    def __init__(self, n_bars: int, path_len: int = 384, fs: int = FS):
        self.n_bars = n_bars
        self.L = path_len
        self.fs = fs

    def estimate_paths(self, true_paths: np.ndarray, duration_sec: float = 1.5,
                       snr_probe_db: float = -25.0, mu_spe: float = 0.25) -> tuple:
        """
        Runs online NLMS identification of `true_paths` (shape: B x B x L_g)
        using uncorrelated white-noise probes on each bar in the presence of
        simulated background ambient disturbance.
        Returns: (G_hat [B x B x L], misalignment_curve_db)
        """
        B = self.n_bars
        L = self.L
        N = int(duration_sec * self.fs)
        rng = np.random.default_rng(2026)

        # Uncorrelated broadband probes per bar (scaled to realistic calibration level)
        probes = rng.standard_normal((B, N)) * 0.05
        # Simulated ambient background noise at error mics
        ambient = rng.standard_normal((B, N)) * (0.05 * (10.0 ** (snr_probe_db / 20.0)))

        # Synthesize true error mic responses to probes
        err_meas = ambient.copy()
        for e in range(B):
            for b in range(B):
                g_true = true_paths[b, e]
                conv = signal.fftconvolve(probes[b], g_true)[:N]
                err_meas[e] += conv

        # Run NLMS per secondary path (diagonal + cross-coupling)
        G_hat = np.zeros((B, B, L), dtype=np.float64)
        misalign_history = []
        block_eval = int(0.05 * self.fs)

        # Vectorized Numba identification kernel call
        true_trunc = np.zeros((B, B, L), dtype=np.float64)
        L_copy = min(L, true_paths.shape[2])
        true_trunc[:, :, :L_copy] = true_paths[:, :, :L_copy]

        G_hat, misalign_history = _numba_spe_nlms(
            probes, err_meas, true_trunc, B, L, N, mu_spe, block_eval
        )
        return G_hat, np.array(misalign_history)


@njit(fastmath=True)
def _numba_spe_nlms(probes, err_meas, true_trunc, B, L, N, mu_spe, block_eval):
    G_hat = np.zeros((B, B, L), dtype=np.float64)
    n_eval = N // block_eval
    misalign_db = np.zeros(n_eval, dtype=np.float64)
    eval_idx = 0

    for n in range(L, N):
        for e in range(B):
            # Predict total probe contribution at mic e
            y_hat = 0.0
            power_sum = 1e-6
            for b in range(B):
                for k in range(L):
                    val = probes[b, n - k]
                    y_hat += G_hat[b, e, k] * val
                    power_sum += val * val
            err_k = err_meas[e, n] - y_hat
            step = mu_spe * err_k / power_sum
            for b in range(B):
                for k in range(L):
                    G_hat[b, e, k] += step * probes[b, n - k]

        if (n + 1) % block_eval == 0 and eval_idx < n_eval:
            num = 0.0
            den = 1e-12
            for b in range(B):
                for e in range(B):
                    for k in range(L):
                        diff = true_trunc[b, e, k] - G_hat[b, e, k]
                        num += diff * diff
                        den += true_trunc[b, e, k] * true_trunc[b, e, k]
            misalign_db[eval_idx] = 10.0 * np.log10(max(num, 1e-12) / den)
            eval_idx += 1

    return G_hat, misalign_db


@njit(fastmath=True)
def _sos_step(sos_mat, n_sec, zi, x_in):
    """Single-sample Direct Form II Transposed SOS IIR filter step for Numba."""
    x = x_in
    for s in range(n_sec):
        b0 = sos_mat[s, 0]
        b1 = sos_mat[s, 1]
        b2 = sos_mat[s, 2]
        a1 = sos_mat[s, 4]
        a2 = sos_mat[s, 5]
        y = b0 * x + zi[s, 0]
        zi[s, 0] = b1 * x - a1 * y + zi[s, 1]
        zi[s, 1] = b2 * x - a2 * y
        x = y
    return x


@njit(fastmath=True)
def _numba_mimo_fxlms(
    ref_sig,
    err_primary,      # (B, N)
    xf_all,           # (B, B, N) filtered-X reference signals per (b, e)
    G_true,           # (B, B, L_g) room-only secondary RIRs
    sos_spk,          # (n_sec, 6) physical speaker SOS filter
    sos_err_bp,       # (n_sec_e, 6) error-path 70-750Hz bandpass SOS
    B, L_w, L_g, N,
    delay_samp,
    v_sat,
    mu,
    leak,
    mse_blk_len
):
    W = np.zeros((B, L_w), dtype=np.float64)
    u_speakers = np.zeros((B, N), dtype=np.float64)
    err_out = np.zeros((B, N), dtype=np.float64)

    n_sec_spk = sos_spk.shape[0]
    n_sec_err = sos_err_bp.shape[0]
    zi_spk = np.zeros((B, n_sec_spk, 2), dtype=np.float64)
    zi_err = np.zeros((B, n_sec_err, 2), dtype=np.float64)

    # Ring buffers for u_phys (speaker output after physical chain + delay)
    u_hist = np.zeros((B, L_g), dtype=np.float64)
    # Delay ring buffer for hardware loop latency
    d_buf_len = max(1, delay_samp + 2)
    u_del_buf = np.zeros((B, d_buf_len), dtype=np.float64)
    d_ptr = 0

    n_mse = N // mse_blk_len
    mse_prim_db = np.zeros(n_mse, dtype=np.float64)
    mse_err_db = np.zeros(n_mse, dtype=np.float64)

    acc_prim = 0.0
    acc_err = 0.0
    mse_idx = 0

    start_n = max(L_w, L_g)
    for n in range(N):
        # 1. Compute raw control output u_raw[b] = W[b] . x(n..n-Lw+1)
        #    and push through hardware loop delay + physical speaker chain + tanh
        for b in range(B):
            u_raw = 0.0
            if n >= L_w:
                for k in range(L_w):
                    u_raw += W[b, k] * ref_sig[n - k]
            else:
                for k in range(n + 1):
                    u_raw += W[b, k] * ref_sig[n - k]

            # Hardware loop latency ring buffer
            if delay_samp > 0:
                u_del_buf[b, d_ptr] = u_raw
                read_ptr = (d_ptr - delay_samp + d_buf_len) % d_buf_len
                u_delayed = u_del_buf[b, read_ptr]
            else:
                u_delayed = u_raw

            # Physical speaker linear TS + 80Hz HPF + 700Hz LP + Le rolloff
            u_lin = _sos_step(sos_spk, n_sec_spk, zi_spk[b], u_delayed)
            # Soft excursion Xmax saturation
            u_phys = v_sat * np.tanh(u_lin / v_sat)
            u_speakers[b, n] = u_phys

            # Shift into u_hist (newest at index 0)
            for k in range(L_g - 1, 0, -1):
                u_hist[b, k] = u_hist[b, k - 1]
            u_hist[b, 0] = u_phys

        if delay_samp > 0:
            d_ptr = (d_ptr + 1) % d_buf_len

        # 2. Synthesize true acoustic error at all B error mics & filter error for weight update
        e_bp_vec = np.zeros(B, dtype=np.float64)
        for e in range(B):
            sec_e = 0.0
            for b in range(B):
                for k in range(L_g):
                    sec_e += G_true[b, e, k] * u_hist[b, k]
            err_n = err_primary[e, n] - sec_e
            err_out[e, n] = err_n

            # Accumulate full-band error power for convergence log
            acc_prim += err_primary[e, n] * err_primary[e, n]
            acc_err += err_n * err_n

            # Band-limited error signal (70-750 Hz) prevents out-of-band pumping
            e_bp_vec[e] = _sos_step(sos_err_bp, n_sec_err, zi_err[e], err_n)

        # 3. Normalized Leaky MIMO FxLMS weight update (after filter warm-up)
        if n >= start_n:
            for b in range(B):
                # Compute normalization power with impulsive regularization floor (0.15 * B)
                # Prevents step-size spikes on leading edges of construction/impulsive bursts
                pow_b = 0.15 * B
                for e in range(B):
                    for k in range(L_w):
                        xf_val = xf_all[b, e, n - k]
                        pow_b += xf_val * xf_val

                step_norm = mu / pow_b
                one_minus_leak = 1.0 - leak

                for k in range(L_w):
                    grad = 0.0
                    for e in range(B):
                        grad += e_bp_vec[e] * xf_all[b, e, n - k]
                    w_new = one_minus_leak * W[b, k] + step_norm * grad
                    if w_new > 2.0:
                        w_new = 2.0
                    elif w_new < -2.0:
                        w_new = -2.0
                    W[b, k] = w_new

        if (n + 1) % mse_blk_len == 0 and mse_idx < n_mse:
            mse_prim_db[mse_idx] = 10.0 * np.log10(max(acc_prim / (B * mse_blk_len), 1e-14))
            mse_err_db[mse_idx] = 10.0 * np.log10(max(acc_err / (B * mse_blk_len), 1e-14))
            acc_prim = 0.0
            acc_err = 0.0
            mse_idx += 1

    return W, u_speakers, err_out, mse_prim_db, mse_err_db


class MimoFxLMSAdaptiveV4:
    """
    Adaptive MIMO Leaky Normalized FxLMS controller supporting 2, 4, 6, or 8 bars.
    """

    def __init__(self, room_model, speaker_model, fs: int = FS,
                 filter_len: int = 512, sec_len: int = 640,
                 mu: float = None, leak: float = 2e-6, loop_delay_us: float = 12.0):
        self.room = room_model
        self.spk = speaker_model
        self.fs = fs
        self.n_bars = room_model.n_bars
        self.bar_ids = room_model.bar_ids
        self.L_w = filter_len
        self.L_g = sec_len
        # Scale step-size inversely with bar count to preserve MIMO loop stability across 2/4/6/8 bars
        if mu is None:
            self.mu = float(np.clip(0.0020 / self.n_bars, 0.00025, 0.0010))
        else:
            self.mu = float(mu)
        self.leak = leak
        self.loop_delay_us = loop_delay_us

        # Band-pass error weighting filter (70-750 Hz) for stable modal + boundary control
        self.sos_err_bp = signal.butter(
            2, [70.0 / (fs / 2.0), 750.0 / (fs / 2.0)], btype='bandpass', output='sos'
        )

        # Build true acoustic room-only secondary path matrix G_room (B x B x L_g)
        B = self.n_bars
        self.G_room = np.zeros((B, B, self.L_g), dtype=np.float64)
        for ib, bid in enumerate(self.bar_ids):
            for ie, eid in enumerate(self.bar_ids):
                rir = self.room.rirs[f"bar_{bid}_to_err_mic_{eid}"]
                lc = min(len(rir), self.L_g)
                self.G_room[ib, ie, :lc] = rir[:lc]

        # Build effective secondary path matrix G_eff (including speaker IR + loop delay)
        self.G_eff_true = np.zeros((B, B, self.L_g), dtype=np.float64)
        delay_samp = int(round(self.loop_delay_us * 1e-6 * self.fs))
        for ib in range(B):
            for ie in range(B):
                # Convolve room RIR with linear speaker response
                g_spk = signal.fftconvolve(self.G_room[ib, ie], self.spk.linear_ir)[:self.L_g]
                if delay_samp > 0 and delay_samp < self.L_g:
                    g_del = np.zeros(self.L_g)
                    g_del[delay_samp:] = g_spk[:self.L_g - delay_samp]
                    self.G_eff_true[ib, ie] = g_del
                else:
                    self.G_eff_true[ib, ie] = g_spk

        # Online Secondary Path Estimation (calibration phase)
        spe = OnlineSecondaryPathEstimator(n_bars=B, path_len=self.L_g, fs=self.fs)
        self.G_hat, self.spe_misalign_db = spe.estimate_paths(
            self.G_eff_true, duration_sec=0.6, snr_probe_db=-24.0, mu_spe=0.25
        )

    def run(self, noise_audio: np.ndarray, source_name: str = "traffic",
            eval_positions: list = None) -> dict:
        """
        Executes real-time adaptive MIMO FxLMS across `noise_audio` and computes
        full-RIR acoustic residuals at all requested measurement points.
        """
        N = len(noise_audio)
        B = self.n_bars
        delay_samp = int(round(self.loop_delay_us * 1e-6 * self.fs))

        # 1. Primary sound field at ref_mic, error_mics, and measurement positions
        ref_raw = signal.fftconvolve(noise_audio, self.room.rirs[f"{source_name}_to_ref_mic"])[:N]
        # Calibrated microphone preamp gain (normalizes ref RMS to ~0.35 for optimal DSP fixed-point dynamic range)
        ref_rms = max(float(np.sqrt(np.mean(ref_raw ** 2))), 1e-9)
        ref_gain = 0.35 / ref_rms
        ref_sig = ref_raw * ref_gain

        err_primary = np.zeros((B, N), dtype=np.float64)
        for ie, eid in enumerate(self.bar_ids):
            err_primary[ie] = signal.fftconvolve(noise_audio, self.room.rirs[f"{source_name}_to_err_mic_{eid}"])[:N]

        # 2. Compute Filtered-X references using online-estimated G_hat
        #    Apply the exact same error-path bandpass sos_err_bp to xf_all so gradient phase stays aligned!
        xf_all = np.zeros((B, B, N), dtype=np.float64)
        for ib in range(B):
            for ie in range(B):
                xf_raw = signal.fftconvolve(ref_sig, self.G_hat[ib, ie])[:N]
                xf_all[ib, ie] = signal.sosfilt(self.sos_err_bp, xf_raw)

        # 3. Run real-time Numba MIMO FxLMS core
        mse_blk_len = int(0.10 * self.fs)  # 100 ms convergence tracking blocks
        W_final, u_speakers, err_out, mse_prim_db, mse_err_db = _numba_mimo_fxlms(
            ref_sig, err_primary, xf_all, self.G_room,
            self.spk.sos_chain, self.sos_err_bp,
            B, self.L_w, self.L_g, N,
            delay_samp, self.spk.v_sat, self.mu, self.leak, mse_blk_len
        )

        # 4. Synthesize full-RIR acoustic field at room measurement positions
        if eval_positions is None:
            eval_positions = ["center", "corner", "corridor", "desk", "sofa", "doorway"]

        meas_primary = {}
        meas_active = {}
        for pos in eval_positions:
            p_key = f"{source_name}_to_{pos}"
            if p_key not in self.room.rirs:
                continue
            prim_pos = signal.fftconvolve(noise_audio, self.room.rirs[p_key])[:N]
            sec_pos = np.zeros(N, dtype=np.float64)
            for ib, bid in enumerate(self.bar_ids):
                rir_b = self.room.rirs[f"bar_{bid}_to_{pos}"]
                sec_pos += signal.fftconvolve(u_speakers[ib], rir_b)[:N]
            meas_primary[pos] = prim_pos
            meas_active[pos] = prim_pos - sec_pos

        return {
            "W_final": W_final,
            "u_speakers": u_speakers,
            "err_primary": err_primary,
            "err_residual": err_out,
            "meas_primary": meas_primary,
            "meas_active": meas_active,
            "mse_primary_db": mse_prim_db,
            "mse_residual_db": mse_err_db,
            "spe_misalign_db": self.spe_misalign_db,
            "loop_delay_us": self.loop_delay_us,
            "n_bars": self.n_bars,
            "source_name": source_name,
        }


if __name__ == "__main__":
    import soundfile as sf
    from room_physics_v4 import RoomAcousticsModelV4
    from speaker_model_v4 import SpeakerModelV4

    t0 = time.time()
    room = RoomAcousticsModelV4(n_bars=4, max_order=6)
    room.compute_all_rirs(verbose=True)
    spk = SpeakerModelV4(fs=FS, v_sat=0.85, upper_lp_hz=700.0)
    fxlms = MimoFxLMSAdaptiveV4(room, spk, mu=0.08, leak=1e-4, loop_delay_us=12.0)
    print(f"SPE final misalignment: {fxlms.spe_misalign_db[-1]:.2f} dB")

    traffic, _ = sf.read(r"C:\Users\MINHDUC\.gemini\antigravity\scratch\acoustic_sim_v31\data\input\traffic_urban_noise_48k.wav")
    res = fxlms.run(traffic, source_name="traffic")
    elapsed = time.time() - t0
    print(f"Adaptive FxLMS completed in {elapsed:.2f}s")
    print(f"Initial err MSE: {res['mse_primary_db'][0]:.2f} dB -> Final err MSE: {res['mse_residual_db'][-1]:.2f} dB")
    for pos in ["center", "corner", "desk", "sofa", "doorway"]:
        s0 = slice(int(5.0 * FS), int(19.0 * FS))
        p_rms = np.sqrt(np.mean(res["meas_primary"][pos][s0] ** 2))
        a_rms = np.sqrt(np.mean(res["meas_active"][pos][s0] ** 2))
        dL = 20.0 * np.log10(max(p_rms, 1e-12) / max(a_rms, 1e-12))
        print(f"  Pos {pos:<8}: Broadband dL = {dL:+.2f} dB")
