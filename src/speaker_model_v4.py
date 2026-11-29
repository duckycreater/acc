"""
speaker_model_v4.py
Physical Loudspeaker & Loop Latency Model — V4.0

Models the real-world micro-enclosure acoustic bar driver (0.8 - 1.2 L sealed box):
  1. Thiele-Small sealed-box 2nd-order high-pass response (Fc, Qtc from Vas/Vb)
  2. Safety excursion protection high-pass filter (fc = 80 Hz)
  3. Voice-coil inductance (Le = 0.30 mH) RL roll-off & phase/group delay
  4. Spatial coherence band-limit low-pass (700 Hz for ANC path)
  5. Soft excursion Xmax saturation limiter without distorting block RMS
  6. Parameterized hardware loop latency (fractional microsecond delay)
"""

import numpy as np
import scipy.signal as signal

FS = 48000
SPEED_OF_SOUND = 343.0
AIR_DENSITY = 1.204

TS_PARAMS = {
    "Fs":   65.0,     # Free-air resonance (Hz)
    "Qts":  0.52,     # Total driver Q
    "Vas":  1.0e-3,   # Equivalent compliance volume (1.0 L = 1e-3 m^3)
    "Vb":   1.0e-3,   # Sealed enclosure volume (1.0 L = 1e-3 m^3)
    "Xmax": 3.5e-3,   # Peak linear excursion (3.5 mm)
    "Re":   4.0,      # Voice coil DC resistance (Ohm)
    "Le":   0.30e-3,  # Voice coil inductance (0.30 mH)
    "Bl":   4.2,      # Force factor (N/A)
    "Sd":   28.3e-4,  # Effective piston area (m^2)
    "Vmax": 12.0,     # Amplifier rail voltage limit (V peak)
}


def compute_sealed_box_params(params: dict) -> dict:
    """Computes sealed-box Fc, Qtc, and voice-coil inductance corner f_Le."""
    alpha = params["Vas"] / params["Vb"]
    fc = params["Fs"] * np.sqrt(1.0 + alpha)
    qtc = params["Qts"] * np.sqrt(1.0 + alpha)
    f_le = params["Re"] / (2.0 * np.pi * params["Le"])
    return {
        "alpha": float(alpha),
        "Fc_hz": float(fc),
        "Qtc": float(qtc),
        "f_Le_hz": float(f_le),
    }


def _design_second_order_hp_bilinear(fc: float, qtc: float, fs: int):
    """Designs a digital 2nd-order high-pass IIR filter matching exact (Fc, Qtc)."""
    w0 = 2.0 * np.pi * fc
    b_s = [1.0, 0.0, 0.0]
    a_s = [1.0, w0 / qtc, w0 ** 2]
    b_z, a_z = signal.bilinear(b_s, a_s, fs=fs)
    return b_z, a_z


class SpeakerModelV4:
    """
    Physical loudspeaker and loop-latency simulator supporting both
    full-buffer processing (`apply`) and stateful block-by-block processing (`apply_block`).
    """

    def __init__(self, fs: int = FS, params: dict = None, v_sat: float = 0.85, upper_lp_hz: float = 700.0):
        self.fs = fs
        self.p = dict(TS_PARAMS if params is None else params)
        self.v_sat = v_sat
        self.upper_lp_hz = upper_lp_hz
        self.box = compute_sealed_box_params(self.p)
        self._build_filters()
        self.reset_state()

    def _build_filters(self):
        fs = self.fs
        self.b_ts, self.a_ts = _design_second_order_hp_bilinear(
            self.box["Fc_hz"], self.box["Qtc"], fs
        )
        self.b_safe, self.a_safe = signal.butter(2, 80.0 / (fs / 2.0), btype='high')
        if self.upper_lp_hz is not None and self.upper_lp_hz < fs / 2.0 - 500.0:
            self.b_lp, self.a_lp = signal.butter(2, self.upper_lp_hz / (fs / 2.0), btype='low')
        else:
            self.b_lp, self.a_lp = np.array([1.0]), np.array([1.0])

        f_le = min(self.box["f_Le_hz"], fs / 2.0 - 200.0)
        w_le = 2.0 * np.pi * f_le
        self.b_le, self.a_le = signal.bilinear([w_le], [1.0, w_le], fs=fs)

        sos_ts = signal.tf2sos(self.b_ts, self.a_ts)
        sos_safe = signal.tf2sos(self.b_safe, self.a_safe)
        sos_lp = signal.tf2sos(self.b_lp, self.a_lp)
        sos_le = signal.tf2sos(self.b_le, self.a_le)
        self.sos_chain = np.vstack([sos_ts, sos_safe, sos_lp, sos_le])

        imp = np.zeros(512)
        imp[0] = 1.0
        self.linear_ir = signal.sosfilt(self.sos_chain, imp)

    def reset_state(self, delay_samples: int = 0):
        self.zi_sos = np.zeros((self.sos_chain.shape[0], 2), dtype=np.float64)
        self.delay_samples = max(0, int(delay_samples))
        self.delay_buf = np.zeros(max(1, self.delay_samples), dtype=np.float64)

    def apply_linear_chain(self, x: np.ndarray, stateful: bool = False) -> np.ndarray:
        if stateful:
            y, self.zi_sos = signal.sosfilt(self.sos_chain, x, zi=self.zi_sos)
            return y
        return signal.sosfilt(self.sos_chain, x)

    def apply_nonlinear_limiter(self, y: np.ndarray) -> np.ndarray:
        return self.v_sat * np.tanh(y / self.v_sat)

    def apply_block(self, x_blk: np.ndarray) -> np.ndarray:
        n = len(x_blk)
        if self.delay_samples > 0:
            joined = np.concatenate([self.delay_buf, x_blk])
            x_del = joined[:n]
            self.delay_buf = joined[n:n + self.delay_samples]
        else:
            x_del = x_blk
        y_lin = self.apply_linear_chain(x_del, stateful=True)
        return self.apply_nonlinear_limiter(y_lin)

    def apply(self, x: np.ndarray, loop_delay_us: float = 12.0, fractional_delay: bool = True) -> np.ndarray:
        N = len(x)
        delay_sec = loop_delay_us * 1e-6
        delay_samp = delay_sec * self.fs

        if delay_samp > 0.0:
            if fractional_delay:
                nfft = int(2 ** np.ceil(np.log2(N + 256)))
                freqs = np.fft.rfftfreq(nfft, d=1.0 / self.fs)
                X = np.fft.rfft(x, n=nfft)
                phase_shift = np.exp(-1j * 2.0 * np.pi * freqs * delay_sec)
                x_del = np.fft.irfft(X * phase_shift, n=nfft)[:N]
            else:
                d_int = int(round(delay_samp))
                x_del = np.zeros(N)
                if d_int < N:
                    x_del[d_int:] = x[:N - d_int]
        else:
            x_del = x.copy()

        y_lin = self.apply_linear_chain(x_del, stateful=False)
        return self.apply_nonlinear_limiter(y_lin)

    def get_frequency_response(self, n_points: int = 2048) -> tuple:
        w, h = signal.freqz_sos(self.sos_chain, worN=n_points, fs=self.fs)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
        phase_rad = np.unwrap(np.angle(h))
        dw = 2.0 * np.pi * (w[1] - w[0])
        gd_sec = -np.gradient(phase_rad, dw)
        return w, mag_db, phase_rad, gd_sec * 1000.0


if __name__ == "__main__":
    spk = SpeakerModelV4()
    print("Sealed Box Params:", spk.box)
    freqs, mag, _, gd_ms = spk.get_frequency_response()
    for f_check in [50, 80, 100, 200, 500, 1000, 2000]:
        m = np.interp(f_check, freqs, mag)
        g = np.interp(f_check, freqs, gd_ms)
        print(f"  {f_check:4d} Hz -> Mag: {m:6.2f} dB | Group Delay: {g:5.2f} ms")
