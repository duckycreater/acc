"""
device_twins_d1.py
Phase D.1 (D1.5 — Closes BUG-048 Device Reuse):
  Distinct SI electro-mechano-acoustic digital twins from verified manufacturer datasheets:
    1. Loudspeaker (`Dayton ND91-4`) — Families A, D, E, F loudspeaker layer.
    2. Impedance Cell Transducer (`Dayton ND65-4`, 0.25 L cell) — Family B & F impedance cells.
       Includes finite collocated feedback bandwidth, passive liner resistance Re(Z_0) > 0,
       and strict SI voltage/excursion/power limits specific to ND65-4 (NEVER ND91-4!).
    3. Structural Inertial Exciter (`Dayton DAEX32EP-4` + `Tectonic TEAX32C30-4/B` cross-check)
       — Family C (ASAC). Explicitly handles `Xmax = NOT SPECIFIED` by propagating an explicit
       sensitivity range `{0.5, 1.0, 1.5, 2.0} mm` and tagging `SI_FEASIBILITY = NOT VERIFIED`!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.evaluation.reproducibility import load_yaml_config
from src.physics.speaker_twin_v2 import (
    AIR_DENSITY,
    SPEED_OF_SOUND,
    DriverParamsSI,
    SpeakerDigitalTwinV2,
    load_driver_from_yaml,
)


@dataclass(frozen=True)
class ImpedanceCellTwinD1:
    """SI electroacoustic twin for a Dayton ND65-4 0.25 L active impedance metasurface cell."""
    model_name: str
    provenance: str
    si_feasibility_status: str
    speaker_twin: SpeakerDigitalTwinV2
    passive_liner_resistance_rayl: float
    bw_lo_hz: float
    bw_hi_hz: float

    def evaluate_cell_response(self, freqs_hz: np.ndarray) -> dict[str, Any]:
        f = np.asarray(freqs_hz, dtype=np.float64)
        f_safe = np.where(f > 0.0, f, 1e-3)
        fr = self.speaker_twin.evaluate_frequency_response(f_safe)
        lim = self.speaker_twin.compute_physical_limits(f_safe)
        # Collocated feedback finite-bandwidth roll-off (phase-margin bounded!)
        bw_gain = (1.0 / (1.0 + (self.bw_lo_hz / np.maximum(f_safe, 1.0)) ** 2)) * (
            1.0 / np.sqrt(1.0 + (f_safe / self.bw_hi_hz) ** 2)
        )
        p_1m = fr["P_1m_per_V_pa_v"].copy() * bw_gain
        p_1m[f <= 0.0] = 0.0
        # Passive OFF-state normalized surface admittance beta_0 = rho0*c0 / Z_0 (strictly passive Re > 0)
        z0_rayl = self.passive_liner_resistance_rayl + 1j * (2.0 * np.pi * f * 0.08)
        beta_off = (AIR_DENSITY * SPEED_OF_SOUND) / z0_rayl
        return {
            "P_1m_per_V_pa_v": p_1m,
            "X_per_V_m_v": fr["X_per_V_m_v"],
            "Z_e_ohm": fr["Z_e_ohm"],
            "v_lim_peak_v": lim["v_lim_peak_v"],
            "beta_off": beta_off,
            "passivity_verified": bool(np.all(np.real(z0_rayl) > 0.0)),
            "min_re_z_off_rayl": float(np.min(np.real(z0_rayl))),
        }


@dataclass(frozen=True)
class StructuralExciterTwinD1:
    """
    SI inertial structural exciter twin (Dayton DAEX32EP-4 / Tectonic TEAX32C30-4/B).
    Because manufacturer datasheets do NOT specify linear Xmax, this twin:
      - Always sets `si_feasibility_status = "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"`
      - Computes blocked/inertial mechanical force transfer `F_per_V(f) [N/V]` and internal
        moving-mass stroke `X_rel_per_V(f) [m/V]` from published (Re, Le, Bl, Mms, Cms, Fs, Qts)
      - Evaluates an explicit sensitivity envelope across `xmax_sweep_mm = (0.5, 1.0, 1.5, 2.0) mm`!
    """
    model_name: str
    provenance: str
    si_feasibility_status: str
    Re_ohm: float
    Le_h: float
    Fs_hz: float
    Qts: float
    Bl_tm: float
    Mms_kg: float
    Cms_m_n: float
    Pmax_w: float
    Vmax_v: float
    xmax_sensitivity_sweep_mm: tuple[float, ...]

    def evaluate_exciter_response(self, freqs_hz: np.ndarray, assumed_xmax_mm: float = 1.0) -> dict[str, Any]:
        """
        Compute exact coupled electro-mechanical inertial exciter response on a rigid/elastic mount:
          Z_e(s) = Re + s*Le + Bl^2 / Z_m(s)
          Z_m(s) = s*Mms + Rms + 1/(s*Cms)
          F_blocked(s) / V(s) = Bl * (s*Mms) / (Z_e_open * Z_m + Bl^2)  [N / V] (inertial reaction force!)
          X_rel(s) / V(s)     = Bl / (s * (Z_e_open * Z_m + Bl^2))      [m / V] (internal suspension stroke!)
        """
        f = np.asarray(freqs_hz, dtype=np.float64)
        f_safe = np.where(f > 0.0, f, 1e-3)
        w = 2.0 * np.pi * f_safe
        s = 1j * w
        ws = 2.0 * np.pi * self.Fs_hz
        # Derive mechanical damping Rms consistent with total Qts and electrical Qes
        qes = (ws * self.Mms_kg * self.Re_ohm) / max(self.Bl_tm ** 2, 1e-9)
        inv_qms = max((1.0 / max(self.Qts, 0.1)) - (1.0 / max(qes, 0.1)), 0.05)
        Rms = ws * self.Mms_kg * inv_qms

        Z_e_open = self.Re_ohm + s * self.Le_h
        Z_m = s * self.Mms_kg + Rms + 1.0 / (s * self.Cms_m_n)
        denom = Z_e_open * Z_m + (self.Bl_tm ** 2)

        # Current I/V, suspension velocity v/V, internal stroke X/V, and inertial force transmitted to panel F/V
        I_per_V = Z_m / denom
        Z_e_tot = denom / Z_m
        v_per_V = self.Bl_tm / denom
        X_per_V = v_per_V / s
        # Transmitted inertial force to structure: F_base = (Rms + 1/(s*Cms)) * v_rel = (Bl*I) - s*Mms*v_rel
        # Notice above Fs, inertial mass holds still -> F_base -> Bl*I; below Fs, suspension moves -> rolls off as w^2!
        F_per_V = (s * self.Mms_kg) * v_per_V
        F_per_V[f <= 0.0] = 0.0
        X_per_V[f <= 0.0] = 0.0

        # Frequency-dependent peak voltage ceiling under assumed Xmax, Vmax, and Pmax
        x_lim_m = float(assumed_xmax_mm) * 1e-3
        v_lim_x = x_lim_m / np.maximum(np.abs(X_per_V), 1e-12)
        re_ye = np.maximum(np.real(I_per_V), 1e-6)
        v_lim_p = np.sqrt(2.0 * self.Pmax_w / re_ye)  # sinusoidal peak corresponding to Pmax RMS
        v_lim_pk = np.minimum.reduce([np.full_like(f_safe, self.Vmax_v), v_lim_x, v_lim_p])

        return {
            "F_per_V_n_v": F_per_V,
            "X_per_V_m_v": X_per_V,
            "I_per_V_a_v": I_per_V,
            "Z_e_ohm": Z_e_tot,
            "v_lim_peak_v": v_lim_pk,
            "assumed_xmax_mm": float(assumed_xmax_mm),
            "si_feasibility_status": self.si_feasibility_status,
        }


def load_d15_device_twins(config_rel_path: str = "configs/physics/phase_d1_architectures.yaml") -> dict[str, Any]:
    """Load ALL distinct verified Phase D.1 device twins from YAML."""
    cfg = load_yaml_config(config_rel_path)
    dt = cfg["device_twins"]

    # 1. Loudspeaker ND91-4 (Families A, D, E, F)
    spk_nd91 = SpeakerDigitalTwinV2(load_driver_from_yaml("dayton_nd91_4"))

    # 2. Impedance Cell ND65-4 (0.25 L cell — Families B, F)
    c_cfg = dt["impedance_cell_nd65_4"]
    cp = c_cfg["params"]
    vas_m3 = float(cp["Vas_l"]) * 1e-3
    vb_m3 = float(cp["Vb_l"]) * 1e-3
    sd_m2 = float(cp["Sd_cm2"]) * 1e-4
    fs_hz = float(cp["Fs_hz"])
    ws = 2.0 * np.pi * fs_hz
    cms = vas_m3 / (AIR_DENSITY * (SPEED_OF_SOUND ** 2) * (sd_m2 ** 2))
    mms = float(cp["Mms_g"]) * 1e-3
    rms = (ws * mms) / float(cp["Qms"])
    qes_chk = (ws * mms * float(cp["Re_ohm"])) / (float(cp["Bl_tm"]) ** 2)
    drv_nd65 = DriverParamsSI(
        driver_id="dayton_nd65_4",
        display_name=str(c_cfg["model_name"]),
        provenance=str(c_cfg["datasheet_provenance"]),
        confidence="verified_public_datasheet",
        selected_for_production=False,
        assumed_params=("Vmax_v", "passive_liner_resistance_rayl"),
        Fs_hz=fs_hz,
        Qts=float(cp["Qts"]),
        Qes=float(cp["Qes"]),
        Qms=float(cp["Qms"]),
        Vas_m3=vas_m3,
        Vb_m3=vb_m3,
        Re_ohm=float(cp["Re_ohm"]),
        Le_h=float(cp["Le_mh"]) * 1e-3,
        Bl_tm=float(cp["Bl_tm"]),
        Sd_m2=sd_m2,
        Xmax_m=float(cp["Xmax_mm"]) * 1e-3,
        Pmax_w=float(cp["Pmax_w"]),
        Vmax_v=float(cp["Vmax_v"]),
        Cms_m_n=float(cms),
        Mms_kg=float(mms),
        Rms_kg_s=float(rms),
        Qes_from_bl_re_mms=float(qes_chk),
    )
    cell_nd65 = ImpedanceCellTwinD1(
        model_name=str(c_cfg["model_name"]),
        provenance=str(c_cfg["datasheet_provenance"]),
        si_feasibility_status=str(c_cfg["si_feasibility_status"]),
        speaker_twin=SpeakerDigitalTwinV2(drv_nd65),
        passive_liner_resistance_rayl=float(cp["passive_liner_resistance_rayl"]),
        bw_lo_hz=float(cp["collocated_feedback_bw_hz"][0]),
        bw_hi_hz=float(cp["collocated_feedback_bw_hz"][1]),
    )

    # 3. Structural Exciters (DAEX32EP-4 primary + TEAX32C30-4/B cross-check)
    def _build_exc(key: str) -> StructuralExciterTwinD1:
        ec = dt[key]
        ep = ec["params"]
        return StructuralExciterTwinD1(
            model_name=str(ec["model_name"]),
            provenance=str(ec["datasheet_provenance"]),
            si_feasibility_status=str(ec["si_feasibility_status"]),
            Re_ohm=float(ep["Re_ohm"]),
            Le_h=float(ep["Le_mh"]) * 1e-3,
            Fs_hz=float(ep["Fs_hz"]),
            Qts=float(ep["Qts"]),
            Bl_tm=float(ep["Bl_tm"]),
            Mms_kg=float(ep["Mms_g"]) * 1e-3,
            Cms_m_n=float(ep["Cms_mm_n"]) * 1e-3,
            Pmax_w=float(ep["Pmax_w"]),
            Vmax_v=float(ep["Vmax_v"]),
            xmax_sensitivity_sweep_mm=tuple(float(v) for v in ep["Xmax_sensitivity_sweep_mm"]),
        )

    return {
        "loudspeaker_nd91_4": spk_nd91,
        "impedance_cell_nd65_4": cell_nd65,
        "structural_exciter_daex32ep_4": _build_exc("structural_exciter_daex32ep_4"),
        "structural_exciter_teax32c30_4b": _build_exc("structural_exciter_teax32c30_4b"),
    }
