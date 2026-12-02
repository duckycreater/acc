"""
speaker_twin_v2.py
SI-Unit Loudspeaker Digital Twin V2 for AAS-Bar V4.1 (Roadmap Section 04).

Full linear electro-mechano-acoustic lumped-parameter chain:
    Voltage V(f) [V] -> Impedance Z_e(f) [Ohm] -> Current I(f) [A]
    -> Lorentz force Bl*I(f) [N] -> Cone displacement X(f) [m]
    -> Volume acceleration A(f) = -w^2 * Sd * X(f) [m^3/s^2]
    -> Radiated acoustic pressure at 1 m (half-space 2*pi or free-field 4*pi) [Pa]

Physical actuator constraints (explicit SI limits, NOT arbitrary tanh):
    1. Excursion limit:   |X(f)| <= Xmax  [m]
    2. Rail voltage:      |V(f)| <= Vmax  [V peak]
    3. Thermal RMS power: 0.5 * Re{V(f) * I*(f)} <= Pmax  [W]

Every parameter retains provenance, confidence, and assumed-parameter tags from
`configs/speakers/drivers.yaml`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.evaluation.reproducibility import load_yaml_config

SPEED_OF_SOUND = 343.0
AIR_DENSITY = 1.204
P_REF_PA = 2.0e-5


@dataclass(frozen=True)
class DriverParamsSI:
    driver_id: str
    display_name: str
    provenance: str
    confidence: str
    selected_for_production: bool
    assumed_params: tuple[str, ...]
    # SI parameters
    Fs_hz: float
    Qts: float
    Qes: float
    Qms: float
    Vas_m3: float
    Vb_m3: float
    Re_ohm: float
    Le_h: float
    Bl_tm: float
    Sd_m2: float
    Xmax_m: float
    Pmax_w: float
    Vmax_v: float
    # Derived mechanical parameters (strictly from T/S relations)
    Cms_m_n: float
    Mms_kg: float
    Rms_kg_s: float
    Qes_from_bl_re_mms: float


def load_driver_from_yaml(
    driver_id: str,
    vb_liters: float | None = None,
    config_rel_path: str = "configs/speakers/drivers.yaml",
    rho0: float = AIR_DENSITY,
    c: float = SPEED_OF_SOUND,
) -> DriverParamsSI:
    """Load a driver from drivers.yaml and derive SI mechanical T/S parameters."""
    cfg = load_yaml_config(config_rel_path)
    if driver_id not in cfg["drivers"]:
        raise KeyError(f"Unknown driver_id '{driver_id}'. Available: {list(cfg['drivers'].keys())}")
    entry = cfg["drivers"][driver_id]
    p = entry["params"]

    fs_hz = float(p["Fs_hz"])
    qts = float(p["Qts"])
    qes = float(p["Qes"])
    qms = float(p["Qms"])
    vas_m3 = float(p["Vas_l"]) * 1e-3
    vb_m3 = (float(p["Vb_default_l"]) if vb_liters is None else float(vb_liters)) * 1e-3
    re_ohm = float(p["Re_ohm"])
    le_h = float(p["Le_mh"]) * 1e-3
    bl_tm = float(p["Bl_tm"])
    sd_m2 = float(p["Sd_cm2"]) * 1e-4
    xmax_m = float(p["Xmax_mm"]) * 1e-3
    pmax_w = float(p["Pmax_w"])
    vmax_v = float(p["Vmax_v"])

    # Exact Thiele-Small mechanical derivations:
    # Vas = rho0 * c^2 * Sd^2 * Cms  =>  Cms = Vas / (rho0 * c^2 * Sd^2)
    cms = vas_m3 / (rho0 * (c ** 2) * (sd_m2 ** 2))
    # omega_s = 2*pi*Fs = 1 / sqrt(Mms * Cms)
    ws = 2.0 * np.pi * fs_hz
    mms = 1.0 / ((ws ** 2) * cms)
    rms = (ws * mms) / qms
    # Cross-check Qes implied by Bl, Re, Mms
    qes_check = (ws * mms * re_ohm) / (bl_tm ** 2)

    return DriverParamsSI(
        driver_id=driver_id,
        display_name=str(entry["display_name"]),
        provenance=str(entry["provenance"]),
        confidence=str(entry["confidence"]),
        selected_for_production=bool(entry.get("selected_for_production", False)),
        assumed_params=tuple(str(x) for x in entry.get("assumed_params", [])),
        Fs_hz=fs_hz,
        Qts=qts,
        Qes=qes,
        Qms=qms,
        Vas_m3=vas_m3,
        Vb_m3=vb_m3,
        Re_ohm=re_ohm,
        Le_h=le_h,
        Bl_tm=bl_tm,
        Sd_m2=sd_m2,
        Xmax_m=xmax_m,
        Pmax_w=pmax_w,
        Vmax_v=vmax_v,
        Cms_m_n=float(cms),
        Mms_kg=float(mms),
        Rms_kg_s=float(rms),
        Qes_from_bl_re_mms=float(qes_check),
    )


class SpeakerDigitalTwinV2:
    """
    SI-unit electro-mechano-acoustic model for a sealed-enclosure loudspeaker bar.
    Separates linear transfer response (for Tier-A oracle coupling) from explicit
    physical actuator constraints (Xmax, Vmax, Pmax).
    """

    def __init__(
        self,
        driver: DriverParamsSI,
        radiation_load: str = "half_space_2pi",
        rho0: float = AIR_DENSITY,
        c: float = SPEED_OF_SOUND,
    ):
        if radiation_load not in ("half_space_2pi", "free_field_4pi"):
            raise ValueError(f"Unsupported radiation_load: {radiation_load}")
        self.d = driver
        self.radiation_load = radiation_load
        self.rho0 = float(rho0)
        self.c = float(c)

        # Sealed box compliance ratio alpha = Vas / Vb
        self.alpha = self.d.Vas_m3 / self.d.Vb_m3
        self.Cab_m_n = self.d.Vb_m3 / (self.rho0 * (self.c ** 2) * (self.d.Sd_m2 ** 2))
        self.Cmt_m_n = 1.0 / ((1.0 / self.d.Cms_m_n) + (1.0 / self.Cab_m_n))

        # Classical closed-box resonance Fc and total Qtc
        self.Fc_hz = float(self.d.Fs_hz * np.sqrt(1.0 + self.alpha))
        # Using actual electro-mechanical Qes from Bl, Re, Mms for self-consistency
        qts_eff = 1.0 / ((1.0 / self.d.Qms) + (1.0 / self.d.Qes_from_bl_re_mms))
        self.Qtc_nominal = float(self.d.Qts * np.sqrt(1.0 + self.alpha))
        self.Qtc_circuit = float(qts_eff * np.sqrt(1.0 + self.alpha))
        self.f_Le_hz = float(self.d.Re_ohm / (2.0 * np.pi * self.d.Le_h))

    def evaluate_frequency_response(self, freqs_hz: np.ndarray) -> dict[str, np.ndarray]:
        """
        Evaluate complete SI transfer functions across `freqs_hz` per 1 V peak sine input.

        Returns complex arrays:
          - Z_e_ohm           : Electrical input impedance [Ohm]
          - I_per_V_a_v       : Voice-coil current per Volt [A/V]
          - X_per_V_m_v       : Cone displacement per Volt [m/V]
          - U_per_V_m3_s_v    : Volume velocity per Volt [m^3/(s*V)]
          - A_per_V_m3_s2_v   : Volume acceleration per Volt [m^3/(s^2*V)] (feeds modal_solver!)
          - P_1m_per_V_pa_v   : Radiated acoustic pressure at 1 m per Volt [Pa/V]
          - real_power_per_v2 : Active electrical power per V_peak^2: 0.5 * Re(1/Z_e) [W/V^2]
          - group_delay_ms    : Electro-acoustic group delay [ms]
        """
        f = np.atleast_1d(np.asarray(freqs_hz, dtype=np.float64))
        s = 1j * 2.0 * np.pi * f
        w = 2.0 * np.pi * f

        # Total mechanical impedance Z_m(s) = R_ms + s*M_ms + 1/(s*C_mt)
        Z_m = self.d.Rms_kg_s + s * self.d.Mms_kg + 1.0 / (s * self.Cmt_m_n)

        # Electrical impedance Z_e(s) = R_e + s*L_e + (Bl)^2 / Z_m(s)
        Z_e = self.d.Re_ohm + s * self.d.Le_h + (self.d.Bl_tm ** 2) / Z_m

        # Current per Volt: I(s)/V(s) = 1 / Z_e(s)
        I_per_V = 1.0 / Z_e

        # Cone velocity per Volt: v(s)/V(s) = Bl * I(s) / Z_m(s)
        v_per_V = (self.d.Bl_tm * I_per_V) / Z_m

        # Cone displacement per Volt: X(s)/V(s) = v(s) / (s * V(s))
        X_per_V = v_per_V / s

        # Volume velocity U(s) = Sd * v(s), Volume acceleration A(s) = s * U(s)
        U_per_V = self.d.Sd_m2 * v_per_V
        A_per_V = s * U_per_V

        # Radiated pressure at r = 1.0 m:
        #   half-space (2*pi baffle): p(r) = rho0 * A / (2*pi*r)
        #   free-field (4*pi):        p(r) = rho0 * A / (4*pi*r)
        denom_rad = (2.0 * np.pi) if self.radiation_load == "half_space_2pi" else (4.0 * np.pi)
        P_1m_per_V = (self.rho0 / denom_rad) * A_per_V

        # Active electrical power for peak voltage V_pk: P_avg = 0.5 * V_pk^2 * Re(1 / Z_e)
        real_power_per_v2 = 0.5 * np.real(I_per_V)

        # Group delay of acoustic pressure response
        phase = np.unwrap(np.angle(P_1m_per_V))
        if f.size >= 2:
            gd_s = -np.gradient(phase, w)
        else:
            gd_s = np.zeros_like(f)

        return {
            "freqs_hz": f,
            "Z_e_ohm": Z_e,
            "I_per_V_a_v": I_per_V,
            "X_per_V_m_v": X_per_V,
            "U_per_V_m3_s_v": U_per_V,
            "A_per_V_m3_s2_v": A_per_V,
            "P_1m_per_V_pa_v": P_1m_per_V,
            "real_power_per_v2": real_power_per_v2,
            "group_delay_ms": gd_s * 1000.0,
        }

    def compute_physical_limits(self, freqs_hz: np.ndarray) -> dict[str, Any]:
        """
        Compute maximum allowable peak drive voltage V_lim(f) [V peak] and maximum
        linear SPL@1m [dB SPL rms] subject simultaneously to Xmax, Vmax, and Pmax.
        """
        resp = self.evaluate_frequency_response(freqs_hz)
        x_mag = np.maximum(np.abs(resp["X_per_V_m_v"]), 1e-18)
        p_per_v2 = np.maximum(resp["real_power_per_v2"], 1e-18)

        v_lim_xmax = self.d.Xmax_m / x_mag
        v_lim_vmax = np.full_like(v_lim_xmax, self.d.Vmax_v)
        v_lim_pmax = np.sqrt(self.d.Pmax_w / p_per_v2)

        v_lim = np.minimum(np.minimum(v_lim_xmax, v_lim_vmax), v_lim_pmax)

        # Identify governing constraint at each frequency
        regime = []
        for vx, vv, vp in zip(v_lim_xmax, v_lim_vmax, v_lim_pmax):
            m = min(vx, vv, vp)
            if m == vx:
                regime.append("excursion_xmax")
            elif m == vp:
                regime.append("thermal_pmax")
            else:
                regime.append("rail_vmax")

        # RMS acoustic pressure at 1 m under maximum peak sine drive: |P_1m_per_V| * V_lim / sqrt(2)
        p_1m_rms_max = np.abs(resp["P_1m_per_V_pa_v"]) * v_lim / np.sqrt(2.0)
        spl_1m_max_db = 20.0 * np.log10(np.maximum(p_1m_rms_max, 1e-12) / P_REF_PA)

        # 1 W (into nominal Re -> V_rms = sqrt(Re), V_peak = sqrt(2*Re)) sensitivity at 1 m
        p_1m_1w_rms = np.abs(resp["P_1m_per_V_pa_v"]) * np.sqrt(self.d.Re_ohm)
        spl_1m_1w_db = 20.0 * np.log10(np.maximum(p_1m_1w_rms, 1e-12) / P_REF_PA)

        return {
            "freqs_hz": resp["freqs_hz"],
            "v_lim_peak_v": v_lim,
            "v_lim_xmax_v": v_lim_xmax,
            "v_lim_vmax_v": v_lim_vmax,
            "v_lim_pmax_v": v_lim_pmax,
            "limiting_regime": regime,
            "spl_1m_max_db": spl_1m_max_db,
            "spl_1m_1w_db": spl_1m_1w_db,
            "group_delay_ms": resp["group_delay_ms"],
            "Z_e_mag_ohm": np.abs(resp["Z_e_ohm"]),
            "A_per_V_m3_s2_v": resp["A_per_V_m3_s2_v"],
            "real_power_per_v2": resp["real_power_per_v2"],
            "X_per_V_m_v": resp["X_per_V_m_v"],
        }


def run_enclosure_volume_sweep(
    config_rel_path: str = "configs/speakers/drivers.yaml",
    check_freqs_hz: list[float] | None = None,
) -> dict[str, Any]:
    """
    Sweep sealed enclosure volumes [0.5, 0.8, 1.0, 1.1, 1.5, 2.0] L across all
    registered drivers in drivers.yaml (Roadmap Section 04).
    """
    if check_freqs_hz is None:
        check_freqs_hz = [60.0, 80.0, 100.0, 150.0, 250.0, 500.0]

    cfg = load_yaml_config(config_rel_path)
    volumes_l = [float(v) for v in cfg["metadata"]["enclosure_sweep_l"]]
    freqs_eval = np.linspace(30.0, 2000.0, 400)
    sweep_out: dict[str, Any] = {
        "enclosure_sweep_l": volumes_l,
        "rev13_enclosure_volume_l": float(cfg["metadata"]["rev13_enclosure_volume_l"]),
        "radiation_load": str(cfg["metadata"]["radiation_load_default"]),
        "drivers": {},
    }

    for driver_id in cfg["drivers"].keys():
        drv_base = load_driver_from_yaml(driver_id, config_rel_path=config_rel_path)
        vol_results: dict[str, Any] = {}
        for vb_l in volumes_l:
            drv = load_driver_from_yaml(driver_id, vb_liters=vb_l, config_rel_path=config_rel_path)
            twin = SpeakerDigitalTwinV2(drv, radiation_load=sweep_out["radiation_load"])
            lim = twin.compute_physical_limits(freqs_eval)

            key_points: dict[str, Any] = {}
            for fc_check in check_freqs_hz:
                idx = int(np.argmin(np.abs(freqs_eval - fc_check)))
                key_points[f"{int(fc_check)}Hz"] = {
                    "spl_1m_1w_db": round(float(lim["spl_1m_1w_db"][idx]), 2),
                    "spl_1m_max_db": round(float(lim["spl_1m_max_db"][idx]), 2),
                    "v_lim_peak_v": round(float(lim["v_lim_peak_v"][idx]), 2),
                    "group_delay_ms": round(float(lim["group_delay_ms"][idx]), 3),
                    "impedance_ohm": round(float(lim["Z_e_mag_ohm"][idx]), 2),
                    "limiting_regime": lim["limiting_regime"][idx],
                }

            vol_results[f"{vb_l:.1f}L"] = {
                "Vb_l": vb_l,
                "alpha": round(float(twin.alpha), 4),
                "Fc_hz": round(float(twin.Fc_hz), 2),
                "Qtc_nominal": round(float(twin.Qtc_nominal), 3),
                "Qtc_circuit": round(float(twin.Qtc_circuit), 3),
                "f_Le_hz": round(float(twin.f_Le_hz), 1),
                "metrics_at_freqs": key_points,
            }

        sweep_out["drivers"][driver_id] = {
            "display_name": drv_base.display_name,
            "provenance": drv_base.provenance,
            "confidence": drv_base.confidence,
            "selected_for_production": drv_base.selected_for_production,
            "assumed_params": list(drv_base.assumed_params),
            "derived_mechanical_si": {
                "Cms_mm_n": round(drv_base.Cms_m_n * 1e3, 4),
                "Mms_g": round(drv_base.Mms_kg * 1e3, 3),
                "Rms_kg_s": round(drv_base.Rms_kg_s, 4),
                "Qes_nominal": drv_base.Qes,
                "Qes_from_bl_re_mms": round(drv_base.Qes_from_bl_re_mms, 3),
            },
            "volumes": vol_results,
        }

    return sweep_out
