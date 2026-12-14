"""
arch_bundle_e.py
Phase E0 (BUG-049 / BUG-050 / BUG-055 Fix) — Architecture-Specific Physical Plant Factory
for All 7 Families (`A, B, C, D, E, F, AE`) with Heterogeneous SI Device Twins, Passive OFF
State Separation, Mutual Coupling, Optional InterfaceOperatorContract Hook, and Zero Silent Fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.dsp.actuator_constraints_e import ChannelActuatorSpec, build_channel_state_space
from src.physics.architectures.boundary import build_boundary_actuator_coords
from src.physics.architectures.volumetric import build_volumetric_actuator_coords
from src.physics.boundary_transfer import (
    build_complex_boundary_operator,
    build_independent_flanking_transfer,
)
from src.physics.coupled_field import compute_interior_ism_tf
from src.physics.exterior_field import (
    build_aperture_patch_grid,
    build_exterior_reference_mics,
    compute_exterior_transfers,
)
from src.physics.interface_models_d1.device_twins_d1 import (
    ImpedanceCellTwinD1,
    StructuralExciterTwinD1,
    load_d15_device_twins,
)
from src.physics.modal_solver import RoomSpec, SPEED_OF_SOUND_DEFAULT
from src.physics.speaker_twin_v2 import SpeakerDigitalTwinV2


SUPPORTED_ARCH_IDS: tuple[str, ...] = (
    "A_active_boundary",
    "B_active_impedance",
    "C_structural_asac",
    "D_active_cavity",
    "E_volumetric_mimo",
    "F_coupled_cavity_impedance_screen",
    "AE_coupled_boundary_volumetric",
)


def _tf_to_causal_fir_padded(H_f: np.ndarray, n_taps: int) -> np.ndarray:
    """Convert one-sided frequency response `H_f` (..., F) to strictly causal real FIR of length `n_taps`."""
    nfft = (H_f.shape[-1] - 1) * 2
    h = np.fft.irfft(H_f, n=nfft, axis=-1)
    return np.ascontiguousarray(h[..., :n_taps], dtype=np.float64)


def _build_structural_shaker_coords(
    room: RoomSpec,
    aperture_size_m: tuple[float, float],
    n_channels: int,
) -> np.ndarray:
    """Build physical inertial exciter mount coordinates on the glazed aperture panel."""
    _, cy, cz = room.primary_aperture_m
    wy, wz = aperture_size_m
    _, Ly, Lz = room.dimensions_m
    ang = np.linspace(0.0, 2.0 * np.pi, max(int(n_channels), 1), endpoint=False)
    pts = []
    for k in range(int(n_channels)):
        ring = 0.40 if k < 8 else 0.24
        y = float(np.clip(cy + ring * wy * np.cos(ang[k]), 0.08, Ly - 0.08))
        z = float(np.clip(cz + ring * wz * np.sin(ang[k]), 0.12, Lz - 0.12))
        pts.append([0.08, y, z])
    return np.asarray(pts, dtype=np.float64)


def _compute_c_mut_inv(coords: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Compute mutual radiation coupling inverse `inv(C_mut)` of shape `(F, N_ch, N_ch)`."""
    N_ch = coords.shape[0]
    F = freqs.size
    k0 = 2.0 * np.pi * freqs / SPEED_OF_SOUND_DEFAULT
    d_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    eye = np.eye(N_ch, dtype=np.complex128)
    off = 1.0 - eye
    C_mut_inv = np.zeros((F, N_ch, N_ch), dtype=np.complex128)
    for k in range(F):
        kr = k0[k] * d_mat
        C_mut = eye + 0.12 * (np.exp(-1j * kr) / (1.0 + kr)) * off
        C_mut_inv[k] = np.linalg.solve(C_mut, eye)
    return C_mut_inv


def _compute_plate_rad_patch(
    room: RoomSpec,
    aperture_size_m: tuple[float, float],
    ap_pts_int: np.ndarray,
    shaker_coords: np.ndarray,
    exciter: StructuralExciterTwinD1,
    freqs: np.ndarray,
    assumed_xmax_mm: float = 1.0,
) -> np.ndarray:
    """Compute 25-mode structural plate radiation matrix `Rad_patch` of shape `(P_ap, B, F)`."""
    wy, wz = aperture_size_m
    _, cy, cz = room.primary_aperture_m
    w = 2.0 * np.pi * freqs
    m_s, D_plate, zeta = 15.0, 1200.0, 0.035
    M_modal = 0.25 * m_s * wy * wz
    modes = [(m, n) for m in range(1, 6) for n in range(1, 6)]
    n_modes = len(modes)
    w_mn = np.array(
        [np.sqrt(D_plate / m_s) * ((m * np.pi / wy) ** 2 + (n * np.pi / wz) ** 2) for m, n in modes],
        dtype=np.float64,
    )

    sh_y = np.clip(shaker_coords[:, 1] - (cy - 0.5 * wy), 0.0, wy)
    sh_z = np.clip(shaker_coords[:, 2] - (cz - 0.5 * wz), 0.0, wz)
    n_sh = shaker_coords.shape[0]
    B_geom = np.zeros((n_modes, n_sh), dtype=np.float64)
    for idx, (m, n) in enumerate(modes):
        B_geom[idx, :] = np.sin(m * np.pi * sh_y / wy) * np.sin(n * np.pi * sh_z / wz)

    ap_y = np.clip(ap_pts_int[:, 1] - (cy - 0.5 * wy), 0.0, wy)
    ap_z = np.clip(ap_pts_int[:, 2] - (cz - 0.5 * wz), 0.0, wz)
    P_ap = ap_pts_int.shape[0]
    Phi_ap = np.zeros((P_ap, n_modes), dtype=np.float64)
    for idx, (m, n) in enumerate(modes):
        Phi_ap[:, idx] = np.sin(m * np.pi * ap_y / wy) * np.sin(n * np.pi * ap_z / wz)

    exc_resp = exciter.evaluate_exciter_response(freqs, assumed_xmax_mm=assumed_xmax_mm)
    F_per_V = exc_resp["F_per_V_n_v"]
    rho0 = 1.204
    patch_area = (wy * wz) / float(P_ap)
    Rad_patch = np.zeros((P_ap, n_sh, freqs.size), dtype=np.complex128)
    for k in range(freqs.size):
        denom = M_modal * (w_mn ** 2 - w[k] ** 2 + 2j * zeta * w_mn * w[k])
        H_modal_acc = (-(w[k] ** 2) * 2.0 * rho0 * patch_area) / denom
        Rad_patch[:, :, k] = (Phi_ap * H_modal_acc[None, :]) @ (B_geom * F_per_V[k])
    return Rad_patch


@dataclass(frozen=True)
class ArchPlantBundle:
    """
    Complete architecture-specific physical plant bundle (`BUG-049`, `BUG-050`, `BUG-055`).
    Contains per-channel device specs, passive OFF separation (`H_orig_A` vs `H_off_B`),
    full-room transfers, causal RIRs, and architecture-aware roving RIR evaluator for `BUG-053`.
    """
    arch_id: str
    variant: str
    room: RoomSpec
    aperture_size_m: tuple[float, float]
    n_channels: int
    frame_only_aperture: bool
    channel_specs: tuple[ChannelActuatorSpec, ...]
    si_feasibility_status: str
    device_twin_summary: str
    actuator_coords: np.ndarray
    ctrl_coords: np.ndarray
    eval_coords: np.ndarray
    mon_coords: np.ndarray
    ref_coords_ext: np.ndarray
    ap_pts_int: np.ndarray
    freqs_rir: np.ndarray
    L_rir: int
    fs_hz: int
    max_order: int
    electronics_delay_us: float
    # Frequency-domain transfers
    H_orig_A_ctrl_f: np.ndarray
    H_orig_A_eval_f: np.ndarray
    H_orig_A_mon_f: np.ndarray
    H_off_B_ctrl_f: np.ndarray
    H_off_B_eval_f: np.ndarray
    H_off_B_mon_f: np.ndarray
    H_flank_corr_ctrl_f: np.ndarray
    H_flank_corr_eval_f: np.ndarray
    H_flank_corr_mon_f: np.ndarray
    H_flank_ind_ctrl_f: np.ndarray
    H_flank_ind_eval_f: np.ndarray
    H_flank_ind_mon_f: np.ndarray
    H_internal_ctrl_f: np.ndarray
    H_internal_eval_f: np.ndarray
    H_internal_mon_f: np.ndarray
    H_ref_f: np.ndarray
    G_ctrl_f: np.ndarray
    G_eval_f: np.ndarray
    G_mon_f: np.ndarray
    F_ref_f: np.ndarray
    v_lim_pk_bf: np.ndarray
    # Causal time-domain RIRs
    g_eval_rir: np.ndarray
    g_ctrl_rir: np.ndarray
    g_mon_rir: np.ndarray
    f_ref_rir: np.ndarray
    h_ref_rir: np.ndarray
    h_ext_ctrl_orig_A_rir: np.ndarray
    h_ext_ctrl_off_B_rir: np.ndarray
    h_ext_eval_orig_A_rir: np.ndarray
    h_ext_eval_off_B_rir: np.ndarray
    h_ext_mon_orig_A_rir: np.ndarray
    h_ext_mon_off_B_rir: np.ndarray
    h_flank_ind_ctrl_rir: np.ndarray
    h_flank_ind_eval_rir: np.ndarray
    h_flank_ind_mon_rir: np.ndarray
    h_int_ctrl_rir: np.ndarray
    h_int_eval_rir: np.ndarray
    h_int_mon_rir: np.ndarray
    # Internal metadata for architecture-consistent roving RIR evaluation (BUG-053)
    _channel_tf_scale_f: np.ndarray          # (B, F_rir) complex
    _c_mut_inv_blocks: tuple[tuple[int, int, np.ndarray], ...]
    _structural_rad_patch_f: np.ndarray | None
    _m_act_if_f: np.ndarray                  # (B, F_rir) complex
    interface_audit: dict[str, Any] | None = None
    H_all_ism_cache: np.ndarray | None = None

    def evaluate_secondary_rir_at_points(
        self,
        coords: np.ndarray,
        fs_hz: int | None = None,
        max_order: int | None = None,
        orient_gains: np.ndarray | float = 1.0,
        clock_offsets_s: np.ndarray | float = 0.0,
        elec_delay_us: float | None = None,
    ) -> np.ndarray:
        """
        Evaluate architecture-specific secondary-path causal RIRs `(M_pts, B, L_rir)` at
        arbitrary roving measurement coordinates `coords` (including `C_mut`, cavity coupling,
        plate modal radiation, and `InterfaceOperatorContract` scaling).
        """
        fs_use = self.fs_hz if fs_hz is None else int(fs_hz)
        ord_use = self.max_order if max_order is None else int(max_order)
        del_us = self.electronics_delay_us if elec_delay_us is None else float(elec_delay_us)
        pts = np.asarray(coords, dtype=np.float64)
        M_pts = pts.shape[0]
        f = self.freqs_rir

        if np.ndim(orient_gains) == 0:
            og = np.full(M_pts, float(orient_gains), dtype=np.float64)
        else:
            og = np.asarray(orient_gains, dtype=np.float64).reshape(M_pts)

        if np.ndim(clock_offsets_s) == 0:
            co = np.full(M_pts, float(clock_offsets_s), dtype=np.float64)
        else:
            co = np.asarray(clock_offsets_s, dtype=np.float64).reshape(M_pts)

        if self._structural_rad_patch_f is not None:
            H_ap, _ = compute_interior_ism_tf(
                self.room, self.ap_pts_int, pts, f,
                fs_ism=fs_use, max_order=ord_use, rir_len_s=self.L_rir / float(fs_use),
            )
            H_ap = H_ap / float(self.ap_pts_int.shape[0])
            G_pts = np.einsum("mpf,pbf->mbf", H_ap, self._structural_rad_patch_f)
        else:
            H_act, _ = compute_interior_ism_tf(
                self.room, self.actuator_coords, pts, f,
                fs_ism=fs_use, max_order=ord_use, rir_len_s=self.L_rir / float(fs_use),
            )
            G_pts = H_act.copy()
            for b0, b1, cm_inv in self._c_mut_inv_blocks:
                G_pts[:, b0:b1, :] = np.einsum("mbf,fbc->mcf", H_act[:, b0:b1, :], cm_inv)
            G_pts = G_pts * self._channel_tf_scale_f[None, :, :]

        G_pts = G_pts * self._m_act_if_f[None, :, :]

        # Apply roving mic orientation gain & per-point clock offset + electronics delay
        dt_pts_s = np.maximum(0.0, del_us * 1e-6 + co / float(fs_use))
        phase_pts = np.exp(-1j * 2.0 * np.pi * dt_pts_s[:, None] * f[None, :])
        G_pts = G_pts * (og[:, None] * phase_pts)[:, None, :]
        G_pts[:, :, f <= 0.0] = 0.0
        return _tf_to_causal_fir_padded(G_pts, self.L_rir)


def build_arch_plant_bundle_e(
    room: RoomSpec,
    arch_id: str,
    ctrl_coords: np.ndarray,
    eval_coords: np.ndarray,
    mon_coords: np.ndarray,
    aperture_size_m: tuple[float, float] = (1.20, 1.80),
    n_channels: int = 16,
    n_refs: int = 8,
    ref_standoff_m: float = 0.35,
    exterior_mode: str = "discrete_angles",
    flanking_tl_db: float = 32.0,
    gap_area_ratio: float = 0.004,
    electronics_delay_us: float = 300.0,
    fs_hz: int = 4000,
    max_order: int = 8,
    assumed_xmax_mm: float = 1.0,
    exciter_key: str = "structural_exciter_daex32ep_4",
    interface_operator: Any | None = None,
    precomputed_twins: dict[str, Any] | None = None,
) -> ArchPlantBundle:
    """
    Build a genuine architecture-specific physical plant bundle (`BUG-049`, `BUG-050`).
    Raises `ValueError` on any unknown or unimplemented `arch_id` (zero silent fallback!).
    """
    if arch_id not in SUPPORTED_ARCH_IDS:
        raise ValueError(
            f"Unknown or unimplemented arch_id={arch_id!r}; supported={SUPPORTED_ARCH_IDS}"
        )

    twins = precomputed_twins if precomputed_twins is not None else load_d15_device_twins()
    spk_nd91: SpeakerDigitalTwinV2 = twins["loudspeaker_nd91_4"]
    cell_nd65: ImpedanceCellTwinD1 = twins["impedance_cell_nd65_4"]
    exciter: StructuralExciterTwinD1 = twins[exciter_key]

    nfft_rir = 1024
    f_rir = np.fft.rfftfreq(nfft_rir, d=1.0 / float(fs_hz))
    f_safe = np.where(f_rir > 0.0, f_rir, 1e-3)
    L_rir = min(int(round(0.16 * fs_hz)), nfft_rir // 2)

    # Exterior source angles consistent with causal_bounds_d1
    if exterior_mode == "discrete_angles":
        angles: tuple[float, ...] = (-30.0, 10.0, 40.0)
        src_mode = "mixed_plane_and_near_point"
    elif exterior_mode == "angular_distribution":
        angles = (-60.0, -45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0, 60.0)
        src_mode = "mixed_plane_and_near_point"
    elif exterior_mode == "diffuse_plane_waves":
        angles = tuple(float(a) for a in np.linspace(-75.0, 75.0, 12))
        src_mode = "plane_wave"
    elif exterior_mode == "moving_source_path":
        angles = (-55.0, 0.0, 55.0)
        src_mode = "mixed_plane_and_near_point"
    elif exterior_mode == "mixed_coherent_incoherent":
        angles = (-40.0, -10.0, 20.0, 50.0)
        src_mode = "mixed_plane_and_near_point"
    else:
        raise ValueError(f"Unknown exterior_mode={exterior_mode!r}")

    K_ext = len(angles)
    ap_pts_ext, _ = build_aperture_patch_grid(room.primary_aperture_m, aperture_size_m, n_y=3, n_z=3)
    dims = np.asarray(room.dimensions_m, dtype=np.float64)
    ap_pts_int = ap_pts_ext.copy()
    ap_pts_int[:, 0] = 0.05
    ap_pts_int = np.clip(ap_pts_int, 0.04, dims[None, :] - 0.04)
    ref_coords_ext = build_exterior_reference_mics(
        room.primary_aperture_m, aperture_size_m, n_refs=n_refs, standoff_m=ref_standoff_m,
    )

    ext = compute_exterior_transfers(
        f_rir, ap_pts_ext, ref_coords_ext, source_angles_deg=angles, source_mode=src_mode,
    )
    bnd = build_complex_boundary_operator(
        f_rir, n_patches=ap_pts_ext.shape[0],
        gap_area_ratio=gap_area_ratio, incidence_angle_deg=float(np.mean(np.abs(angles))),
    )

    # Twin responses on f_rir
    fr_nd91 = spk_nd91.evaluate_frequency_response(f_safe)
    lim_nd91 = spk_nd91.compute_physical_limits(f_safe)["v_lim_peak_v"]
    scale_nd91 = (4.0 * np.pi) * fr_nd91["P_1m_per_V_pa_v"].copy()
    scale_nd91[f_rir <= 0.0] = 0.0

    cell_resp = cell_nd65.evaluate_cell_response(f_rir)
    lim_nd65 = cell_resp["v_lim_peak_v"]
    scale_nd65 = (4.0 * np.pi) * cell_resp["P_1m_per_V_pa_v"].copy()
    scale_nd65[f_rir <= 0.0] = 0.0

    ss_nd91 = build_channel_state_space(spk_nd91, fs_hz=fs_hz, horizon_H=8)
    ss_nd65 = build_channel_state_space(cell_nd65.speaker_twin, fs_hz=fs_hz, horizon_H=8)

    # Cavity & impedance liner passive modifiers
    rho0, c0 = 1.204, SPEED_OF_SOUND_DEFAULT
    m1, m2, d_cav = 15.0, 10.0, 0.12
    f_mam = float((1.0 / (2.0 * np.pi)) * np.sqrt((rho0 * (c0 ** 2) / d_cav) * (1.0 / m1 + 1.0 / m2)))
    s_norm = f_rir / max(f_mam, 20.0)
    H_inner_ratio = np.clip(1.0 / np.sqrt((1.0 - s_norm ** 2) ** 2 + (0.35 * s_norm) ** 2), 0.18, 1.15)
    cav_couple = 2.2 * H_inner_ratio / (1.0 + 0.25j * (f_rir / 500.0))
    passive_abs = 1.0 - 0.09 * (f_rir ** 2) / (f_rir ** 2 + 280.0 ** 2)

    # Architecture-specific actuator geometry, channel specs, and secondary transfer construction
    channel_specs: list[ChannelActuatorSpec] = []
    c_mut_inv_blocks: list[tuple[int, int, np.ndarray]] = []
    structural_rad_patch: np.ndarray | None = None
    extra_beta_fn = None

    if arch_id == "A_active_boundary":
        frame_only = False
        act_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_channels, frame_only=frame_only)
        B = act_coords.shape[0]
        channel_tf_scale = np.broadcast_to(scale_nd91[None, :], (B, f_rir.size)).copy()
        for b in range(B):
            channel_specs.append(ChannelActuatorSpec(
                channel_idx=b, driver_id="dayton_nd91_4", device_class="loudspeaker",
                role_layer="aperture", vmax_v=spk_nd91.d.Vmax_v, xmax_m=spk_nd91.d.Xmax_m,
                pmax_w=spk_nd91.d.Pmax_w, headroom_scale=1.0,
                si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
                xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd91, v_lim_pk_f=lim_nd91.copy(),
            ))
        variant = "aperture_screen_nd91"
        twin_summary = "Dayton ND91-4"

    elif arch_id == "B_active_impedance":
        frame_only = False
        act_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_channels, frame_only=frame_only)
        B = act_coords.shape[0]
        channel_tf_scale = np.broadcast_to(scale_nd65[None, :], (B, f_rir.size)).copy()
        c_mut_inv_blocks.append((0, B, _compute_c_mut_inv(act_coords, f_rir)))
        v_lim_b = 0.85 * lim_nd65
        for b in range(B):
            channel_specs.append(ChannelActuatorSpec(
                channel_idx=b, driver_id="dayton_nd65_4", device_class="impedance_cell",
                role_layer="impedance", vmax_v=cell_nd65.speaker_twin.d.Vmax_v,
                xmax_m=cell_nd65.speaker_twin.d.Xmax_m, pmax_w=cell_nd65.speaker_twin.d.Pmax_w,
                headroom_scale=0.85, si_feasibility_status=cell_nd65.si_feasibility_status,
                xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd65, v_lim_pk_f=v_lim_b.copy(),
            ))
        extra_beta_fn = lambda fq: cell_nd65.evaluate_cell_response(fq)["beta_off"]
        variant = "impedance_cells_nd65_740rayl"
        twin_summary = cell_nd65.model_name

    elif arch_id == "C_structural_asac":
        frame_only = True
        act_coords = _build_structural_shaker_coords(room, aperture_size_m, n_channels=n_channels)
        B = act_coords.shape[0]
        exc_resp = exciter.evaluate_exciter_response(f_rir, assumed_xmax_mm=assumed_xmax_mm)
        ss_exc = build_channel_state_space(exciter, fs_hz=fs_hz, horizon_H=8)
        structural_rad_patch = _compute_plate_rad_patch(
            room, aperture_size_m, ap_pts_int, act_coords, exciter, f_rir, assumed_xmax_mm=assumed_xmax_mm,
        )
        channel_tf_scale = np.broadcast_to(exc_resp["F_per_V_n_v"][None, :], (B, f_rir.size)).copy()
        for b in range(B):
            channel_specs.append(ChannelActuatorSpec(
                channel_idx=b, driver_id=exciter.model_name, device_class="structural_exciter",
                role_layer="structural", vmax_v=exciter.Vmax_v,
                xmax_m=float(assumed_xmax_mm) * 1e-3, pmax_w=exciter.Pmax_w,
                headroom_scale=1.0, si_feasibility_status=exciter.si_feasibility_status,
                xmax_verified=False, assumed_xmax_mm=float(assumed_xmax_mm),
                discrete_ss=ss_exc, v_lim_pk_f=exc_resp["v_lim_peak_v"].copy(),
            ))
        variant = f"structural_asac_{exciter_key}_xmax_{assumed_xmax_mm:.1f}mm"
        twin_summary = exciter.model_name

    elif arch_id == "D_active_cavity":
        frame_only = True
        act_coords = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_channels, frame_only=frame_only)
        B = act_coords.shape[0]
        scale_cav = scale_nd91 * cav_couple
        channel_tf_scale = np.broadcast_to(scale_cav[None, :], (B, f_rir.size)).copy()
        for b in range(B):
            channel_specs.append(ChannelActuatorSpec(
                channel_idx=b, driver_id="dayton_nd91_4", device_class="loudspeaker",
                role_layer="cavity", vmax_v=spk_nd91.d.Vmax_v, xmax_m=spk_nd91.d.Xmax_m,
                pmax_w=spk_nd91.d.Pmax_w, headroom_scale=1.0,
                si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
                xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd91, v_lim_pk_f=lim_nd91.copy(),
            ))
        variant = "double_leaf_cavity_120mm_nd91"
        twin_summary = "Dayton ND91-4 (120 mm Cavity)"

    elif arch_id == "E_volumetric_mimo":
        frame_only = False
        act_coords = build_volumetric_actuator_coords(room, n_channels=n_channels)
        B = act_coords.shape[0]
        channel_tf_scale = np.broadcast_to(scale_nd91[None, :], (B, f_rir.size)).copy()
        for b in range(B):
            channel_specs.append(ChannelActuatorSpec(
                channel_idx=b, driver_id="dayton_nd91_4", device_class="loudspeaker",
                role_layer="volumetric", vmax_v=spk_nd91.d.Vmax_v, xmax_m=spk_nd91.d.Xmax_m,
                pmax_w=spk_nd91.d.Pmax_w, headroom_scale=1.0,
                si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
                xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd91, v_lim_pk_f=lim_nd91.copy(),
            ))
        variant = f"volumetric_mimo_{B}ch_nd91"
        twin_summary = "Dayton ND91-4"

    elif arch_id == "F_coupled_cavity_impedance_screen":
        frame_only = False
        n_cav = max(2, int(round(0.40 * n_channels)))
        n_imp = max(2, int(round(0.35 * n_channels)))
        n_vol = max(2, n_channels - n_cav - n_imp)
        c_cav = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_cav, frame_only=True)
        c_imp = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_imp, frame_only=False)
        c_vol = build_volumetric_actuator_coords(room, n_channels=n_vol)
        act_coords = np.vstack([c_cav, c_imp, c_vol])
        B = act_coords.shape[0]
        channel_tf_scale = np.zeros((B, f_rir.size), dtype=np.complex128)
        channel_tf_scale[:n_cav] = scale_nd91 * cav_couple
        channel_tf_scale[n_cav : n_cav + n_imp] = scale_nd65
        channel_tf_scale[n_cav + n_imp :] = scale_nd91
        c_mut_inv_blocks.append((n_cav, n_cav + n_imp, _compute_c_mut_inv(c_imp, f_rir)))
        v_lim_imp = 0.85 * lim_nd65
        for b in range(B):
            if b < n_cav:
                channel_specs.append(ChannelActuatorSpec(
                    channel_idx=b, driver_id="dayton_nd91_4", device_class="loudspeaker",
                    role_layer="cavity", vmax_v=spk_nd91.d.Vmax_v, xmax_m=spk_nd91.d.Xmax_m,
                    pmax_w=spk_nd91.d.Pmax_w, headroom_scale=1.0,
                    si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
                    xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd91, v_lim_pk_f=lim_nd91.copy(),
                ))
            elif b < n_cav + n_imp:
                channel_specs.append(ChannelActuatorSpec(
                    channel_idx=b, driver_id="dayton_nd65_4", device_class="impedance_cell",
                    role_layer="impedance", vmax_v=cell_nd65.speaker_twin.d.Vmax_v,
                    xmax_m=cell_nd65.speaker_twin.d.Xmax_m, pmax_w=cell_nd65.speaker_twin.d.Pmax_w,
                    headroom_scale=0.85, si_feasibility_status=cell_nd65.si_feasibility_status,
                    xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd65, v_lim_pk_f=v_lim_imp.copy(),
                ))
            else:
                channel_specs.append(ChannelActuatorSpec(
                    channel_idx=b, driver_id="dayton_nd91_4", device_class="loudspeaker",
                    role_layer="volumetric", vmax_v=spk_nd91.d.Vmax_v, xmax_m=spk_nd91.d.Xmax_m,
                    pmax_w=spk_nd91.d.Pmax_w, headroom_scale=1.0,
                    si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
                    xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd91, v_lim_pk_f=lim_nd91.copy(),
                ))
        extra_beta_fn = lambda fq: cell_nd65.evaluate_cell_response(fq)["beta_off"]
        variant = f"coupled_cavity_{n_cav}_imp_{n_imp}_vol_{n_vol}"
        twin_summary = "Coupled ND91-4 (Cavity+Vol) + ND65-4 (Impedance Screen)"

    else:  # "AE_coupled_boundary_volumetric"
        frame_only = False
        n_a = max(2, n_channels // 2)
        n_e = max(2, n_channels - n_a)
        c_a = build_boundary_actuator_coords(room, aperture_size_m, n_channels=n_a, frame_only=False)
        c_e = build_volumetric_actuator_coords(room, n_channels=n_e)
        act_coords = np.vstack([c_a, c_e])
        B = act_coords.shape[0]
        channel_tf_scale = np.broadcast_to(scale_nd91[None, :], (B, f_rir.size)).copy()
        for b in range(B):
            channel_specs.append(ChannelActuatorSpec(
                channel_idx=b, driver_id="dayton_nd91_4", device_class="loudspeaker",
                role_layer=("aperture" if b < n_a else "volumetric"),
                vmax_v=spk_nd91.d.Vmax_v, xmax_m=spk_nd91.d.Xmax_m,
                pmax_w=spk_nd91.d.Pmax_w, headroom_scale=1.0,
                si_feasibility_status="SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED",
                xmax_verified=True, assumed_xmax_mm=None, discrete_ss=ss_nd91, v_lim_pk_f=lim_nd91.copy(),
            ))
        variant = f"coupled_aperture_{n_a}_volumetric_{n_e}"
        twin_summary = "Dayton ND91-4"

    act_clipped = np.clip(np.asarray(act_coords, dtype=np.float64), 0.04, dims[None, :] - 0.04)
    M_c = ctrl_coords.shape[0]
    M_e = eval_coords.shape[0]
    E = mon_coords.shape[0]
    P_ap = ap_pts_int.shape[0]

    # Interior ISM transfers for aperture patches, actuators, and internal disturbance
    int_noise_src = np.array([[0.72 * dims[0], 0.78 * dims[1], 1.15]], dtype=np.float64)
    int_noise_src = np.clip(int_noise_src, 0.15, dims[None, :] - 0.15)
    all_src = np.vstack([ap_pts_int, act_clipped, int_noise_src])
    all_rec = np.vstack([ctrl_coords, eval_coords, mon_coords])
    H_all, _ = compute_interior_ism_tf(
        room, all_src, all_rec, f_rir, fs_ism=fs_hz, max_order=max_order, rir_len_s=L_rir / float(fs_hz),
    )

    H_int_ap_ctrl = H_all[:M_c, :P_ap, :] / float(P_ap)
    H_int_ap_eval = H_all[M_c : M_c + M_e, :P_ap, :] / float(P_ap)
    H_int_ap_mon = H_all[M_c + M_e :, :P_ap, :] / float(P_ap)

    H_act_ctrl_raw = H_all[:M_c, P_ap : P_ap + B, :]
    H_act_eval_raw = H_all[M_c : M_c + M_e, P_ap : P_ap + B, :]
    H_act_mon_raw = H_all[M_c + M_e :, P_ap : P_ap + B, :]

    H_internal_ctrl = H_all[:M_c, P_ap + B :, :]
    H_internal_eval = H_all[M_c : M_c + M_e, P_ap + B :, :]
    H_internal_mon = H_all[M_c + M_e :, P_ap + B :, :]

    # Correlated + independent flanking
    H_flank_corr_ctrl = build_independent_flanking_transfer(f_rir, ctrl_coords, room.dimensions_m, K_ext, flanking_tl_db=flanking_tl_db)
    H_flank_corr_eval = build_independent_flanking_transfer(f_rir, eval_coords, room.dimensions_m, K_ext, flanking_tl_db=flanking_tl_db)
    H_flank_corr_mon = build_independent_flanking_transfer(f_rir, mon_coords, room.dimensions_m, K_ext, flanking_tl_db=flanking_tl_db)
    H_flank_ind_ctrl = build_independent_flanking_transfer(f_rir, ctrl_coords, room.dimensions_m, 1, flanking_tl_db=flanking_tl_db)
    H_flank_ind_eval = build_independent_flanking_transfer(f_rir, eval_coords, room.dimensions_m, 1, flanking_tl_db=flanking_tl_db)
    H_flank_ind_mon = build_independent_flanking_transfer(f_rir, mon_coords, room.dimensions_m, 1, flanking_tl_db=flanking_tl_db)

    # Optional InterfaceOperatorContract coupling (BUG-055)
    T_if_patch = np.ones((P_ap, K_ext, f_rir.size), dtype=np.complex128)
    M_act_if = np.ones((B, f_rir.size), dtype=np.complex128)
    interface_audit = None
    if interface_operator is not None:
        iface_res = interface_operator.evaluate_interface_coupling(
            actuator_coords=act_clipped,
            eval_coords=eval_coords,
            freqs_rir=f_rir,
            source_angles_deg=angles,
            extra_beta_fn=extra_beta_fn,
        )
        T_if_patch = iface_res["T_if_patch"]
        M_act_if = iface_res["M_act_if"]
        interface_audit = {
            "backend_name": iface_res["backend_name"],
            "n_dofs": iface_res["n_dofs"],
            "flux_reduction_db": iface_res["flux_reduction_db"],
            "passivity_verified": iface_res["passivity_verified"],
            "max_T_if_magnitude": iface_res["max_T_if_magnitude"],
        }

    # Baseline A (single 6mm glass facade + flanking, passive A->B NEVER credited as active!)
    TH_ext_A = bnd["t_eff_diag"][None, None, :] * ext["H_ext"]
    H_orig_A_ctrl = np.einsum("mpf,pkf->mkf", H_int_ap_ctrl, TH_ext_A) + H_flank_corr_ctrl
    H_orig_A_eval = np.einsum("mpf,pkf->mkf", H_int_ap_eval, TH_ext_A) + H_flank_corr_eval
    H_orig_A_mon = np.einsum("epf,pkf->ekf", H_int_ap_mon, TH_ext_A) + H_flank_corr_mon

    # Architecture-specific passive OFF envelope B
    TH_ext_B = TH_ext_A * T_if_patch
    H_ap_ctrl_B = np.einsum("mpf,pkf->mkf", H_int_ap_ctrl, TH_ext_B)
    H_ap_eval_B = np.einsum("mpf,pkf->mkf", H_int_ap_eval, TH_ext_B)
    H_ap_mon_B = np.einsum("epf,pkf->ekf", H_int_ap_mon, TH_ext_B)

    if arch_id in ("A_active_boundary", "E_volumetric_mimo", "AE_coupled_boundary_volumetric"):
        H_off_B_ctrl = H_ap_ctrl_B + H_flank_corr_ctrl
        H_off_B_eval = H_ap_eval_B + H_flank_corr_eval
        H_off_B_mon = H_ap_mon_B + H_flank_corr_mon
    elif arch_id == "B_active_impedance":
        H_off_B_ctrl = (H_ap_ctrl_B + H_flank_corr_ctrl) * passive_abs[None, None, :]
        H_off_B_eval = (H_ap_eval_B + H_flank_corr_eval) * passive_abs[None, None, :]
        H_off_B_mon = (H_ap_mon_B + H_flank_corr_mon) * passive_abs[None, None, :]
    elif arch_id == "C_structural_asac":
        att_c = 10.0 ** (-0.3 / 20.0)
        H_off_B_ctrl = (H_ap_ctrl_B + H_flank_corr_ctrl) * att_c
        H_off_B_eval = (H_ap_eval_B + H_flank_corr_eval) * att_c
        H_off_B_mon = (H_ap_mon_B + H_flank_corr_mon) * att_c
    elif arch_id == "D_active_cavity":
        H_off_B_ctrl = H_ap_ctrl_B * H_inner_ratio[None, None, :] + H_flank_corr_ctrl
        H_off_B_eval = H_ap_eval_B * H_inner_ratio[None, None, :] + H_flank_corr_eval
        H_off_B_mon = H_ap_mon_B * H_inner_ratio[None, None, :] + H_flank_corr_mon
    else:  # F_coupled_cavity_impedance_screen
        H_off_B_ctrl = (H_ap_ctrl_B * H_inner_ratio[None, None, :] + H_flank_corr_ctrl) * passive_abs[None, None, :]
        H_off_B_eval = (H_ap_eval_B * H_inner_ratio[None, None, :] + H_flank_corr_eval) * passive_abs[None, None, :]
        H_off_B_mon = (H_ap_mon_B * H_inner_ratio[None, None, :] + H_flank_corr_mon) * passive_abs[None, None, :]

    # Secondary paths G_* (with mutual coupling, plate modal radiation, cavity coupling, and electrical delay)
    elec_phase = np.exp(-1j * 2.0 * np.pi * f_rir * (float(electronics_delay_us) * 1e-6))

    def _assemble_G(H_ap_tgt: np.ndarray, H_act_tgt: np.ndarray) -> np.ndarray:
        if structural_rad_patch is not None:
            G_tgt = np.einsum("mpf,pbf->mbf", H_ap_tgt, structural_rad_patch)
        else:
            G_tgt = H_act_tgt.copy()
            for b0, b1, cm_inv in c_mut_inv_blocks:
                G_tgt[:, b0:b1, :] = np.einsum("mbf,fbc->mcf", H_act_tgt[:, b0:b1, :], cm_inv)
            G_tgt = G_tgt * channel_tf_scale[None, :, :]
        G_tgt = G_tgt * M_act_if[None, :, :] * elec_phase[None, None, :]
        G_tgt[:, :, f_rir <= 0.0] = 0.0
        return G_tgt

    G_ctrl_f = _assemble_G(H_int_ap_ctrl, H_act_ctrl_raw)
    G_eval_f = _assemble_G(H_int_ap_eval, H_act_eval_raw)
    G_mon_f = _assemble_G(H_int_ap_mon, H_act_mon_raw)

    # Reference acoustic feedback F_ref(f): actuators -> facade -> exterior ref mics
    d_act_ref = np.maximum(np.linalg.norm(ref_coords_ext[:, None, :] - act_clipped[None, :, :], axis=2), 0.25)
    k0 = 2.0 * np.pi * f_rir / SPEED_OF_SOUND_DEFAULT
    f_act_scale = np.abs(channel_tf_scale) if structural_rad_patch is not None else channel_tf_scale
    if structural_rad_patch is not None:
        # Structural shakers transmit acoustic feedback through plate velocity scaled by facade TL
        f_act_scale = scale_nd91[None, :] * 0.25
    F_ref_f = (
        (bnd["t_eff_diag"][None, None, :] * f_act_scale[None, :, :] * elec_phase[None, None, :])
        * (np.exp(-1j * d_act_ref[:, :, None] * k0[None, None, :]) / (4.0 * np.pi * d_act_ref[:, :, None]))
    )
    F_ref_f[:, :, f_rir <= 0.0] = 0.0

    # Causal time-domain RIRs
    g_ctrl_rir = _tf_to_causal_fir_padded(G_ctrl_f, L_rir)
    g_eval_rir = _tf_to_causal_fir_padded(G_eval_f, L_rir)
    g_mon_rir = _tf_to_causal_fir_padded(G_mon_f, L_rir)
    f_ref_rir = _tf_to_causal_fir_padded(F_ref_f, L_rir)
    f_ref_rir[:, :, 0] = 0.0

    v_lim_pk_bf = np.stack([spec.v_lim_pk_f for spec in channel_specs], axis=0)
    si_status = (
        channel_specs[0].si_feasibility_status
        if all(s.si_feasibility_status == channel_specs[0].si_feasibility_status for s in channel_specs)
        else "SPECIFIED_WITH_THERMAL_TRANSIENT_NOT_VERIFIED"
    )
    if any(not s.xmax_verified for s in channel_specs):
        si_status = "NOT_VERIFIED_XMAX_MISSING_IN_DATASHEET"

    return ArchPlantBundle(
        arch_id=arch_id,
        variant=variant,
        room=room,
        aperture_size_m=aperture_size_m,
        n_channels=B,
        frame_only_aperture=frame_only,
        channel_specs=tuple(channel_specs),
        si_feasibility_status=si_status,
        device_twin_summary=twin_summary,
        actuator_coords=act_clipped,
        ctrl_coords=np.asarray(ctrl_coords, dtype=np.float64),
        eval_coords=np.asarray(eval_coords, dtype=np.float64),
        mon_coords=np.asarray(mon_coords, dtype=np.float64),
        ref_coords_ext=ref_coords_ext,
        ap_pts_int=ap_pts_int,
        freqs_rir=f_rir,
        L_rir=L_rir,
        fs_hz=int(fs_hz),
        max_order=int(max_order),
        electronics_delay_us=float(electronics_delay_us),
        H_orig_A_ctrl_f=H_orig_A_ctrl,
        H_orig_A_eval_f=H_orig_A_eval,
        H_orig_A_mon_f=H_orig_A_mon,
        H_off_B_ctrl_f=H_off_B_ctrl,
        H_off_B_eval_f=H_off_B_eval,
        H_off_B_mon_f=H_off_B_mon,
        H_flank_corr_ctrl_f=H_flank_corr_ctrl,
        H_flank_corr_eval_f=H_flank_corr_eval,
        H_flank_corr_mon_f=H_flank_corr_mon,
        H_flank_ind_ctrl_f=H_flank_ind_ctrl,
        H_flank_ind_eval_f=H_flank_ind_eval,
        H_flank_ind_mon_f=H_flank_ind_mon,
        H_internal_ctrl_f=H_internal_ctrl,
        H_internal_eval_f=H_internal_eval,
        H_internal_mon_f=H_internal_mon,
        H_ref_f=ext["H_ref"],
        G_ctrl_f=G_ctrl_f,
        G_eval_f=G_eval_f,
        G_mon_f=G_mon_f,
        F_ref_f=F_ref_f,
        v_lim_pk_bf=v_lim_pk_bf,
        g_eval_rir=g_eval_rir,
        g_ctrl_rir=g_ctrl_rir,
        g_mon_rir=g_mon_rir,
        f_ref_rir=f_ref_rir,
        h_ref_rir=_tf_to_causal_fir_padded(ext["H_ref"], L_rir),
        h_ext_ctrl_orig_A_rir=_tf_to_causal_fir_padded(H_orig_A_ctrl, L_rir),
        h_ext_ctrl_off_B_rir=_tf_to_causal_fir_padded(H_off_B_ctrl, L_rir),
        h_ext_eval_orig_A_rir=_tf_to_causal_fir_padded(H_orig_A_eval, L_rir),
        h_ext_eval_off_B_rir=_tf_to_causal_fir_padded(H_off_B_eval, L_rir),
        h_ext_mon_orig_A_rir=_tf_to_causal_fir_padded(H_orig_A_mon, L_rir),
        h_ext_mon_off_B_rir=_tf_to_causal_fir_padded(H_off_B_mon, L_rir),
        h_flank_ind_ctrl_rir=_tf_to_causal_fir_padded(H_flank_ind_ctrl, L_rir),
        h_flank_ind_eval_rir=_tf_to_causal_fir_padded(H_flank_ind_eval, L_rir),
        h_flank_ind_mon_rir=_tf_to_causal_fir_padded(H_flank_ind_mon, L_rir),
        h_int_ctrl_rir=_tf_to_causal_fir_padded(H_internal_ctrl, L_rir),
        h_int_eval_rir=_tf_to_causal_fir_padded(H_internal_eval, L_rir),
        h_int_mon_rir=_tf_to_causal_fir_padded(H_internal_mon, L_rir),
        _channel_tf_scale_f=channel_tf_scale,
        _c_mut_inv_blocks=tuple(c_mut_inv_blocks),
        _structural_rad_patch_f=structural_rad_patch,
        _m_act_if_f=M_act_if,
        interface_audit=interface_audit,
        H_all_ism_cache=H_all,
    )
