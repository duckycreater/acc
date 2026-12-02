"""
spatial_grids.py
Strictly separated spatial point sets (Control, Validation >=300 pts, Stress >=1000 pts)
and parametric 4-topology source placement generators for AAS-Bar V4.1 (Roadmap Section 06).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.physics.modal_solver import RoomSpec


@dataclass(frozen=True)
class SpatialPointSets:
    control_coords: np.ndarray      # (M_ctrl, 3)
    validation_coords: np.ndarray   # (M_val, 3), >= 300 pts across multiple heights
    stress_coords: np.ndarray       # (M_stress, 3), >= 1000 pts volumetric
    validation_heights_m: tuple[float, ...]
    validation_xy_shape: tuple[int, int]  # (ny, nx) per height slice
    validation_grid_x: np.ndarray
    validation_grid_y: np.ndarray


def _make_3d_grid(
    dims: tuple[float, float, float],
    nx: int,
    ny: int,
    heights_m: list[float],
    margin_m: float,
    x_offset_frac: float = 0.0,
    y_offset_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lx, ly, lz = dims
    mx = min(margin_m, 0.25 * lx)
    my = min(margin_m, 0.25 * ly)
    dx = (lx - 2.0 * mx) / max(nx, 1)
    dy = (ly - 2.0 * my) / max(ny, 1)
    xs = np.linspace(mx + x_offset_frac * dx, lx - mx - (1.0 - x_offset_frac) * dx if x_offset_frac > 0 else lx - mx, nx)
    ys = np.linspace(my + y_offset_frac * dy, ly - my - (1.0 - y_offset_frac) * dy if y_offset_frac > 0 else ly - my, ny)

    pts = []
    for z in heights_m:
        z_clamped = float(np.clip(z, 0.25, lz - 0.25))
        Xg, Yg = np.meshgrid(xs, ys)  # (ny, nx)
        Zg = np.full_like(Xg, z_clamped)
        pts.append(np.column_stack([Xg.ravel(), Yg.ravel(), Zg.ravel()]))
    return np.vstack(pts), xs, ys


def build_spatial_point_sets(
    room: RoomSpec,
    grid_cfg: dict[str, Any],
) -> SpatialPointSets:
    """
    Build strictly disjoint Control, Validation (>=300 pts, 3 heights), and Stress (>=1000 pts)
    living-zone point sets. Zero coordinate overlap between control and validation.
    """
    margin = float(grid_cfg.get("wall_margin_m", 0.35))
    c_nx, c_ny = (int(v) for v in grid_cfg.get("control_grid_xy", [8, 6]))
    c_heights = [float(z) for z in grid_cfg.get("control_heights_m", [1.05, 1.45])]

    v_nx, v_ny = (int(v) for v in grid_cfg.get("validation_grid_xy", [11, 10]))
    v_heights = [float(z) for z in grid_cfg.get("validation_heights_m", [0.90, 1.20, 1.55])]

    s_nx, s_ny = (int(v) for v in grid_cfg.get("stress_grid_xy", [17, 15]))
    s_heights = [float(z) for z in grid_cfg.get("stress_heights_m", [0.85, 1.15, 1.45, 1.75])]

    ctrl, _, _ = _make_3d_grid(room.dimensions_m, c_nx, c_ny, c_heights, margin, 0.0, 0.0)
    val, vx, vy = _make_3d_grid(room.dimensions_m, v_nx, v_ny, v_heights, margin, 0.25, 0.25)
    stress, _, _ = _make_3d_grid(room.dimensions_m, s_nx, s_ny, s_heights, margin * 0.85, 0.13, 0.17)

    if val.shape[0] < 300:
        raise ValueError(f"Validation grid must have >= 300 points, got {val.shape[0]}")
    if stress.shape[0] < 1000:
        raise ValueError(f"Stress grid must have >= 1000 points, got {stress.shape[0]}")

    return SpatialPointSets(
        control_coords=ctrl,
        validation_coords=val,
        stress_coords=stress,
        validation_heights_m=tuple(v_heights),
        validation_xy_shape=(v_ny, v_nx),
        validation_grid_x=vx,
        validation_grid_y=vy,
    )


def generate_topology_positions(
    room: RoomSpec,
    topology_name: str,
    n_bars: int,
    wall_standoff_m: float = 0.20,
    corner_standoff_m: float = 0.25,
) -> np.ndarray:
    """
    Generate physical 3D source positions (B, 3) for the 4 Phase A topologies
    across B in {2, 4, 6, 8} inside any rectangular room.

    Topologies:
      - distributed_wall : V4.0-style perimeter mid-height bars (reproduces R03 V4.0 geometry)
      - boundary_array   : Clustered near primary noise entry wall (x = standoff) across y & z
      - hybrid           : Half on primary entry wall + half in far room corners (varied heights)
      - corner_oriented  : Trihedral room corners alternating low/high heights (max modal coupling)
    """
    if n_bars not in (2, 4, 6, 8):
        raise ValueError(f"n_bars must be in (2, 4, 6, 8), got {n_bars}")

    lx, ly, lz = room.dimensions_m
    ws = min(wall_standoff_m, 0.15 * min(lx, ly))
    cs = min(corner_standoff_m, 0.15 * min(lx, ly))
    z_mid = 0.50 * lz
    z_low = max(0.30, 0.20 * lz)
    z_high = min(lz - 0.30, 0.80 * lz)

    if topology_name == "distributed_wall":
        # Reproduces V4.0 ALL_BARS layout proportionally for any room (exact match on R03)
        full_8 = [
            [ws, 0.50 * ly, z_mid],          # Bar 1: North (entry wall center)
            [lx - ws, 0.50 * ly, z_mid],     # Bar 2: South wall center
            [0.50 * lx, ws, z_mid],          # Bar 3: West wall center
            [0.50 * lx, ly - ws, z_mid],     # Bar 4: East wall center
            [ws, 0.214 * ly, z_mid],         # Bar 5: NW entry edge
            [ws, 0.786 * ly, z_mid],         # Bar 6: NE entry edge
            [lx - cs, 0.214 * ly, z_mid],    # Bar 7: SW wall edge
            [lx - cs, 0.786 * ly, z_mid],    # Bar 8: SE wall edge
        ]
        coords = np.array(full_8[:n_bars], dtype=np.float64)

    elif topology_name == "boundary_array":
        # Concentrated near the primary entry plane (x = ws) covering aperture width & height
        full_8 = [
            [ws, 0.35 * ly, z_low],
            [ws, 0.65 * ly, z_high],
            [ws, 0.20 * ly, z_mid],
            [ws, 0.80 * ly, z_mid],
            [ws, 0.50 * ly, z_low],
            [ws, 0.50 * ly, z_high],
            [ws, 0.12 * ly, z_high],
            [ws, 0.88 * ly, z_low],
        ]
        coords = np.array(full_8[:n_bars], dtype=np.float64)

    elif topology_name == "hybrid":
        # Balanced split: primary entry boundary control + far-corner modal control
        if n_bars == 2:
            coords = np.array([
                [ws, 0.50 * ly, z_mid],
                [lx - cs, ly - cs, z_low],
            ], dtype=np.float64)
        elif n_bars == 4:
            coords = np.array([
                [ws, 0.35 * ly, z_mid],
                [ws, 0.65 * ly, z_low],
                [lx - cs, cs, z_high],
                [lx - cs, ly - cs, z_low],
            ], dtype=np.float64)
        elif n_bars == 6:
            coords = np.array([
                [ws, 0.50 * ly, z_mid],
                [ws, cs, z_low],
                [ws, ly - cs, z_high],
                [lx - cs, cs, z_high],
                [lx - cs, ly - cs, z_low],
                [0.55 * lx, ly - ws, z_high],
            ], dtype=np.float64)
        else:  # 8
            coords = np.array([
                [ws, 0.35 * ly, z_low],
                [ws, 0.65 * ly, z_high],
                [ws, cs, z_high],
                [ws, ly - cs, z_low],
                [lx - cs, cs, z_low],
                [lx - cs, ly - cs, z_high],
                [lx - cs, cs, z_high],
                [lx - cs, ly - cs, z_low],
            ], dtype=np.float64)

    elif topology_name == "corner_oriented":
        # All 8 trihedral corners of the rectangular enclosure (maximum modal antinode coupling)
        full_8 = [
            [cs, cs, z_low],                 # Front-Left-Low
            [lx - cs, ly - cs, z_high],      # Back-Right-High (opposite diagonal)
            [cs, ly - cs, z_high],           # Front-Right-High
            [lx - cs, cs, z_low],            # Back-Left-Low
            [cs, cs, z_high],                # Front-Left-High
            [lx - cs, ly - cs, z_low],       # Back-Right-Low
            [cs, ly - cs, z_low],            # Front-Right-Low
            [lx - cs, cs, z_high],           # Back-Left-High
        ]
        coords = np.array(full_8[:n_bars], dtype=np.float64)

    else:
        raise ValueError(
            f"Unknown topology '{topology_name}'. "
            "Expected one of: distributed_wall, boundary_array, hybrid, corner_oriented"
        )

    # Strict interior safety clip
    eps = 0.05
    coords[:, 0] = np.clip(coords[:, 0], eps, lx - eps)
    coords[:, 1] = np.clip(coords[:, 1], eps, ly - eps)
    coords[:, 2] = np.clip(coords[:, 2], eps, lz - eps)
    return coords
