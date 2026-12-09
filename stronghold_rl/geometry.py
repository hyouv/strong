"""Engine-aligned static attack-range geometry lookup tables for board observations."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .catalog import DATA_DIR

GEOM_DIM = 6
DIRS = ("RIGHT", "UP", "LEFT", "DOWN")


def rotate_offset(dr: int, dc: int, d_idx: int) -> tuple[int, int]:
    """Exact mirror of server/sim/dir.js rotateOffset for DIRS=('RIGHT','UP','LEFT','DOWN')."""
    if d_idx == 1:  # UP
        return (dc, -dr)
    if d_idx == 2:  # LEFT
        return (-dr, -dc)
    if d_idx == 3:  # DOWN
        return (-dc, dr)
    return (dr, dc)  # RIGHT


@dataclass(frozen=True)
class RangeGeometryTables:
    """Compact deduplicated lookup tables for O(1) CPU/GPU geometry features.

    table shape: [num_stages, 2 (is_boss), num_unique_ranges, 144 (36*4), 6] float32
    entity_range_idx shape: [num_entities] int64
    """

    table: np.ndarray
    entity_range_idx: np.ndarray
    num_unique_ranges: int

    def tile_features(self, stage_idx: int, is_boss: bool, entity_idx: int, cell: int, d_idx: int) -> np.ndarray:
        r_idx = int(self.entity_range_idx[entity_idx]) if 0 <= entity_idx < len(self.entity_range_idx) else 0
        s_idx = stage_idx if 0 <= stage_idx < self.table.shape[0] else 0
        return self.table[s_idx, 1 if is_boss else 0, r_idx, cell * 4 + d_idx]


_CACHE: dict[tuple[int, str], RangeGeometryTables] = {}


def _load_range_grids(data_dir: Path) -> dict[str, tuple[tuple[int, int], ...]]:
    grids: dict[str, tuple[tuple[int, int], ...]] = {}
    for fname in ("chess.json", "tokens.json"):
        path = data_dir / fname
        if not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        for key, rec in raw.items():
            if not isinstance(rec, dict):
                continue
            rg = rec.get("rangeGrid")
            if isinstance(rg, list) and rg:
                pts = tuple(sorted({(int(p[0]), int(p[1])) for p in rg if isinstance(p, (list, tuple)) and len(p) >= 2}))
            else:
                pts = ((0, 0),)
            grids[key] = pts
    return grids


def get_range_geometry(catalog, data_dir: Path | None = None) -> RangeGeometryTables:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    cache_key = (id(catalog), str(root.resolve()))
    cached = _CACHE.get(cache_key)
    if cached is not None:
        return cached

    raw_grids = _load_range_grids(root)
    unique_grids: list[tuple[tuple[int, int], ...]] = [()]  # 0 = empty / non-unit
    grid_to_idx: dict[tuple[tuple[int, int], ...], int] = {(): 0}
    entity_range_idx = np.zeros(catalog.num_entities, dtype=np.int64)

    for key, pts in raw_grids.items():
        eidx = catalog.entity_idx(key)
        if eidx <= 0 or eidx >= catalog.num_entities:
            continue
        ridx = grid_to_idx.get(pts)
        if ridx is None:
            ridx = len(unique_grids)
            grid_to_idx[pts] = ridx
            unique_grids.append(pts)
        entity_range_idx[eidx] = ridx

    num_stages = catalog.num_stages
    num_ranges = len(unique_grids)
    idx_to_stage: dict[int, str | None] = {0: None}
    for sid, sidx in catalog.stage_to_idx.items():
        idx_to_stage[sidx] = sid

    table = np.zeros((num_stages, 2, num_ranges, 144, GEOM_DIM), dtype=np.float32)
    for sidx in range(num_stages):
        sid = idx_to_stage.get(sidx)
        for boss_flag in (0, 1):
            spatial = catalog.stage_spatial(sid, is_boss=bool(boss_flag))
            is_ground = [sp.is_ground_path for sp in spatial]
            on_upper = [sp.on_upper_path for sp in spatial]
            on_lower = [sp.on_lower_path for sp in spatial]
            progress = [sp.path_progress for sp in spatial]
            deployable = [sp.deploy_cls in (1, 2) for sp in spatial]
            for ridx in range(1, num_ranges):
                pts = unique_grids[ridx]
                out = table[sidx, boss_flag, ridx]
                for cell in range(36):
                    r, c = divmod(cell, 9)
                    self_path = 1.0 if is_ground[cell] else 0.0
                    for d_idx in range(4):
                        g_cnt = u_cnt = l_cnt = a_cnt = 0
                        p_sum = 0.0
                        for dr, dc in pts:
                            rdr, rdc = rotate_offset(dr, dc, d_idx)
                            tr, tc = r + rdr, c + rdc
                            if 0 <= tr < 4 and 0 <= tc < 9:
                                tid = tr * 9 + tc
                                if is_ground[tid]:
                                    g_cnt += 1
                                    p_sum += progress[tid]
                                if on_upper[tid]:
                                    u_cnt += 1
                                if on_lower[tid]:
                                    l_cnt += 1
                                if deployable[tid]:
                                    a_cnt += 1
                        row = out[cell * 4 + d_idx]
                        row[0] = (12.0 if g_cnt > 12 else float(g_cnt)) / 12.0
                        row[1] = (8.0 if u_cnt > 8 else float(u_cnt)) / 8.0
                        row[2] = (8.0 if l_cnt > 8 else float(l_cnt)) / 8.0
                        row[3] = (p_sum / g_cnt) if g_cnt > 0 else 0.0
                        row[4] = (12.0 if a_cnt > 12 else float(a_cnt)) / 12.0
                        row[5] = self_path

    result = RangeGeometryTables(table=table, entity_range_idx=entity_range_idx, num_unique_ranges=num_ranges)
    _CACHE[cache_key] = result
    return result
