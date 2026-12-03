"""Unified DEM loader: high-detail eroded demo terrain, GeoTIFF/PNG, and AWS Terrarium tiles."""

from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import numba as nb
import requests
from PIL import Image
from requests.adapters import HTTPAdapter

from . import VERSION
from .config import APP_HOME, ASPECT_RATIOS, DemConfig

logger = logging.getLogger("toporender")

TILE_SIZE = 256
MAX_ZOOM = 15
MAX_TILES = 1024
EARTH_MPP_Z0 = 156543.03392
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
MARGIN_FRAC = 0.06

_SESSION_LOCK = threading.Lock()
_SESSION: Optional[requests.Session] = None


@dataclass(frozen=True)
class DemGrid:
    """Loaded elevation grid in meters (with shadow margin around core)."""

    elev: np.ndarray                 # float32 (H_full, W_full) in meters
    valid: np.ndarray                # bool (H_full, W_full)
    core: Tuple[int, int, int, int]  # (row0, row1, col0, col1)
    mpp: float                       # meters per pixel (X)
    ax: float = 1.0                  # pixel X aspect factor
    ay: float = 1.0                  # pixel Y aspect factor
    lat: float = -22.5               # center latitude (degrees)
    source: str = "demo"

    @property
    def core_shape(self) -> Tuple[int, int]:
        r0, r1, c0, c1 = self.core
        return (r1 - r0, c1 - c0)


# ---------------------------------------------------------------------------
# Fast Numba Procedural Eroded Alpine Demo DEM (Zero-blur dendritic detail!)
# ---------------------------------------------------------------------------

@nb.njit(fastmath=True, inline="always")
def _hash2(ix: int, iy: int, seed: int) -> np.float32:
    n = np.int64(ix) * np.int64(374761393) + np.int64(iy) * np.int64(668265263) + np.int64(seed) * np.int64(1442695041)
    n = (n ^ (n >> 13)) * np.int64(1274126177)
    n = n ^ (n >> 16)
    return np.float32((n & np.int64(0x7FFFFFFF)) * (1.0 / 2147483647.0))


@nb.njit(fastmath=True, inline="always")
def _grad_noise_and_deriv(x: np.float32, y: np.float32, seed: int):
    """Smooth quintic value noise + exact analytical derivatives (for erosion modulation!)."""
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    fx = x - np.float32(ix)
    fy = y - np.float32(iy)

    # Quintic fade: u = 6t^5 - 15t^4 + 10t^3, du = 30t^4 - 60t^3 + 30t^2
    u = fx * fx * fx * (fx * (fx * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0))
    v = fy * fy * fy * (fy * (fy * np.float32(6.0) - np.float32(15.0)) + np.float32(10.0))
    du = np.float32(30.0) * fx * fx * (fx - np.float32(1.0)) * (fx - np.float32(1.0))
    dv = np.float32(30.0) * fy * fy * (fy - np.float32(1.0)) * (fy - np.float32(1.0))

    a = _hash2(ix, iy, seed)
    b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed)
    d = _hash2(ix + 1, iy + 1, seed)

    k0 = a
    k1 = b - a
    k2 = c - a
    k3 = a - b - c + d

    val = k0 + k1 * u + k2 * v + k3 * u * v
    dx = (k1 + k3 * v) * du
    dy = (k2 + k3 * u) * dv
    return val, dx, dy


@nb.njit(parallel=True, cache=True, fastmath=True)
def _generate_eroded_alpine_nb(h: int, w: int, seed: int) -> np.ndarray:
    """Synthesize a hyper-detailed dendritic eroded mountain range DEM.

    Uses Inigo Quilez derivative-damped ridged multifractal (fBm erosion trick):
    steep slopes spawn sharp dendritic secondary ridges and fine gullies while
    valley floors flatten naturally into realistic alluvial basins — mimicking
    real LiDAR/SRTM terrain at every zoom level up to 8192 px!
    """
    out = np.empty((h, w), np.float32)
    inv_s = np.float32(1.0 / max(h, w))
    # Rotate each octave by golden-ish orthogonal matrix to eliminate grid axes
    m00 = np.float32(0.80)
    m01 = np.float32(-0.60)
    m10 = np.float32(0.60)
    m11 = np.float32(0.80)

    for i in nb.prange(h):
        yn = np.float32(i) * inv_s
        for j in range(w):
            xn = np.float32(j) * inv_s

            # Domain warp for natural tectonic folding
            wx, _, _ = _grad_noise_and_deriv(xn * np.float32(3.2) + np.float32(4.1),
                                             yn * np.float32(3.2) + np.float32(1.7), seed + 1)
            wy, _, _ = _grad_noise_and_deriv(xn * np.float32(3.2) + np.float32(9.3),
                                             yn * np.float32(3.2) + np.float32(6.2), seed + 2)
            px = xn * np.float32(3.6) + (wx - np.float32(0.5)) * np.float32(0.75)
            py = yn * np.float32(3.6) + (wy - np.float32(0.5)) * np.float32(0.75)

            # Macro tectonic massif envelope (NW-SE cordillera + wide alluvial plain & valley)
            d_spine = xn - np.float32(0.42) + np.float32(0.14) * np.sin(yn * np.float32(4.6))
            spine = np.exp(-(d_spine * d_spine) / np.float32(0.085))
            massif_se = np.exp(-(((xn - np.float32(0.72)) ** 2) / np.float32(0.09)
                                 + ((yn - np.float32(0.68)) ** 2) / np.float32(0.11)))
            massif_ne = np.exp(-(((xn - np.float32(0.82)) ** 2) / np.float32(0.045)
                                 + ((yn - np.float32(0.22)) ** 2) / np.float32(0.055)))
            macro = np.float32(0.16) + np.float32(0.95) * spine + np.float32(0.72) * massif_se + np.float32(0.48) * massif_ne

            # 10-octave smooth-ridged multifractal (natural alpine peaks & dendritic spurs, zero knife-edge artifacts)
            elev_r = np.float32(0.0)
            elev_f = np.float32(0.0)
            amp = np.float32(1.0)
            weight = np.float32(1.0)
            dx_acc = np.float32(0.0)
            dy_acc = np.float32(0.0)
            qx = px
            qy = py
            eps_r = np.float32(0.035)
            for oct_i in range(10):
                n, gx, gy = _grad_noise_and_deriv(qx, qy, seed + 10 + oct_i * 7)
                # Smooth C-infinity ridge fold: 1 - sqrt((2n - 1)^2 + eps)
                s_val = np.float32(2.0) * n - np.float32(1.0)
                sq = np.sqrt(s_val * s_val + eps_r)
                r = np.float32(1.0) - sq
                if r < np.float32(0.0):
                    r = np.float32(0.0)
                # Analytic derivative of smooth ridge
                dr_dn = np.float32(-2.0) * s_val / sq
                rgx = dr_dn * gx
                rgy = dr_dn * gy
                r2 = r * r
                dx_acc += rgx * amp
                dy_acc += rgy * amp
                # Erosion-like gradient damping: steep slopes carve fine dendritic gullies
                grad_damp = np.float32(1.0) / (np.float32(1.0) + np.float32(0.55) * (dx_acc * dx_acc + dy_acc * dy_acc))
                elev_r += r2 * weight * amp * grad_damp
                elev_f += n * amp * grad_damp
                weight = min(np.float32(1.0), max(np.float32(0.22), r * np.float32(1.35)))
                amp *= np.float32(0.52)
                nx_q = (m00 * qx + m01 * qy) * np.float32(2.04) + np.float32(1.37)
                ny_q = (m10 * qx + m11 * qy) * np.float32(2.04) + np.float32(2.91)
                qx, qy = nx_q, ny_q

            # Combine ridged mountain crests with broad alluvial valleys (like real SRTM/LiDAR!)
            raw_h = (elev_r * np.float32(0.76) + elev_f * np.float32(0.24)) * macro * np.float32(2400.0)
            # Smooth alluvial plains at low elevation (flat valley floors + sharp mountain foothills!)
            basin = np.float32(460.0)
            if raw_h < basin:
                t = raw_h / basin
                h_m = basin * (np.float32(0.10) * t + np.float32(0.90) * t * t * t)
            else:
                h_m = raw_h

            # Coastal bay in SW corner
            bay = np.exp(-(((xn - np.float32(0.08)) ** 2) / np.float32(0.028)
                           + ((yn - np.float32(0.88)) ** 2) / np.float32(0.036))) * np.float32(920.0)
            h_m = h_m - bay - np.float32(85.0)
            if h_m < np.float32(-200.0):
                h_m = np.float32(-200.0)
            out[i, j] = h_m
    return out


def generate_demo_dem(long_side: int, seed: int = 42) -> DemGrid:
    """Generate high-detail eroded alpine Demo DEM directly at target resolution."""
    w = int(long_side)
    h = int(round(long_side * 0.85))
    margin = max(8, int(round(MARGIN_FRAC * max(h, w))))
    full_h = h + 2 * margin
    full_w = w + 2 * margin
    elev = _generate_eroded_alpine_nb(full_h, full_w, seed)
    valid = np.ones((full_h, full_w), dtype=bool)
    mpp = 45000.0 / float(max(h, w))  # ~45 km wide mountain range
    return DemGrid(
        elev=elev,
        valid=valid,
        core=(margin, margin + h, margin, margin + w),
        mpp=mpp,
        ax=1.0,
        ay=1.0,
        lat=-22.5,
        source="demo",
    )


# ---------------------------------------------------------------------------
# Online AWS Terrarium Elevation Tiles
# ---------------------------------------------------------------------------

def _lonlat_to_pixel(lon: float, lat: float, z: int) -> Tuple[float, float]:
    lat = max(-85.0, min(85.0, lat))
    n = TILE_SIZE * (2 ** z)
    px = (lon + 180.0) / 360.0 * n
    py = (1.0 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2.0 * n
    return px, py


def _meters_per_pixel(lat: float, z: int) -> float:
    return EARTH_MPP_Z0 * math.cos(math.radians(lat)) / (2 ** z)


def _get_session() -> requests.Session:
    global _SESSION
    with _SESSION_LOCK:
        if _SESSION is None:
            s = requests.Session()
            adapter = HTTPAdapter(pool_maxsize=12)
            s.mount("https://", adapter)
            s.mount("http://", adapter)
            s.headers.update({"User-Agent": f"TopoRender/{VERSION}"})
            _SESSION = s
        return _SESSION


def _download_tile(z: int, x: int, y: int) -> Path:
    dest = APP_HOME / "tiles" / str(z) / str(x) / f"{y}.png"
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = TERRARIUM_URL.format(z=z, x=x, y=y)
    session = _get_session()
    last_err: Optional[Exception] = None
    for attempt in range(4):
        try:
            resp = session.get(url, timeout=18.0)
            resp.raise_for_status()
            tmp = dest.with_name(f"{dest.name}.{uuid.uuid4().hex}.tmp")
            tmp.write_bytes(resp.content)
            with Image.open(tmp) as im:
                if im.size != (TILE_SIZE, TILE_SIZE):
                    raise ValueError(f"Tile inválido {im.size}")
            os.replace(tmp, dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep((0.4 * (2 ** attempt)) * random.uniform(0.8, 1.2))
    raise RuntimeError(f"Falha ao baixar tile ({z}/{x}/{y}): {last_err}")


def _decode_terrarium(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    return (arr[:, :, 0] * np.float32(256.0) + arr[:, :, 1] + arr[:, :, 2] * np.float32(1.0 / 256.0)
            - np.float32(32768.0))


def load_terrarium_dem(bbox: Tuple[float, float, float, float], long_side: int) -> DemGrid:
    """Download/load cached Terrarium tiles for bbox and build crisp DemGrid."""
    west, south, east, north = bbox
    # Choose zoom whose native pixels cover long_side without exceeding MAX_TILES
    chosen_z = MAX_ZOOM
    for z in range(MAX_ZOOM + 1):
        x0, y0 = _lonlat_to_pixel(west, north, z)
        x1, y1 = _lonlat_to_pixel(east, south, z)
        if max(x1 - x0, y1 - y0) >= long_side:
            chosen_z = z
            break

    while chosen_z > 0:
        x0, y0 = _lonlat_to_pixel(west, north, chosen_z)
        x1, y1 = _lonlat_to_pixel(east, south, chosen_z)
        dx, dy = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
        if dx >= dy:
            W, H = int(long_side), max(16, int(round(long_side * dy / dx)))
        else:
            W, H = max(16, int(round(long_side * dx / dy))), int(long_side)
        sx, sy = W / dx, H / dy
        M = int(math.ceil(MARGIN_FRAC * max(W, H)))
        lim = float(TILE_SIZE * (2 ** chosen_z))
        xs0, xs1 = max(0.0, x0 - M / sx), min(lim, x1 + M / sx)
        ys0, ys1 = max(0.0, y0 - M / sy), min(lim, y1 + M / sy)
        tx0, tx1 = int(math.floor(xs0 / TILE_SIZE)), int(math.floor((xs1 - 1e-9) / TILE_SIZE))
        ty0, ty1 = int(math.floor(ys0 / TILE_SIZE)), int(math.floor((ys1 - 1e-9) / TILE_SIZE))
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= MAX_TILES:
            break
        chosen_z -= 1

    tiles = [(chosen_z, tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    with ThreadPoolExecutor(max_workers=10) as pool:
        paths = list(pool.map(lambda t: _download_tile(*t), tiles))

    ntx, nty = tx1 - tx0 + 1, ty1 - ty0 + 1
    mosaic = np.empty((nty * TILE_SIZE, ntx * TILE_SIZE), dtype=np.float32)
    for (z_, tx, ty), p in zip(tiles, paths):
        r0, c0 = (ty - ty0) * TILE_SIZE, (tx - tx0) * TILE_SIZE
        mosaic[r0:r0 + TILE_SIZE, c0:c0 + TILE_SIZE] = _decode_terrarium(p)

    ml = int(round((x0 - xs0) * sx))
    mr = int(round((xs1 - x1) * sx))
    mt = int(round((y0 - ys0) * sy))
    mb = int(round((ys1 - y1) * sy))
    full_w = W + ml + mr
    full_h = H + mt + mb

    ox, oy = tx0 * TILE_SIZE, ty0 * TILE_SIZE
    box = (xs0 - ox, ys0 - oy, xs1 - ox, ys1 - oy)
    resample = Image.LANCZOS if sx <= 1.0 else Image.BICUBIC
    elev = np.asarray(
        Image.fromarray(mosaic, mode="F").resize((full_w, full_h), resample, box=box),
        dtype=np.float32,
    )
    lat_c = 0.5 * (south + north)
    mpp = _meters_per_pixel(lat_c, chosen_z) / sx
    return DemGrid(
        elev=np.ascontiguousarray(elev, dtype=np.float32),
        valid=np.ones((full_h, full_w), dtype=bool),
        core=(mt, mt + H, ml, ml + W),
        mpp=float(mpp),
        ax=1.0,
        ay=1.0,
        lat=lat_c,
        source="terrarium",
    )


# ---------------------------------------------------------------------------
# Local File Loader (GeoTIFF / PNG Heightmaps — Full Native Resolution!)
# ---------------------------------------------------------------------------

def _fit_dims(h: int, w: int, long_side: int) -> Tuple[int, int]:
    """Scale down if native > long_side; preserve native resolution if smaller."""
    cur = max(h, w)
    if cur <= long_side:
        return h, w
    s = float(long_side) / float(cur)
    return max(16, int(round(h * s))), max(16, int(round(w * s)))


def _repair_internal_nodata_holes(elev: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Eliminate internal nodata bug holes inside landmasses via smooth inpainting.

    Any `~valid` region that does NOT touch the outer image boundary (e.g. missing
    SRTM tiles or inland voids inside a continent) is smoothly interpolated from
    its surrounding valid terrain and marked valid — so DEM nodata bugs NEVER
    appear inside the map! Outer ocean/background borders remain `valid=False`.
    """
    if valid.all() or not valid.any():
        return elev, valid

    inv = (~valid).astype(np.uint8)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_lbl <= 1:
        return elev, valid

    border_lbls = (
        set(np.unique(labels[0, :]).tolist())
        | set(np.unique(labels[-1, :]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    )
    hole_mask = np.zeros(valid.shape, dtype=np.uint8)
    has_holes = False
    for lbl in range(1, n_lbl):
        if lbl not in border_lbls:
            hole_mask[labels == lbl] = 255
            has_holes = True

    if not has_holes:
        return elev, valid

    # Fast float32 Telea inpainting fills every internal DEM void seamlessly
    repaired = cv2.inpaint(elev.astype(np.float32), hole_mask, 5, cv2.INPAINT_TELEA)
    new_valid = valid | (hole_mask > 0)
    return np.ascontiguousarray(repaired, np.float32), np.ascontiguousarray(new_valid, bool)


def _trim_outer_nodata(elev: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Crop away arbitrary empty outer nodata borders baked into the source GeoTIFF."""
    if valid.all() or not valid.any():
        return elev, valid
    ys, xs = np.where(valid)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    if (y1 - y0) >= 8 and (x1 - x0) >= 8:
        return np.ascontiguousarray(elev[y0:y1, x0:x1], np.float32), np.ascontiguousarray(valid[y0:y1, x0:x1], bool)
    return elev, valid


def _apply_framing(
    elev: np.ndarray,
    valid: np.ndarray,
    long_side: int,
    aspect_ratio: str = "free",
    padding: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Center the terrain on a user-sized floor/ocean matching aspect_ratio & padding (0..120%)."""
    h, w = elev.shape
    target_ar = ASPECT_RATIOS.get(aspect_ratio)
    pad_frac = max(0.0, min(1.20, float(padding)))

    # 1) Add user-controlled ocean/floor expansion around the trimmed DEM
    if pad_frac > 1e-4:
        pm = max(1, int(round(max(h, w) * pad_frac * 0.5)))
        elev = np.pad(elev, ((pm, pm), (pm, pm)), mode="constant", constant_values=np.float32(0.0))
        valid = np.pad(valid, ((pm, pm), (pm, pm)), mode="constant", constant_values=False)
        h, w = elev.shape

    # 2) Pad width or height symmetrically with floor (valid=False, elev=0) to match exact aspect ratio
    if target_ar is not None:
        cur_ar = w / float(h)
        if cur_ar < target_ar - 1e-3:
            new_w = int(round(h * target_ar))
            extra = max(0, new_w - w)
            pl = extra // 2
            pr = extra - pl
            elev = np.pad(elev, ((0, 0), (pl, pr)), mode="constant", constant_values=np.float32(0.0))
            valid = np.pad(valid, ((0, 0), (pl, pr)), mode="constant", constant_values=False)
        elif cur_ar > target_ar + 1e-3:
            new_h = int(round(w / target_ar))
            extra = max(0, new_h - h)
            pt = extra // 2
            pb = extra - pt
            elev = np.pad(elev, ((pt, pb), (0, 0)), mode="constant", constant_values=np.float32(0.0))
            valid = np.pad(valid, ((pt, pb), (0, 0)), mode="constant", constant_values=False)
        h, w = elev.shape

    # 3) Rescale cleanly so final canvas matches long_side without floor bleeding into land
    cur_long = max(h, w)
    scale = 1.0
    if cur_long > long_side:
        scale = float(long_side) / float(cur_long)
        nh = max(16, int(round(h * scale)))
        nw = max(16, int(round(w * scale)))
        v_f = valid.astype(np.float32)
        num = cv2.resize(elev * v_f, (nw, nh), interpolation=cv2.INTER_AREA)
        den = cv2.resize(v_f, (nw, nh), interpolation=cv2.INTER_AREA)
        valid = den >= np.float32(0.5)
        elev = np.where(valid, num / np.maximum(den, np.float32(1e-4)), np.float32(0.0)).astype(np.float32)

    return np.ascontiguousarray(elev, np.float32), np.ascontiguousarray(valid, bool), scale


def _pad_shadow_margin(elev: np.ndarray, valid: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int, int, int]]:
    h, w = elev.shape
    m = max(6, int(round(MARGIN_FRAC * max(h, w))))
    e_pad = np.ascontiguousarray(np.pad(elev, ((m, m), (m, m)), mode="edge"), dtype=np.float32)
    v_pad = np.ascontiguousarray(np.pad(valid, ((m, m), (m, m)), mode="edge"), dtype=bool)
    return e_pad, v_pad, (m, m + h, m, m + w)


def load_file_dem(
    cfg: DemConfig,
    long_side: int,
    aspect_ratio: str = "free",
    padding: float = 0.0,
) -> DemGrid:
    """Load local GeoTIFF (.tif/.tiff) or PNG heightmap at full crisp detail.

    Uses GDAL/rasterio masked resampling so nodata values (e.g. 32767 or -32768
    in HydroSHEDS/SRTM continental DEMs) NEVER contaminate coastlines and sit
    cleanly on the flat physical floor/ocean plane (elev=0, valid=False).
    """
    if not cfg.path:
        raise ValueError("dem.path é obrigatório quando dem.source='file'")
    path = Path(cfg.path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo DEM não encontrado: {path}")

    low = path.name.lower()
    if low.endswith((".tif", ".tiff")):
        import rasterio
        from rasterio.enums import Resampling

        with rasterio.open(path) as src:
            th, tw = _fit_dims(src.height, src.width, long_side)
            resamp = Resampling.bilinear if (th < src.height or tw < src.width) else Resampling.nearest
            # masked=True prevents nodata values (like 32767) from bleeding across coastlines!
            masked = src.read(1, out_shape=(th, tw), resampling=resamp, masked=True)
            valid = ~np.ma.getmaskarray(masked)
            raw = np.ma.filled(masked, 0.0).astype(np.float32)

            if cfg.nodata is not None and math.isfinite(cfg.nodata):
                valid &= ~np.isclose(raw, np.float32(cfg.nodata), rtol=0.0, atol=1e-4)
            valid &= np.isfinite(raw)

            scale = cfg.scale if cfg.scale != 1.0 else (float(src.scales[0]) if src.scales and src.scales[0] else 1.0)
            offset = cfg.offset if cfg.offset != 0.0 else (float(src.offsets[0]) if src.offsets and src.offsets[0] else 0.0)
            elev = np.where(valid, raw * np.float32(scale) + np.float32(offset), np.float32(0.0)).astype(np.float32)

            rx = abs(float(src.transform.a)) * (src.width / float(tw))
            ry = abs(float(src.transform.e)) * (src.height / float(th))
            lat = cfg.lat
            if src.crs and src.crs.is_geographic:
                lat = 0.5 * (src.bounds.bottom + src.bounds.top)
                cos_lat = max(math.cos(math.radians(lat)), 0.1)
                mpp_x = rx * 111320.0 * cos_lat
                mpp_y = ry * 111320.0
            else:
                mpp_x = max(rx, 1e-3)
                mpp_y = max(ry, 1e-3)
            mpp = float(cfg.mpp) if cfg.mpp is not None else mpp_x
            ax = 1.0
            ay = float(mpp_y / max(mpp_x, 1e-6))
    else:
        with Image.open(path) as im:
            raw = np.asarray(im, dtype=np.float32)
            if raw.ndim == 3:
                raw = raw[:, :, 0]
        th, tw = _fit_dims(raw.shape[0], raw.shape[1], long_side)
        if (th, tw) != raw.shape:
            raw = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_AREA)
        valid = np.isfinite(raw)
        if cfg.nodata is not None:
            valid &= ~np.isclose(raw, np.float32(cfg.nodata), rtol=0.0, atol=1e-4)
        elev = np.where(valid, raw * np.float32(cfg.scale) + np.float32(cfg.offset), np.float32(0.0)).astype(np.float32)
        mpp = float(cfg.mpp) if cfg.mpp is not None else 30.0
        ax, ay = 1.0, 1.0
        lat = cfg.lat

    # 1) Repair internal nodata DEM glitches so zero voids appear inside the terrain
    elev, valid = _repair_internal_nodata_holes(elev, valid)
    # 2) Trim arbitrary empty outer nodata margins baked into the source GeoTIFF
    elev, valid = _trim_outer_nodata(elev, valid)
    # 3) Apply user-chosen aspect ratio and floor/ocean expansion
    elev, valid, frame_scale = _apply_framing(elev, valid, long_side, aspect_ratio=aspect_ratio, padding=padding)
    mpp = mpp / max(frame_scale, 1e-6)
    e_pad, v_pad, core = _pad_shadow_margin(elev, valid)
    return DemGrid(
        elev=e_pad,
        valid=v_pad,
        core=core,
        mpp=mpp,
        ax=ax,
        ay=ay,
        lat=lat,
        source=f"file:{path.name}",
    )


def load_dem(
    cfg: DemConfig,
    long_side: int,
    aspect_ratio: str = "free",
    padding: float = 0.0,
) -> DemGrid:
    """Unified entry point to load Demo, Terrarium, or Local File DEM with optional framing."""
    if cfg.source == "demo":
        base = generate_demo_dem(long_side)
        if aspect_ratio == "free" and padding <= 1e-4:
            return base
        r0, r1, c0, c1 = base.core
        ev, val, sc = _apply_framing(base.elev[r0:r1, c0:c1], base.valid[r0:r1, c0:c1], long_side, aspect_ratio, padding)
        ep, vp, core = _pad_shadow_margin(ev, val)
        return DemGrid(ep, vp, core, base.mpp / max(sc, 1e-6), base.ax, base.ay, base.lat, base.source)
    if cfg.source == "terrarium":
        if cfg.bbox is None:
            raise ValueError("bbox é obrigatório para fonte Terrarium")
        base = load_terrarium_dem(cfg.bbox, long_side)
        if aspect_ratio == "free" and padding <= 1e-4:
            return base
        r0, r1, c0, c1 = base.core
        ev, val, sc = _apply_framing(base.elev[r0:r1, c0:c1], base.valid[r0:r1, c0:c1], long_side, aspect_ratio, padding)
        ep, vp, core = _pad_shadow_margin(ev, val)
        return DemGrid(ep, vp, core, base.mpp / max(sc, 1e-6), base.ax, base.ay, base.lat, base.source)
    return load_file_dem(cfg, long_side, aspect_ratio=aspect_ratio, padding=padding)


def load_overlay_rgb(path: str, target_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Load and resize an aligned map/image overlay to (H, W, 3) sRGB float32 + (H, W) alpha."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Imagem overlay não encontrada: {p}")
    th, tw = int(target_hw[0]), int(target_hw[1])
    with Image.open(p) as im:
        rgba = im.convert("RGBA")
        if rgba.size != (tw, th):
            rgba = rgba.resize((tw, th), Image.LANCZOS)
        arr = np.asarray(rgba, dtype=np.float32) / np.float32(255.0)
    return np.ascontiguousarray(arr[:, :, :3]), np.ascontiguousarray(arr[:, :, 3])
