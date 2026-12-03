"""Fast volumetric 2.5D cloud engine with terrain-projected 3D shadows (Numba LLVM).

Supports 5 physical cloud types:
- cumulus: convective billow clusters with sunlit tops & deep shadowed bases
- orographic: windward condensation hugging high mountain ridges
- valley_fog: low-lying mist pooling naturally in valleys and river basins
- stratus: soft layered cloud deck with gentle openings
- cirrus: high-altitude wind-sheared ice filaments

Plus interactive brush painting/erasing and 8-step Beer-Powder volumetric
lighting with height-accurate 3D shadow projection over the DEM!
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numba as nb
import numpy as np
import scipy.fft

from .config import CloudConfig
from .shade import auto_sun_tint_linear


# ---------------------------------------------------------------------------
# Fast Multi-Thread Spectral Noise & Volumetric Kernels
# ---------------------------------------------------------------------------

def _spectral_noise(
    shape: tuple[int, int],
    seed: int,
    beta: float = 2.6,
    anisotropy: float = 1.0,
    angle_deg: float = 0.0,
    knee_cycles: float = 3.0,
) -> np.ndarray:
    """Zero-mean, unit-variance anisotropic spectral noise (half-res above 512px)."""
    h, w = int(shape[0]), int(shape[1])
    use_half = min(h, w) > 512
    sh = (max(8, h // 2), max(8, w // 2)) if use_half else (h, w)
    sh_h, sh_w = sh

    rng = np.random.default_rng(int(seed))
    white = rng.standard_normal(sh).astype(np.float32)
    spec = scipy.fft.rfft2(white, workers=-1)
    fy = np.fft.fftfreq(sh_h)[:, None].astype(np.float32)
    fx = np.fft.rfftfreq(sh_w)[None, :].astype(np.float32)

    th = math.radians(float(angle_deg))
    ca, sa = np.float32(math.cos(th)), np.float32(math.sin(th))
    fu = ca * fx + sa * fy
    fv = -sa * fx + ca * fy
    a = np.float32(max(anisotropy, 1e-3))
    fm2 = (fu * a) ** 2 + fv ** 2
    fmin = np.float32(max(knee_cycles, 0.25) / float(max(sh_h, sh_w)))
    amp = (fm2 + fmin * fmin) ** np.float32(-beta * 0.25)
    amp[0, 0] = 0.0

    z = scipy.fft.irfft2(spec * amp, s=sh, workers=-1).astype(np.float32)
    z -= np.float32(z.mean())
    std = float(z.std())
    if std > 1e-6:
        z *= np.float32(1.0 / std)
    if use_half:
        z = cv2.resize(z, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(z, dtype=np.float32)


@nb.njit(cache=True, fastmath=True)
def _rasterize_brush_nb(h: int, w: int, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize normalized brush strokes [x, y, radius, strength] into (add, erase)."""
    add = np.zeros((h, w), np.float32)
    erase = np.ones((h, w), np.float32)
    short = float(min(h, w))
    wm1 = float(max(w - 1, 1))
    hm1 = float(max(h - 1, 1))
    k_exp = np.float32(-2.2)

    for k in range(pts.shape[0]):
        cx = pts[k, 0] * wm1
        cy = pts[k, 1] * hm1
        rr = max(1.5, pts[k, 2] * short)
        force = pts[k, 3]
        pad = int(math.ceil(rr * 2.6)) + 1
        x0 = max(0, int(math.floor(cx - pad)))
        x1 = min(w, int(math.ceil(cx + pad)) + 1)
        y0 = max(0, int(math.floor(cy - pad)))
        y1 = min(h, int(math.ceil(cy + pad)) + 1)
        inv_r2 = np.float32(1.0 / (rr * rr))
        cxf = np.float32(cx)
        cyf = np.float32(cy)
        ff = np.float32(force)

        for y in range(y0, y1):
            dy = np.float32(y) - cyf
            dy2 = dy * dy
            for x in range(x0, x1):
                dx = np.float32(x) - cxf
                q = (dx * dx + dy2) * inv_r2
                if q > np.float32(6.5):
                    continue
                inf = np.exp(q * k_exp)
                if force > 0.0:
                    val = inf * ff
                    if val > add[y, x]:
                        add[y, x] = val
                else:
                    fac = np.float32(1.0) + ff * np.float32(1.25) * inf
                    if fac < np.float32(0.0):
                        fac = np.float32(0.0)
                    erase[y, x] *= fac
    return add, erase


@nb.njit(parallel=True, cache=True, fastmath=True)
def _warp_curl_nb(src: np.ndarray, wx: np.ndarray, wy: np.ndarray, amp: np.float32) -> np.ndarray:
    h, w = src.shape
    out = np.empty((h, w), np.float32)
    hm1 = h - 1
    wm1 = w - 1
    one = np.float32(1.0)
    for y in nb.prange(h):
        for x in range(w):
            sy = np.float32(y) + wy[y, x] * amp
            sx = np.float32(x) + wx[y, x] * amp
            if sy < np.float32(0.0):
                sy = np.float32(0.0)
            elif sy > np.float32(hm1):
                sy = np.float32(hm1)
            if sx < np.float32(0.0):
                sx = np.float32(0.0)
            elif sx > np.float32(wm1):
                sx = np.float32(wm1)
            y0 = int(sy)
            x0 = int(sx)
            y1 = y0 + 1 if y0 < hm1 else hm1
            x1 = x0 + 1 if x0 < wm1 else wm1
            fy = sy - np.float32(y0)
            fx = sx - np.float32(x0)
            out[y, x] = ((src[y0, x0] * (one - fx) + src[y0, x1] * fx) * (one - fy)
                         + (src[y1, x0] * (one - fx) + src[y1, x1] * fx) * fy)
    return out


@nb.njit(parallel=True, cache=True, fastmath=True)
def _composite_clouds_volumetric_nb(
    hdr: np.ndarray,
    density: np.ndarray,
    elev: np.ndarray,
    z_cloud_m: np.float32,
    mpp: np.float32,
    lx: np.float32,
    ly: np.float32,
    inv_tan_el: np.float32,
    sun_r: np.float32,
    sun_g: np.float32,
    sun_b: np.float32,
    opacity: np.float32,
    shadow_str: np.float32,
    opt_depth: np.float32,
    max_shift_px: np.float32,
    is_fog: bool,
) -> np.ndarray:
    """Fused 3D relief shadow projection + 8-step Beer-Powder volumetric cloud raymarch!"""
    h, w, _ = hdr.shape
    out = np.empty((h, w, 3), np.float32)
    one = np.float32(1.0)
    zero = np.float32(0.0)
    hm1 = np.float32(h - 1)
    wm1 = np.float32(w - 1)

    # March direction toward sun in pixel coordinates (x=east, y=south=-north)
    # Light comes FROM (lx, ly) -> step toward sun is (+lx, -ly)
    step_scale = np.float32(max(min(h, w) * 0.0038, 1.5))
    sx_step = lx * step_scale
    sy_step = -ly * step_scale
    # Shadow offset vector: a cloud above (x_c, y_c) casts shadow at (x_c - dx, y_c - dy)
    # so pixel (x, y) samples cloud density at (x + lx*dist, y - ly*dist)
    inv_mpp = np.float32(1.0 / max(float(mpp), 1.0))

    # Cool sky ambient inside cloud undersides
    amb_r = np.float32(0.32)
    amb_g = np.float32(0.39)
    amb_b = np.float32(0.50)

    for y in nb.prange(h):
        yf = np.float32(y)
        for x in range(w):
            xf = np.float32(x)
            tr = hdr[y, x, 0]
            tg = hdr[y, x, 1]
            tb = hdr[y, x, 2]

            # 1) Height-accurate 3D cast shadow on terrain relief
            if shadow_str > zero and not is_fog:
                dz_m = z_cloud_m - elev[y, x]
                if dz_m > np.float32(10.0):
                    dist_px = dz_m * inv_mpp * inv_tan_el
                    if dist_px > max_shift_px:
                        dist_px = max_shift_px
                    qx = xf + lx * dist_px
                    qy = yf - ly * dist_px
                    if qx >= zero and qx <= wm1 and qy >= zero and qy <= hm1:
                        x0 = int(qx)
                        y0 = int(qy)
                        x1 = x0 + 1 if x0 + 1 < w else w - 1
                        y1 = y0 + 1 if y0 + 1 < h else h - 1
                        fx = qx - np.float32(x0)
                        fy = qy - np.float32(y0)
                        d_sh = ((density[y0, x0] * (one - fx) + density[y0, x1] * fx) * (one - fy)
                                + (density[y1, x0] * (one - fx) + density[y1, x1] * fx) * fy)
                        if d_sh > np.float32(1e-4):
                            sh = one - min(np.float32(0.72), d_sh * shadow_str * opacity * np.float32(0.95))
                            # Slight cool blue shift inside cloud shadow
                            tr *= sh * np.float32(0.96) + np.float32(0.04) * sh
                            tg *= sh
                            tb *= min(one, sh * np.float32(1.06))

            # 2) Volumetric cloud self-shadowing (8-step Beer-Powder raymarch)
            d0 = density[y, x]
            a_cov = d0 * opacity
            if a_cov > np.float32(1e-4):
                acc_tau = zero
                for st in range(1, 9):
                    t_s = np.float32(st)
                    # Exponential step spacing captures both crisp rims and thick cores
                    dist = t_s * (np.float32(0.65) + np.float32(0.18) * t_s)
                    px = xf + sx_step * dist
                    py = yf + sy_step * dist
                    if px < zero:
                        px = zero
                    elif px > wm1:
                        px = wm1
                    if py < zero:
                        py = zero
                    elif py > hm1:
                        py = hm1
                    x0 = int(px)
                    y0 = int(py)
                    acc_tau += density[y0, x0]
                tau = acc_tau * opt_depth * np.float32(0.125)
                # Beer-Lambert transmittance + multi-scattering dual-octave + Powder edge silver lining
                beer = np.float32(0.68) * np.exp(-tau) + np.float32(0.32) * np.exp(-tau * np.float32(0.24))
                powder = one - np.float32(0.38) * np.exp(-d0 * opt_depth * np.float32(0.6))
                lit = beer * (np.float32(0.64) + np.float32(0.36) * powder)

                # Luminous photographic sunlit clouds calibrated for Blender AgX exposure
                cr = sun_r * lit * np.float32(2.35) + amb_r * (np.float32(0.75) + np.float32(0.55) * (one - d0))
                cg = sun_g * lit * np.float32(2.35) + amb_g * (np.float32(0.75) + np.float32(0.55) * (one - d0))
                cb = sun_b * lit * np.float32(2.35) + amb_b * (np.float32(0.75) + np.float32(0.55) * (one - d0))

                ia = one - a_cov
                tr = tr * ia + cr * a_cov
                tg = tg * ia + cg * a_cov
                tb = tb * ia + cb * a_cov

            out[y, x, 0] = tr
            out[y, x, 1] = tg
            out[y, x, 2] = tb
    return out


# ---------------------------------------------------------------------------
# Cloud Density Field Builder
# ---------------------------------------------------------------------------

def _build_cloud_density(
    shape: tuple[int, int],
    elev_core: np.ndarray,
    cfg: CloudConfig,
    land_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    h, w = shape
    ctype = cfg.type
    has_paint = bool(cfg.paint)
    if ctype == "none" and not has_paint:
        return np.zeros((h, w), dtype=np.float32)

    freq = max(1.0, cfg.scale / 8.0)
    seed = cfg.seed
    wind = cfg.wind_deg

    # Base multi-scale cloud noise + organic curl distortion
    base = _spectral_noise((h, w), seed, beta=3.2, knee_cycles=freq)
    detail = _spectral_noise((h, w), seed + 17, beta=2.4, knee_cycles=freq * 2.6)
    wx = _spectral_noise((h, w), seed + 31, beta=3.2, knee_cycles=max(1.5, freq * 0.7))
    wy = _spectral_noise((h, w), seed + 47, beta=3.2, knee_cycles=max(1.5, freq * 0.7))
    warp_amp = np.float32(min(h, w) * 0.016)

    if ctype == "cirrus":
        field = _spectral_noise((h, w), seed, beta=2.4, anisotropy=4.5, angle_deg=wind, knee_cycles=freq * 1.3)
        field = field * np.float32(0.72) + detail * np.float32(0.28)
        field = _warp_curl_nb(field, wx, wy, warp_amp * np.float32(1.4))
    elif ctype == "stratus":
        field = base * np.float32(0.78) + detail * np.float32(0.22)
        field = _warp_curl_nb(field, wx, wy, warp_amp * np.float32(0.6))
    elif ctype == "valley_fog":
        step = max(1, max(h, w) // 256)
        e_s = elev_core[::step, ::step]
        if land_mask is not None and land_mask[::step, ::step].any():
            e_s = e_s[land_mask[::step, ::step]]
        p10, p85 = np.percentile(e_s, [10.0, 85.0])
        span = max(float(p85 - p10), 1.0)
        lowness = np.clip(1.0 - (elev_core - np.float32(p10)) / np.float32(span * 0.65), 0.0, 1.0)
        field = (lowness * lowness) * (np.float32(0.72) + np.float32(0.28) * np.clip(base * np.float32(0.45) + np.float32(0.55), 0.0, 1.0))
        field = (field - np.float32(0.5)) * np.float32(2.6)
    elif ctype == "orographic":
        step = max(1, max(h, w) // 256)
        e_s = elev_core[::step, ::step]
        if land_mask is not None and land_mask[::step, ::step].any():
            e_s = e_s[land_mask[::step, ::step]]
        p30, p92 = np.percentile(e_s, [30.0, 92.0])
        span = max(float(p92 - p30), 1.0)
        highness = np.clip((elev_core - np.float32(p30)) / np.float32(span), 0.0, 1.0)
        wr = math.radians(wind)
        wx_dir, wy_dir = np.float32(math.sin(wr)), np.float32(-math.cos(wr))
        gx = cv2.Sobel(elev_core, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(elev_core, cv2.CV_32F, 0, 1, ksize=3)
        slope_mag = np.hypot(gx, gy) + np.float32(1e-4)
        windward = np.clip((gx * wx_dir + gy * wy_dir) / slope_mag, 0.0, 1.0)
        topo_bias = highness * np.float32(0.85) + windward * highness * np.float32(0.45)
        field = _warp_curl_nb(base * np.float32(0.65) + detail * np.float32(0.35), wx, wy, warp_amp)
        field = field * np.float32(0.75) + (topo_bias - np.float32(0.45)) * np.float32(2.2)
    else:  # cumulus (or brush-only)
        field = _warp_curl_nb(base * np.float32(0.68) + detail * np.float32(0.32), wx, wy, warp_amp)

    # Convert noise field -> smooth cloud density [0, 1] matching requested coverage
    if ctype == "none" or cfg.coverage <= 1e-4:
        density = np.zeros((h, w), dtype=np.float32)
    else:
        step = max(1, max(h, w) // 256)
        q = float(np.percentile(field[::step, ::step], (1.0 - cfg.coverage) * 100.0))
        softness = 0.78 if ctype in ("stratus", "valley_fog") else (0.50 if ctype == "cirrus" else 0.42)
        t = np.clip((field - np.float32(q)) / np.float32(softness), 0.0, 1.0)
        density = (t * t * (np.float32(3.0) - np.float32(2.0) * t)).astype(np.float32)

        # Target region masking: terrain only | floor/ocean only | both (with soft feathered transition!)
        if land_mask is not None and cfg.target in ("terrain", "floor"):
            raw_m = (land_mask if cfg.target == "terrain" else ~land_mask).astype(np.float32)
            feather_r = max(3, int(round(min(h, w) * 0.015)))
            ksize = feather_r * 2 + 1
            soft_m = cv2.GaussianBlur(raw_m, (ksize, ksize), feather_r * 0.5, borderType=cv2.BORDER_REPLICATE)
            density = (density * soft_m).astype(np.float32)

    # Apply interactive volumetric brush strokes (user can paint anywhere on terrain OR floor!)
    if has_paint:
        pts = np.asarray(cfg.paint, dtype=np.float64).reshape(-1, 4)
        add_m, erase_m = _rasterize_brush_nb(h, w, pts)
        billow = np.clip(np.float32(0.55) + np.float32(0.45) * (base * np.float32(0.55) + detail * np.float32(0.45)), 0.15, 1.0)
        painted = np.clip(add_m * billow * np.float32(1.35), 0.0, 1.0)
        density = np.clip(np.maximum(density, painted) * erase_m, 0.0, 1.0).astype(np.float32)

    return np.ascontiguousarray(density, dtype=np.float32)


def apply_clouds(
    hdr_rgb: np.ndarray,
    elev_core: np.ndarray,
    mpp: float,
    cfg: CloudConfig,
    sun_azimuth: float,
    sun_elevation: float,
    land_mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Composite volumetric 2.5D clouds + 3D relief shadows over linear HDR RGB.

    Returns (hdr_out, cloud_alpha_or_None) so transparent PNG mode preserves cloud opacity.
    """
    if cfg.type == "none" and not cfg.paint:
        return hdr_rgb, None

    density = _build_cloud_density(elev_core.shape, elev_core, cfg, land_mask=land_mask)
    if float(density.max()) < 1e-4:
        return hdr_rgb, None

    az = math.radians(sun_azimuth)
    el = math.radians(max(4.0, min(86.0, sun_elevation)))
    lx = math.sin(az)
    ly = math.cos(az)
    inv_tan_el = 1.0 / max(math.tan(el), 0.08)

    sr, sg, sb = auto_sun_tint_linear(sun_elevation)
    step = max(1, max(elev_core.shape) // 256)
    e_s = elev_core[::step, ::step]
    if land_mask is not None and land_mask[::step, ::step].any():
        e_s = e_s[land_mask[::step, ::step]]
    z_base = float(np.percentile(e_s, 75.0)) if e_s.size else 0.0
    # Height of cloud layer above sea/floor level controls 3D shadow parallax across BOTH terrain & floor!
    z_cloud_m = max(z_base * 0.35, 0.0) + float(cfg.height_m)
    max_shift_px = float(min(elev_core.shape)) * 0.24

    out = _composite_clouds_volumetric_nb(
        np.ascontiguousarray(hdr_rgb, np.float32),
        density,
        np.ascontiguousarray(elev_core, np.float32),
        np.float32(z_cloud_m),
        np.float32(mpp),
        np.float32(lx),
        np.float32(ly),
        np.float32(inv_tan_el),
        np.float32(sr),
        np.float32(sg),
        np.float32(sb),
        np.float32(cfg.opacity),
        np.float32(cfg.shadow),
        np.float32(cfg.optical_depth),
        np.float32(max_shift_px),
        cfg.type == "valley_fog",
    )
    return out, (density * np.float32(cfg.opacity))
