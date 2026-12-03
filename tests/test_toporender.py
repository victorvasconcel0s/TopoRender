"""Automated verification suite for TopoRender 4.0."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from toporender.config import PRESETS, catalog_payload, parse_spec
from toporender.dem import generate_demo_dem, load_dem
from toporender.lighting import (
    compute_normals,
    solve_micro_ao,
    solve_sky_gtao,
    solve_sun_visibility,
)
from toporender.pipeline import RenderEngine
from toporender.server import _StudioHandler


def test_config_presets_and_validation():
    for pid in PRESETS:
        spec = parse_spec({"preset": pid})
        assert spec.preset == pid
        assert spec.terrain.smooth_px == 0.0  # native DEM sharpness preserved!
    with pytest.raises(ValueError):
        parse_spec({"dem": {"source": "terrarium", "bbox": [10, 10, -10, 20]}})


def test_flat_plane_lighting_invariants():
    z = np.full((64, 64), 10.0, dtype=np.float32)
    zT = np.ascontiguousarray(z.T)
    nrm = compute_normals(z, 1.0, 1.0, detail=1.0)
    assert np.allclose(nrm[:, :, 2], 1.0, atol=1e-5)
    vis = solve_sun_visibility(z, zT, 310.0, 24.0, sun_angle=3.5, slices=3)
    assert np.allclose(vis, 1.0, atol=1e-3)
    sky, _, _ = solve_sky_gtao(z, 1.0, 1.0, n_pairs=6, scale_div=1)
    assert np.allclose(sky, 1.0, atol=2e-2)
    mao = solve_micro_ao(z)
    assert np.allclose(mao, 1.0, atol=1e-5)


def test_cliff_casts_shadow_and_penumbra():
    z = np.zeros((128, 128), dtype=np.float32)
    z[:, :48] = 30.0  # tall western wall
    zT = np.ascontiguousarray(z.T)
    # Sun from West (270 deg) at 25 deg elevation casts shadow eastward onto x > 48
    vis = solve_sun_visibility(z, zT, 270.0, 25.0, sun_angle=4.0, slices=3)
    assert float(vis[64, 52]) < 0.05   # deep shadow right behind cliff
    assert float(vis[64, 120]) > 0.95  # fully sunlit far away
    assert float(vis[64, 20]) > 0.99   # top of plateau is sunlit


def test_pipeline_renders_and_caches(tmp_path: Path):
    eng = RenderEngine()
    out_png = tmp_path / "clay.png"
    spec = parse_spec({
        "preset": "clay_cycles",
        "clouds": {"type": "cumulus", "coverage": 0.25},
        "render": {"long_side": 256, "quality": "fast", "bit_depth": 16},
    })
    res1 = eng.render(spec, save_to=out_png)
    assert out_png.is_file()
    assert res1.width == 256
    assert not res1.cache_hits

    # Second render with different exposure hits dem + geometry + lighting!
    spec2 = parse_spec({
        "preset": "clay_cycles",
        "light": {"exposure": 0.25},
        "render": {"long_side": 256, "quality": "fast"},
    })
    res2 = eng.render(spec2, fmt="jpg")
    assert "dem" in res2.cache_hits
    assert "geometry" in res2.cache_hits
    assert "lighting" in res2.cache_hits
    assert res2.image_bytes and len(res2.image_bytes) > 1000


def test_local_png_dem_and_overlay(tmp_path: Path):
    # Write a 16-bit synthetic DEM + color overlay and render through pipeline
    demo = generate_demo_dem(128)
    r0, r1, c0, c1 = demo.core
    dem_arr = np.clip(demo.elev[r0:r1, c0:c1] * 10.0, 0, 65000).astype(np.uint16)
    dem_file = tmp_path / "local_dem.png"
    Image.fromarray(dem_arr).save(dem_file)

    ov_arr = np.full((64, 64, 3), [210, 120, 90], dtype=np.uint8)
    ov_file = tmp_path / "map_overlay.png"
    Image.fromarray(ov_arr, "RGB").save(ov_file)

    spec = parse_spec({
        "preset": "vintage_relief",
        "dem": {"source": "file", "path": str(dem_file), "scale": 0.1, "mpp": 50.0},
        "style": {"overlay_path": str(ov_file), "overlay_opacity": 0.9},
        "render": {"long_side": 128, "quality": "fast"},
    })
    res = RenderEngine().render(spec, fmt="png")
    assert res.image_bytes and res.image_bytes.startswith(b"\x89PNG")


def test_floor_modes_framing_and_cloud_targets(tmp_path: Path):
    eng = RenderEngine()
    # 16:9 framing + realistic PBR ocean + clouds on floor only
    spec_ocean = parse_spec({
        "preset": "continental_ocean",
        "floor": {"mode": "ocean", "aspect_ratio": "16:9", "padding": 0.08},
        "clouds": {"type": "cumulus", "target": "floor", "coverage": 0.35},
        "render": {"long_side": 256, "quality": "fast"},
    })
    r_oc = eng.render(spec_ocean, fmt="png")
    assert r_oc.width == 256
    assert abs((r_oc.width / r_oc.height) - (16.0 / 9.0)) < 0.05

    # Transparent floor produces valid RGBA PNG
    out_rgba = tmp_path / "cutout.png"
    spec_tr = parse_spec({
        "preset": "golden_sunset",
        "floor": {"mode": "transparent", "aspect_ratio": "1:1", "padding": 0.1},
        "render": {"long_side": 192, "quality": "fast"},
    })
    r_tr = eng.render(spec_tr, save_to=out_rgba)
    with Image.open(out_rgba) as im:
        assert im.mode == "RGBA"
        assert abs(im.width - im.height) <= 2


def test_studio_http_server_endpoints():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _StudioHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            assert b"TopoRender" in r.read()
        with urllib.request.urlopen(f"{base}/api/catalog") as r:
            cat = json.loads(r.read().decode("utf-8"))
            assert len(cat["presets"]) == len(PRESETS)
            assert len(cat["palettes"]) >= 10
        req = urllib.request.Request(
            f"{base}/api/preview",
            data=json.dumps({"preset": "clay_cycles", "render": {"long_side": 192, "quality": "fast"}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            assert r.status == 200
            assert r.headers.get("Content-Type") == "image/jpeg"
            assert float(r.headers.get("X-Render-Ms")) > 0
            body = r.read()
            assert body[:2] == b"\xff\xd8"
    finally:
        srv.shutdown()
        srv.server_close()
