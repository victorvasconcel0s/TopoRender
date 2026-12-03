"""Strictly-typed configuration, presets, palettes, and featured locations."""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import VERSION

APP_HOME = Path(os.environ.get("TOPORENDER_HOME") or (Path.home() / ".toporender"))

LONG_SIDE_MIN = 128
LONG_SIDE_MAX = 8192

ASPECT_RATIOS: Dict[str, Optional[float]] = {
    "free": None,
    "16:9": 16.0 / 9.0,
    "1:1": 1.0,
    "4:5": 4.0 / 5.0,
    "3:2": 3.0 / 2.0,
    "9:16": 9.0 / 16.0,
}

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{6})$")


def parse_hex_rgb(color: str) -> Tuple[float, float, float]:
    """Parse '#rrggbb' to sRGB floats in [0, 1]."""
    m = _HEX_RE.match(str(color).strip())
    if not m:
        raise ValueError(f"Cor hexadecimal inválida: {color!r}")
    hx = m.group(1)
    return (
        int(hx[0:2], 16) / 255.0,
        int(hx[2:4], 16) / 255.0,
        int(hx[4:6], 16) / 255.0,
    )


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def hash_payload(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=12).hexdigest()


# ---------------------------------------------------------------------------
# Frozen Configuration Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DemConfig:
    source: str = "demo"               # demo | terrarium | file
    path: Optional[str] = None
    bbox: Optional[Tuple[float, float, float, float]] = None  # (west, south, east, north)
    mpp: Optional[float] = None
    scale: float = 1.0
    offset: float = 0.0
    lat: float = -22.5
    nodata: Optional[float] = None


@dataclass(frozen=True)
class TerrainConfig:
    relief: float = 0.11               # vertical relief ratio relative to map long side
    max_exaggeration: float = 35.0     # cap on physical vertical exaggeration
    detail: float = 1.15               # 1.0 = 100% native DEM crispness; >1.0 micro-enhance
    smooth_px: float = 0.0             # 0.0 = zero blurring of DEM detail!
    clamp_sea: bool = True
    coast_lift: float = 0.03           # subtle physical plinth step for coastline shadow on floor


@dataclass(frozen=True)
class FloorConfig:
    mode: str = "solid"                # solid | ocean | transparent
    color: str = "#ECEAE4"             # customizable floor/background color (solid mode)
    aspect_ratio: str = "free"         # free | 16:9 | 1:1 | 4:5 | 3:2 | 9:16
    padding: float = 0.0               # 0.0..1.20 expandable floor/ocean margin around terrain
    sea_level_m: float = 0.0           # elevation threshold (meters) for sea/water on any DEM
    ocean_deep: str = "#072038"        # deep abyssal ocean color (ocean mode)
    ocean_shallow: str = "#1C6E8C"     # coastal shelf turquoise (ocean mode)
    wave_strength: float = 0.55        # ocean swell & capillary wave relief (0..1)
    wave_scale: float = 1.0            # wave spatial frequency multiplier (0.3..3.0)
    sun_glint: float = 1.15            # GGX specular sun sparkle intensity (0..2.5)
    sky_reflect: float = 0.85          # Schlick Fresnel sky reflection intensity (0..1.8)
    coast_foam: float = 0.45           # subtle shoreline foam & shallow glow (0..1)


@dataclass(frozen=True)
class LightConfig:
    azimuth: float = 310.0             # degrees clockwise from North (where light comes FROM)
    elevation: float = 24.0            # degrees above horizon (3..88)
    cast_shadows: bool = True          # toggle ray-traced cast shadows on/off
    shadow_strength: float = 1.0       # cast shadow darkness (0.0..1.4)
    shadow_blur: float = 0.0           # extra shadow edge softening in px (0.0..12.0)
    shadow_lift: float = 0.0           # lift deep shadowed areas softly (0.0..0.60)
    sun_angle: float = 3.5             # angular diameter of sun disc (0.2..60 degrees)
    sun_intensity: float = 2.6         # direct sun strength
    sky_intensity: float = 0.58        # analytic GTAO hemisphere sky strength
    bounce_intensity: float = 0.85     # occluder-guided multi-bounce GI strength
    ambient_occlusion: float = 0.78    # micro-crevice & valley AO depth (0..1.5)
    sun_color_auto: bool = False       # Kasten-Young physical solar color by elevation
    sun_tint: str = "#FFFBF4"          # neutral-warm studio sunlight
    sky_tint: str = "#E4ECFA"          # subtle cool sky fill
    alpenglow: float = 0.0             # warm high-peak glow (0..1)
    roughness: float = 0.90            # Oren-Nayar surface roughness (0.0..1.0)
    exposure: float = 0.0              # EV stops (-2.5..+2.5)


@dataclass(frozen=True)
class StyleConfig:
    palette: str = "clay_cycles"
    overlay_path: Optional[str] = None
    overlay_opacity: float = 0.92      # 0..1 when draping a map/image over DEM
    overlay_saturation: float = 1.0
    water_enabled: bool = False        # treat elev <= 0 inside DEM as floor/ocean
    water_color: Optional[str] = None  # optional override for solid water
    water_depth: float = 0.45          # coastal bathymetric darkening (0..1)
    snow: float = 0.0                  # alpine snow coverage (0..1)
    aerial_depth: float = 0.06         # subtle Rayleigh atmospheric depth (0..1)
    tonemap: str = "agx"               # agx | aces | linear


@dataclass(frozen=True)
class CloudConfig:
    type: str = "none"                 # none | cumulus | stratus | cirrus | valley_fog | orographic
    target: str = "both"               # both | terrain | floor
    coverage: float = 0.30
    opacity: float = 0.78
    shadow: float = 0.55
    scale: float = 32.0
    height_m: float = 900.0
    wind_deg: float = 290.0
    optical_depth: float = 10.0
    seed: int = 12
    paint: Tuple[Tuple[float, float, float, float], ...] = ()  # normalized (x, y, radius, strength)


@dataclass(frozen=True)
class RenderConfig:
    long_side: int = 1024
    quality: str = "high"              # fast | high | ultra
    bit_depth: int = 8                 # 8 | 16
    dpi: int = 300
    output: str = "render.png"


@dataclass(frozen=True)
class RenderSpec:
    preset: str = "clay_cycles"
    dem: DemConfig = field(default_factory=DemConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)
    floor: FloorConfig = field(default_factory=FloorConfig)
    light: LightConfig = field(default_factory=LightConfig)
    style: StyleConfig = field(default_factory=StyleConfig)
    clouds: CloudConfig = field(default_factory=CloudConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Curated Palettes (Fine-Art Cycles & Cartographic Styles)
# ---------------------------------------------------------------------------

PALETTES: Dict[str, List[str]] = {
    "clay_cycles":         ["#D8D8D6", "#DFDFDD", "#E6E6E4", "#DCDCD9"],
    "plaster_warm":        ["#E7E2D8", "#EDE8DF", "#F2EEE6", "#E2DCD0"],
    "obsidian_slate":      ["#24272D", "#363B43", "#4F5661", "#788290", "#B4BCC7"],
    "sunset_gold":         ["#4B5B4A", "#8B7D5A", "#C98D5B", "#DC9A66", "#E6BA8A", "#F0DAC0"],
    "twilight_indigo":     ["#27384C", "#3D556E", "#657B91", "#92A3B5", "#C7D2DE", "#E2E9F0"],
    "continental_atlas":   ["#466B44", "#718C52", "#B3AE73", "#C99F6E", "#A3785A", "#867770", "#D6D8DC"],
    "vintage_atlas":       ["#E8DEC6", "#D9C39A", "#C49E72", "#9D6E52", "#6A4A3C", "#DFD3BA"],
    "geological_scotland": ["#E6DEC8", "#B5A68C", "#C98D5B", "#B84932", "#7A2E38", "#3D664D", "#E8DFC8"],
    "alpine_natural":      ["#5E7852", "#889A63", "#C2B98A", "#B89A78", "#8B7D72", "#C9CDD1"],
    "imhof_swiss":         ["#9AB3A2", "#B9C9A5", "#DBD8AA", "#ECDFB5", "#F2E6CB", "#D6BD9C"],
    "desert_canyon":       ["#7A3522", "#AD4F2E", "#D17843", "#E2A76B", "#EDD0A1", "#DFC294"],
    "emerald_tropical":    ["#1B3E2B", "#2C5E3C", "#48804C", "#78A35E", "#B2BE7C", "#DCD0A4"],
    "nordic_fjord":        ["#2C404A", "#496366", "#748A7F", "#A6B0A3", "#CFD4D0", "#BDC6C8"],
    "volcanic_basalt":     ["#1D1B1C", "#3A2F2C", "#623F33", "#925236", "#C47545", "#E5B47D"],
    "hypsometric_classic": ["#6E9660", "#B9C67E", "#E8DC9D", "#D6AE75", "#AD825E", "#8A6D5E", "#C6A282"],
}

PALETTE_WATER: Dict[str, str] = {
    "clay_cycles":         "#CFD1D2",
    "plaster_warm":        "#DCD8CE",
    "obsidian_slate":      "#171B22",
    "sunset_gold":         "#2B445C",
    "twilight_indigo":     "#152336",
    "continental_atlas":   "#1A5276",
    "vintage_atlas":       "#C4D1D4",
    "geological_scotland": "#ECE7DA",
    "alpine_natural":      "#4B7D9B",
    "imhof_swiss":         "#B9D0DB",
    "desert_canyon":       "#5D8A99",
    "emerald_tropical":    "#1F5261",
    "nordic_fjord":        "#26475C",
    "volcanic_basalt":     "#262D34",
    "hypsometric_classic": "#8FB8CC",
}


# ---------------------------------------------------------------------------
# Cycles-Inspired Presets (10 Curated Studio Looks)
# ---------------------------------------------------------------------------

PRESETS: Dict[str, Dict[str, Any]] = {
    "clay_cycles": {
        "name": "Clay Cycles",
        "desc": "Escultura monocromática estilo Blender Cycles com micro-relevo ultra nítido",
        "swatches": ["#E6E6E4", "#C8C8C6", "#8E8E8C", "#545452"],
        "terrain": {"relief": 0.11, "detail": 1.15, "smooth_px": 0.0, "coast_lift": 0.03},
        "floor": {"mode": "solid", "color": "#ECEAE6"},
        "light": {
            "azimuth": 310.0, "elevation": 24.0, "sun_angle": 3.5,
            "sun_intensity": 2.6, "sky_intensity": 0.58, "bounce_intensity": 0.85,
            "ambient_occlusion": 0.78, "sun_color_auto": False, "alpenglow": 0.0,
            "sun_tint": "#FFFBF4", "sky_tint": "#E4ECFA", "roughness": 0.90, "exposure": 0.0,
        },
        "style": {
            "palette": "clay_cycles", "water_enabled": False,
            "snow": 0.0, "aerial_depth": 0.06, "tonemap": "agx",
        },
    },
    "continental_ocean": {
        "name": "Mar Realista PBR",
        "desc": "Relevo continental sobre oceano realista com ondas, reflexo Fresnel e brilho solar",
        "swatches": ["#072038", "#1C6E8C", "#718C52", "#D6D8DC"],
        "terrain": {"relief": 0.12, "detail": 1.20, "smooth_px": 0.0, "coast_lift": 0.02},
        "floor": {
            "mode": "ocean", "color": "#0A2A43",
            "ocean_deep": "#061D33", "ocean_shallow": "#1B7290",
            "wave_strength": 0.58, "wave_scale": 1.0,
            "sun_glint": 1.35, "sky_reflect": 0.90, "coast_foam": 0.50,
        },
        "light": {
            "azimuth": 302.0, "elevation": 22.0, "sun_angle": 3.2,
            "sun_intensity": 2.9, "sky_intensity": 0.58, "bounce_intensity": 0.82,
            "ambient_occlusion": 0.76, "sun_color_auto": True, "alpenglow": 0.08,
            "sun_tint": "#FFF0D8", "sky_tint": "#C9E0FA", "roughness": 0.86, "exposure": 0.05,
        },
        "style": {
            "palette": "continental_atlas", "water_enabled": True,
            "water_depth": 0.70, "snow": 0.28, "aerial_depth": 0.18, "tonemap": "agx",
        },
    },
    "golden_sunset": {
        "name": "Pôr do Sol (Sunset)",
        "desc": "Sol rasante 10° dourado-âmbar, sombras longas frias e alpenglow nas cristas",
        "swatches": ["#2E3E5C", "#8B7D5A", "#DC9A66", "#FFBA6B"],
        "terrain": {"relief": 0.12, "detail": 1.15, "smooth_px": 0.0, "coast_lift": 0.02},
        "floor": {
            "mode": "ocean", "color": "#1D283A",
            "ocean_deep": "#0B1B2E", "ocean_shallow": "#24546E",
            "wave_strength": 0.62, "wave_scale": 1.1,
            "sun_glint": 1.85, "sky_reflect": 1.05, "coast_foam": 0.35,
        },
        "light": {
            "azimuth": 278.0, "elevation": 10.0, "sun_angle": 2.8,
            "sun_intensity": 3.5, "sky_intensity": 0.46, "bounce_intensity": 0.95,
            "ambient_occlusion": 0.82, "sun_color_auto": True, "alpenglow": 0.45,
            "sun_tint": "#FFAE5C", "sky_tint": "#8FB2EA", "roughness": 0.88, "exposure": 0.10,
        },
        "style": {
            "palette": "sunset_gold", "water_enabled": True,
            "water_depth": 0.65, "snow": 0.25, "aerial_depth": 0.28, "tonemap": "agx",
        },
    },
    "blue_hour": {
        "name": "Hora Azul",
        "desc": "Crepúsculo atmosférico azul-índigo com sombras profundas e picos iluminados",
        "swatches": ["#121E30", "#27384C", "#657B91", "#D8E4F2"],
        "terrain": {"relief": 0.13, "detail": 1.20, "smooth_px": 0.0, "coast_lift": 0.03},
        "floor": {
            "mode": "ocean", "color": "#111A28",
            "ocean_deep": "#06111F", "ocean_shallow": "#183B54",
            "wave_strength": 0.50, "wave_scale": 1.0,
            "sun_glint": 1.25, "sky_reflect": 1.10, "coast_foam": 0.25,
        },
        "light": {
            "azimuth": 292.0, "elevation": 12.0, "sun_angle": 4.0,
            "sun_intensity": 2.9, "sky_intensity": 0.62, "bounce_intensity": 0.72,
            "ambient_occlusion": 0.86, "sun_color_auto": False, "alpenglow": 0.22,
            "sun_tint": "#FFD4B2", "sky_tint": "#7AA6E8", "roughness": 0.85, "exposure": 0.05,
        },
        "style": {
            "palette": "twilight_indigo", "water_enabled": True,
            "water_depth": 0.60, "snow": 0.35, "aerial_depth": 0.32, "tonemap": "agx",
        },
    },
    "plaster_museum": {
        "name": "Gesso Museu",
        "desc": "Relevo em gesso quente de galeria sobre base limpa com sombras suaves",
        "swatches": ["#F2EEE6", "#DFD8CA", "#A89F90", "#6B6358"],
        "terrain": {"relief": 0.12, "detail": 1.10, "smooth_px": 0.0, "coast_lift": 0.04},
        "floor": {"mode": "solid", "color": "#F4F0E8"},
        "light": {
            "azimuth": 302.0, "elevation": 19.0, "sun_angle": 5.0,
            "sun_intensity": 2.8, "sky_intensity": 0.54, "bounce_intensity": 0.95,
            "ambient_occlusion": 0.82, "sun_color_auto": False, "alpenglow": 0.0,
            "sun_tint": "#FFF2DC", "sky_tint": "#D8E4F8", "roughness": 0.92, "exposure": 0.05,
        },
        "style": {
            "palette": "plaster_warm", "water_enabled": False,
            "water_depth": 0.25, "snow": 0.0, "aerial_depth": 0.08, "tonemap": "agx",
        },
    },
    "vintage_relief": {
        "name": "Mapa Histórico 3D",
        "desc": "Estética de mapa geológico vintage sobre papel (ideal com imagem overlay)",
        "swatches": ["#E8DEC6", "#C98D5B", "#B84932", "#3D664D"],
        "terrain": {"relief": 0.13, "detail": 1.20, "smooth_px": 0.0, "coast_lift": 0.04},
        "floor": {"mode": "solid", "color": "#EFE9DC"},
        "light": {
            "azimuth": 308.0, "elevation": 21.0, "sun_angle": 3.0,
            "sun_intensity": 2.9, "sky_intensity": 0.50, "bounce_intensity": 0.80,
            "ambient_occlusion": 0.88, "sun_color_auto": False, "alpenglow": 0.0,
            "sun_tint": "#FFF4E0", "sky_tint": "#D6E2F5", "roughness": 0.86, "exposure": 0.05,
        },
        "style": {
            "palette": "geological_scotland", "water_enabled": False,
            "water_depth": 0.15, "snow": 0.0, "aerial_depth": 0.05, "tonemap": "agx",
        },
    },
    "alpine_real": {
        "name": "Alpino Realista",
        "desc": "Montanhas fotorealistas com neve nos cumes, luz dourada e perspectiva aérea",
        "swatches": ["#5E7852", "#C2B98A", "#EDF2F7", "#4B7D9B"],
        "terrain": {"relief": 0.11, "detail": 1.15, "smooth_px": 0.0, "coast_lift": 0.02},
        "floor": {"mode": "ocean", "color": "#2E546B", "ocean_deep": "#0A2A45", "ocean_shallow": "#267896"},
        "light": {
            "azimuth": 298.0, "elevation": 18.0, "sun_angle": 3.2,
            "sun_intensity": 2.9, "sky_intensity": 0.56, "bounce_intensity": 0.82,
            "ambient_occlusion": 0.74, "sun_color_auto": True, "alpenglow": 0.12,
            "sun_tint": "#FFEBD2", "sky_tint": "#C9DDF8", "roughness": 0.85, "exposure": 0.0,
        },
        "style": {
            "palette": "alpine_natural", "water_enabled": True,
            "water_depth": 0.65, "snow": 0.42, "aerial_depth": 0.22, "tonemap": "agx",
        },
    },
    "emerald_tropical": {
        "name": "Esmeralda Tropical",
        "desc": "Florestas tropicais densas, bacias verdes e oceano turquesa realista",
        "swatches": ["#1B3E2B", "#48804C", "#B2BE7C", "#1C7A8C"],
        "terrain": {"relief": 0.11, "detail": 1.18, "smooth_px": 0.0, "coast_lift": 0.02},
        "floor": {
            "mode": "ocean", "color": "#144757",
            "ocean_deep": "#062638", "ocean_shallow": "#1A8296",
            "wave_strength": 0.55, "wave_scale": 1.0,
            "sun_glint": 1.30, "sky_reflect": 0.88, "coast_foam": 0.55,
        },
        "light": {
            "azimuth": 308.0, "elevation": 26.0, "sun_angle": 3.8,
            "sun_intensity": 2.8, "sky_intensity": 0.60, "bounce_intensity": 0.85,
            "ambient_occlusion": 0.76, "sun_color_auto": False, "alpenglow": 0.0,
            "sun_tint": "#FFF6E5", "sky_tint": "#CCE4FA", "roughness": 0.88, "exposure": 0.05,
        },
        "style": {
            "palette": "emerald_tropical", "water_enabled": True,
            "water_depth": 0.72, "snow": 0.08, "aerial_depth": 0.20, "tonemap": "agx",
        },
    },
    "desert_canyon": {
        "name": "Cânion Dourado",
        "desc": "Arenito esculpido com sol rasante de fim de tarde e sombras profundas",
        "swatches": ["#7A3522", "#D17843", "#E2A76B", "#EDD0A1"],
        "terrain": {"relief": 0.12, "detail": 1.25, "smooth_px": 0.0, "coast_lift": 0.03},
        "floor": {"mode": "solid", "color": "#E8DCC8"},
        "light": {
            "azimuth": 286.0, "elevation": 15.0, "sun_angle": 2.8,
            "sun_intensity": 3.1, "sky_intensity": 0.48, "bounce_intensity": 0.92,
            "ambient_occlusion": 0.80, "sun_color_auto": True, "alpenglow": 0.15,
            "sun_tint": "#FFE3BC", "sky_tint": "#C8DAF5", "roughness": 0.88, "exposure": 0.0,
        },
        "style": {
            "palette": "desert_canyon", "water_enabled": False,
            "water_depth": 0.50, "snow": 0.0, "aerial_depth": 0.18, "tonemap": "agx",
        },
    },
    "obsidian_studio": {
        "name": "Obsidiana Studio",
        "desc": "Escultura escura dramática sobre base grafite com iluminação rasante",
        "swatches": ["#14171D", "#363B43", "#788290", "#D5DCE6"],
        "terrain": {"relief": 0.13, "detail": 1.20, "smooth_px": 0.0, "coast_lift": 0.04},
        "floor": {"mode": "solid", "color": "#14171D"},
        "light": {
            "azimuth": 315.0, "elevation": 17.0, "sun_angle": 2.5,
            "sun_intensity": 3.4, "sky_intensity": 0.42, "bounce_intensity": 0.70,
            "ambient_occlusion": 0.90, "sun_color_auto": False, "alpenglow": 0.0,
            "sun_tint": "#FFF6EA", "sky_tint": "#B8CCE8", "roughness": 0.72, "exposure": 0.15,
        },
        "style": {
            "palette": "obsidian_slate", "water_enabled": False,
            "water_depth": 0.55, "snow": 0.0, "aerial_depth": 0.10, "tonemap": "aces",
        },
    },
}


# ---------------------------------------------------------------------------
# Featured Real-World Places (Terrarium Elevation Tiles)
# ---------------------------------------------------------------------------

PLACES: List[Dict[str, Any]] = [
    {"id": "serra_do_mar", "name": "Serra do Mar", "tag": "RJ/SP · Brasil", "bbox": [-44.90, -22.50, -44.50, -22.20]},
    {"id": "rio_de_janeiro", "name": "Rio de Janeiro", "tag": "Maciços costeiros · RJ", "bbox": [-43.75, -23.08, -43.05, -22.72]},
    {"id": "chapada_diamantina", "name": "Chapada Diamantina", "tag": "Platôs e cânions · BA", "bbox": [-41.65, -12.95, -41.15, -12.45]},
    {"id": "aparados_da_serra", "name": "Aparados da Serra", "tag": "Cânions · RS/SC", "bbox": [-50.25, -29.25, -49.85, -28.95]},
    {"id": "grand_canyon", "name": "Grand Canyon", "tag": "Arizona · EUA", "bbox": [-112.35, 35.98, -111.85, 36.32]},
    {"id": "matterhorn", "name": "Matterhorn", "tag": "Alpes Suíços", "bbox": [7.52, 45.86, 7.84, 46.10]},
    {"id": "dolomitas", "name": "Dolomitas", "tag": "Alpes · Itália", "bbox": [11.78, 46.42, 12.22, 46.68]},
    {"id": "monte_fuji", "name": "Monte Fuji", "tag": "Honshu · Japão", "bbox": [138.56, 35.22, 138.90, 35.50]},
    {"id": "torres_del_paine", "name": "Torres del Paine", "tag": "Patagônia · Chile", "bbox": [-73.28, -51.14, -72.78, -50.82]},
    {"id": "everest", "name": "Monte Everest", "tag": "Himalaia · Nepal", "bbox": [86.72, 27.82, 87.12, 28.14]},
]


# ---------------------------------------------------------------------------
# Spec Parser & Validator
# ---------------------------------------------------------------------------

def _merge_section(base: Dict[str, Any], override: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = dict(base)
    if isinstance(override, dict):
        for k, v in override.items():
            if v is not None:
                out[k] = v
    return out


def parse_spec(raw: Optional[Dict[str, Any]] = None) -> RenderSpec:
    """Build a validated RenderSpec from a dictionary (preset defaults + overrides)."""
    data = dict(raw or {})
    preset_id = str(data.get("preset", "clay_cycles"))
    if preset_id not in PRESETS:
        preset_id = "clay_cycles"
    pdef = PRESETS[preset_id]

    dem_d = dict(data.get("dem") or {})
    bbox_raw = dem_d.get("bbox") or data.get("bbox")
    bbox = None
    if bbox_raw is not None:
        if len(bbox_raw) != 4:
            raise ValueError("bbox deve ter 4 coordenadas [oeste, sul, leste, norte]")
        w, s, e, n = (float(x) for x in bbox_raw)
        if not (-180 <= w < e <= 180 and -85 <= s < n <= 85):
            raise ValueError(f"bbox inválido: {bbox_raw}")
        bbox = (w, s, e, n)

    dem_src = str(dem_d.get("source", "terrarium" if bbox is not None else "demo")).lower()
    if dem_src not in ("demo", "terrarium", "file"):
        raise ValueError(f"dem.source inválido: {dem_src!r}")
    dem = DemConfig(
        source=dem_src,
        path=str(dem_d["path"]) if dem_d.get("path") else None,
        bbox=bbox,
        mpp=float(dem_d["mpp"]) if dem_d.get("mpp") is not None else None,
        scale=float(dem_d.get("scale", 1.0)),
        offset=float(dem_d.get("offset", 0.0)),
        lat=clamp(dem_d.get("lat", -22.5), -85.0, 85.0),
        nodata=float(dem_d["nodata"]) if dem_d.get("nodata") is not None else None,
    )

    t_d = _merge_section(pdef.get("terrain", {}), data.get("terrain"))
    terrain = TerrainConfig(
        relief=clamp(t_d.get("relief", 0.11), 0.01, 0.50),
        max_exaggeration=clamp(t_d.get("max_exaggeration", 35.0), 0.5, 250.0),
        detail=clamp(t_d.get("detail", 1.15), 0.0, 2.5),
        smooth_px=clamp(t_d.get("smooth_px", 0.0), 0.0, 8.0),
        clamp_sea=bool(t_d.get("clamp_sea", True)),
        coast_lift=clamp(t_d.get("coast_lift", 0.03), 0.0, 0.25),
    )

    f_d = _merge_section(pdef.get("floor", {}), data.get("floor"))
    f_mode = str(f_d.get("mode", "solid")).lower()
    if f_mode not in ("solid", "ocean", "transparent"):
        f_mode = "solid"
    aspect = str(f_d.get("aspect_ratio", "free"))
    if aspect not in ASPECT_RATIOS:
        aspect = "free"
    f_color = str(f_d.get("color", "#ECEAE4"))
    o_deep = str(f_d.get("ocean_deep", "#072038"))
    o_shallow = str(f_d.get("ocean_shallow", "#1C6E8C"))
    parse_hex_rgb(f_color)
    parse_hex_rgb(o_deep)
    parse_hex_rgb(o_shallow)

    floor = FloorConfig(
        mode=f_mode,
        color=f_color,
        aspect_ratio=aspect,
        padding=clamp(f_d.get("padding", 0.0), 0.0, 1.20),
        sea_level_m=clamp(f_d.get("sea_level_m", 0.0), -500.0, 4000.0),
        ocean_deep=o_deep,
        ocean_shallow=o_shallow,
        wave_strength=clamp(f_d.get("wave_strength", 0.55), 0.0, 1.0),
        wave_scale=clamp(f_d.get("wave_scale", 1.0), 0.3, 3.0),
        sun_glint=clamp(f_d.get("sun_glint", 1.15), 0.0, 2.5),
        sky_reflect=clamp(f_d.get("sky_reflect", 0.85), 0.0, 1.8),
        coast_foam=clamp(f_d.get("coast_foam", 0.45), 0.0, 1.0),
    )

    l_d = _merge_section(pdef.get("light", {}), data.get("light"))
    light = LightConfig(
        azimuth=float(l_d.get("azimuth", 310.0)) % 360.0,
        elevation=clamp(l_d.get("elevation", 24.0), 3.0, 88.0),
        cast_shadows=bool(l_d.get("cast_shadows", True)),
        shadow_strength=clamp(l_d.get("shadow_strength", 1.0), 0.0, 1.4),
        shadow_blur=clamp(l_d.get("shadow_blur", 0.0), 0.0, 12.0),
        shadow_lift=clamp(l_d.get("shadow_lift", 0.0), 0.0, 0.60),
        sun_angle=clamp(l_d.get("sun_angle", 3.5), 0.2, 60.0),
        sun_intensity=clamp(l_d.get("sun_intensity", 2.6), 0.0, 8.0),
        sky_intensity=clamp(l_d.get("sky_intensity", 0.58), 0.0, 3.0),
        bounce_intensity=clamp(l_d.get("bounce_intensity", 0.85), 0.0, 3.0),
        ambient_occlusion=clamp(l_d.get("ambient_occlusion", 0.78), 0.0, 1.5),
        sun_color_auto=bool(l_d.get("sun_color_auto", False)),
        sun_tint=str(l_d.get("sun_tint", "#FFFBF4")),
        sky_tint=str(l_d.get("sky_tint", "#E4ECFA")),
        alpenglow=clamp(l_d.get("alpenglow", 0.0), 0.0, 1.0),
        roughness=clamp(l_d.get("roughness", 0.90), 0.0, 1.0),
        exposure=clamp(l_d.get("exposure", 0.0), -2.5, 2.5),
    )
    parse_hex_rgb(light.sun_tint)
    parse_hex_rgb(light.sky_tint)

    s_d = _merge_section(pdef.get("style", {}), data.get("style"))
    palette = str(s_d.get("palette", "clay_cycles"))
    if palette not in PALETTES:
        palette = "clay_cycles"
    tonemap = str(s_d.get("tonemap", "agx")).lower()
    if tonemap not in ("agx", "aces", "linear"):
        tonemap = "agx"
    water_color = s_d.get("water_color")
    if water_color is not None:
        water_color = str(water_color)
        parse_hex_rgb(water_color)

    style = StyleConfig(
        palette=palette,
        overlay_path=str(s_d["overlay_path"]) if s_d.get("overlay_path") else None,
        overlay_opacity=clamp(s_d.get("overlay_opacity", 0.92), 0.0, 1.0),
        overlay_saturation=clamp(s_d.get("overlay_saturation", 1.0), 0.0, 2.0),
        water_enabled=bool(s_d.get("water_enabled", False)),
        water_color=water_color,
        water_depth=clamp(s_d.get("water_depth", 0.45), 0.0, 1.0),
        snow=clamp(s_d.get("snow", 0.0), 0.0, 1.0),
        aerial_depth=clamp(s_d.get("aerial_depth", 0.06), 0.0, 1.0),
        tonemap=tonemap,
    )

    c_d = dict(data.get("clouds") or {})
    ctype = str(c_d.get("type", "none")).lower()
    alias = {"nenhuma": "none", "nevoeiro_de_vale": "valley_fog", "orografica": "orographic"}
    ctype = alias.get(ctype, ctype)
    if ctype not in ("none", "cumulus", "stratus", "cirrus", "valley_fog", "orographic"):
        ctype = "none"
    ctarget = str(c_d.get("target", "both")).lower()
    if ctarget not in ("both", "terrain", "floor"):
        ctarget = "both"
    paint_raw = c_d.get("paint") or ()
    paint_clean = tuple(
        (
            clamp(p[0], 0.0, 1.0),
            clamp(p[1], 0.0, 1.0),
            clamp(p[2], 0.005, 0.5),
            clamp(p[3], -1.0, 1.0),
        )
        for p in paint_raw
        if isinstance(p, (list, tuple)) and len(p) == 4
    )
    clouds = CloudConfig(
        type=ctype,
        target=ctarget,
        coverage=clamp(c_d.get("coverage", 0.30), 0.0, 1.0),
        opacity=clamp(c_d.get("opacity", 0.78), 0.0, 1.0),
        shadow=clamp(c_d.get("shadow", 0.55), 0.0, 1.0),
        scale=clamp(c_d.get("scale", 32.0), 4.0, 160.0),
        height_m=clamp(c_d.get("height_m", 900.0), 100.0, 5000.0),
        wind_deg=float(c_d.get("wind_deg", 290.0)) % 360.0,
        optical_depth=clamp(c_d.get("optical_depth", 10.0), 2.0, 24.0),
        seed=int(clamp(c_d.get("seed", 12), 0, 999999)),
        paint=paint_clean,
    )

    r_d = dict(data.get("render") or {})
    quality = str(r_d.get("quality", "high")).lower()
    if quality not in ("fast", "high", "ultra"):
        quality = "high"
    bit_depth = 16 if int(r_d.get("bit_depth", 8)) == 16 else 8
    render = RenderConfig(
        long_side=int(clamp(r_d.get("long_side", 1024), LONG_SIDE_MIN, LONG_SIDE_MAX)),
        quality=quality,
        bit_depth=bit_depth,
        dpi=int(clamp(r_d.get("dpi", 300), 72, 1200)),
        output=str(r_d.get("output") or data.get("output") or "render.png"),
    )

    return RenderSpec(
        preset=preset_id,
        dem=dem,
        terrain=terrain,
        floor=floor,
        light=light,
        style=style,
        clouds=clouds,
        render=render,
    )


def catalog_payload() -> Dict[str, Any]:
    """UI catalog returned by GET /api/catalog."""
    return {
        "version": VERSION,
        "presets": [{"id": pid, **p} for pid, p in PRESETS.items()],
        "palettes": [
            {"id": pid, "name": pid.replace("_", " ").title(), "stops": stops}
            for pid, stops in PALETTES.items()
        ],
        "places": PLACES,
        "aspect_ratios": [
            {"id": "free", "name": "Livre (DEM)"},
            {"id": "16:9", "name": "16:9 Widescreen"},
            {"id": "1:1", "name": "1:1 Quadrado"},
            {"id": "4:5", "name": "4:5 Retrato"},
            {"id": "3:2", "name": "3:2 Paisagem"},
            {"id": "9:16", "name": "9:16 Vertical"},
        ],
        "cloud_types": [
            {"id": "none", "name": "Sem nuvens"},
            {"id": "cumulus", "name": "Cúmulos"},
            {"id": "orographic", "name": "Orográfica"},
            {"id": "valley_fog", "name": "Névoa de vale"},
            {"id": "stratus", "name": "Estratos"},
            {"id": "cirrus", "name": "Cirros"},
        ],
    }
