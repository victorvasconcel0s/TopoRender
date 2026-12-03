"""Concise CLI for TopoRender 4.0: studio, render, bench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import VERSION
from .config import parse_spec
from .pipeline import RenderEngine


def _cmd_studio(args: argparse.Namespace) -> int:
    from .server import run_studio

    run_studio(host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def _cmd_render(args: argparse.Namespace) -> int:
    raw = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    spec = parse_spec(raw)
    out = args.output or spec.render.output
    engine = RenderEngine()
    res = engine.render(spec, save_to=out)
    print(json.dumps({
        "output": str(res.output_path),
        "width": res.width,
        "height": res.height,
        "exaggeration": res.exaggeration,
        "total_ms": res.total_ms,
        "timings_ms": res.timings_ms,
    }, indent=2, ensure_ascii=False))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    engine = RenderEngine()
    engine.warmup()

    size = int(args.size)
    spec_cold = parse_spec({
        "preset": args.preset,
        "render": {"long_side": size, "quality": args.quality},
    })
    res_cold = engine.render(spec_cold, fmt="png", fast_compress=True, use_cache=False)

    # Cached geometry -> relight benchmark (simulates rotating the sun dial!)
    _ = engine.render(spec_cold, fmt="jpg", fast_compress=True, use_cache=True)
    spec_relight = parse_spec({
        "preset": args.preset,
        "light": {"azimuth": 275.0, "elevation": 18.0},
        "render": {"long_side": size, "quality": args.quality},
    })
    res_relight = engine.render(spec_relight, fmt="jpg", fast_compress=True, use_cache=True)

    # Cached lighting -> style tweak benchmark (simulates changing palette/exposure!)
    spec_style = parse_spec({
        "preset": args.preset,
        "light": {"azimuth": 275.0, "elevation": 18.0, "exposure": 0.2},
        "render": {"long_side": size, "quality": args.quality},
    })
    res_style = engine.render(spec_style, fmt="jpg", fast_compress=True, use_cache=True)

    print(f"=== TopoRender {VERSION} Benchmark ({res_cold.width}x{res_cold.height}, quality={args.quality}) ===")
    print(f"  COLD UNCACHED : {res_cold.total_ms:7.1f} ms  {res_cold.timings_ms}")
    print(f"  SUN RELIGHT   : {res_relight.total_ms:7.1f} ms  hits={res_relight.cache_hits} {res_relight.timings_ms}")
    print(f"  STYLE TWEAK   : {res_style.total_ms:7.1f} ms  hits={res_style.cache_hits} {res_style.timings_ms}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="toporender",
        description=f"TopoRender {VERSION} — Motor ortográfico realista de relevo (estilo Blender Cycles).",
    )
    parser.add_argument("-V", "--version", action="version", version=f"TopoRender {VERSION}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_studio = sub.add_parser("studio", help="Abre a interface web local do TopoRender Studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    p_studio.add_argument("--no-browser", action="store_true")
    p_studio.set_defaults(func=_cmd_studio)

    p_render = sub.add_parser("render", help="Renderiza uma cena JSON em PNG de alta resolução")
    p_render.add_argument("spec", help="Caminho para o arquivo JSON da cena")
    p_render.add_argument("-o", "--output", default=None, help="Arquivo PNG de saída")
    p_render.set_defaults(func=_cmd_render)

    p_bench = sub.add_parser("bench", help="Mede a velocidade do motor (cold, relight e estilo)")
    p_bench.add_argument("--size", type=int, default=1024)
    p_bench.add_argument("--quality", choices=("fast", "high", "ultra"), default="high")
    p_bench.add_argument("--preset", default="clay_cycles")
    p_bench.set_defaults(func=_cmd_bench)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
