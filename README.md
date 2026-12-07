# TopoRender 4.0


<img width="3441" height="4090" alt="toporender_golden_sunset_4096px_1796428693 (1)" src="https://github.com/user-attachments/assets/1781e78b-b430-4ab1-8e9a-1adafa9d933f" />


Motor ortográfico de relevo sombreado de altíssima velocidade e qualidade **estilo Blender Cycles** (sem ruído Monte Carlo), escrito em **Python + Numba LLVM** com Studio Web local minimalista.

## Principais Recursos

- **Relevo Ultra Nítido (100% Detalhe do DEM):** preserva a resolução nativa de arquivos GeoTIFF/PNG e tiles AWS Terrarium (sem borramento destrutivo), com normais **Horn 3×3** idênticas à malha suave do Blender e realce opcional de micro-relevo.
- **Iluminação Física Rápida em Numba LLVM:**
  - **Sombras suaves exatas $O(N)$** via envoltória convexa monotônica por linhas de luz sub-pixel (controle total: ligar/desligar, intensidade, penumbra angular, blur extra e clareamento de sombras).
  - **GTAO analítico (Jimenez)** + **Micro-AO de fendas** em resolução nativa.
  - **Radiosidade direcional multi-bounce (GI)** amostrando luz solar refletida nas encostas opostas.
  - **BRDF Oren-Nayar** para vista ortográfica + **AgX Filmic (Blender 4)** e **ACES Filmic**.
- **Chão, Enquadramento & Mar Realista PBR:**
  - Reparo automático de buracos internos `nodata` e recorte automático de bordas vazias do DEM.
  - Enquadramento em `Livre`, `16:9`, `1:1`, `4:5`, `3:2`, `9:16` + expansão livre do chão/mar (`0%–120%`) e nível do mar configurável.
  - 3 modos de base: **Chão Sólido** (cor livre), **Mar Realista PBR** (6 oitavas de ondas, reflexo Fresnel, brilho solar GGX, batimetria costeira e espuma) e **Transparente** (PNG RGBA).
- **Nuvens Volumétricas 2.5D:** 5 tipos físicos (`Cúmulos`, `Orográfica`, `Névoa de vale`, `Estratos`, `Cirros`), raymarch Beer–Powder, sombra 3D projetada pela altitude, seletor de região (`Ambos`, `Só Relevo`, `Só Chão/Mar`) e pincel interativo.
- **Mapa / Imagem Overlay:** aplique mapas geológicos, vintage ou ortofotos sobre o relevo com iluminação e sombras físicas.
- **Exportação Lossless até 8K (8192 px, 8/16-bit PNG)** com DPI embutido e viewport interativo com zoom até 1000%.

## Instalação

```bash
pip install -r requirements.txt
# ou como pacote editável:
pip install -e ".[dev]"
```

## Uso Rápido

### 1. Abrir o Studio Web local
```bash
python -m toporender studio
```
Acesse **http://127.0.0.1:8765** (no Windows, você também pode dar dois cliques em `iniciar_studio.bat`).

### 2. Renderizar via CLI
```bash
python -m toporender render cena.json -o relevo_4k.png
```

### 3. Benchmark de performance
```bash
python -m toporender bench --size 1024 --quality high
```

### 4. Rodar testes
```bash
pytest -v
```

## Estrutura do Projeto

```text
toporender/
  __init__.py   # Versão e configuração do cache Numba
  __main__.py   # Ponto de entrada `python -m toporender`
  config.py     # Dataclasses validadas, presets Cycles e paletas
  dem.py        # Loader GeoTIFF/PNG/Terrarium, reparo nodata e enquadramento
  lighting.py   # Kernels Numba O(N): normais, sombras suaves, GTAO e bounce GI
  shade.py      # Shader PBR (terreno + mar PBR), AgX/ACES e export PNG 8/16-bit
  clouds.py     # Motor volumétrico 2.5D de nuvens e sombra 3D
  pipeline.py   # Orquestrador com cache LRU em memória por estágio
  server.py     # Servidor HTTP local (stdlib, zero dependências extras)
  cli.py        # CLI: studio, render, bench
  web/          # Interface Studio (index.html, styles.css, app.js)
tests/
  test_toporender.py
```

## Licença

Distribuído sob a licença **MIT**. Veja [LICENSE](LICENSE).
