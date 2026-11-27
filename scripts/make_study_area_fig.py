"""Figura 1 - mapa de localizacao da area de estudo (fig00_study_area.png).

Layout em duas linhas:
  Linha 1: (a) enquadramento do Parana no Brasil  |  (b) Parana com pixels por estrato
  Linha 2: (c) zoom numa cidade exemplo (urbano, entorno, grade GOES)

Cores dos estratos iguais em (b) e (c): urbano=azul, entorno=verde, misto=rosa.
Todos os mapas com grade de coordenadas, escala e rosa-dos-ventos.
Le apenas geometrias + o parquet de pixels (colunas leves). Rotulos em ingles.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

# ---- caminhos ---------------------------------------------------------------
ROOT   = Path(os.environ.get("INERTIA_GEOMETRY_DIR", Path(__file__).resolve().parents[1] / "geometry"))
ART    = Path(__file__).resolve().parents[1]
BR_UF  = Path(os.environ.get("INERTIA_BR_UF_SHP", ROOT / "BR_UF_2025" / "BR_UF_2025.shp"))
GRID   = ROOT / "goes_2km_pixels_area_estudo.gpkg"
URBANO = ROOT / "URBANO.gpkg"
PERI   = ROOT / "PERIURBANO.gpkg"
MUNPR  = ART / "dados" / "municipios_pr.gpkg"
ATIPQ  = ART / "dados" / "ati_pixel_mes.parquet"
MANIFEST = ART / "tabelas_physical_v1" / "inversion_domain_manifest.csv"
OUT    = ART / "figuras_physical_v1" / "fig00_study_area_composite.png"

# ---- identidade visual (paleta validada das demais figuras) -----------------
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRIDC, BASELINE, NEUTRAL = "#e1e0d9", "#c3c2b7", "#f0efec"
C_URB, C_ENT, C_MIX = "#c43c39", "#3a923a", "#e87ba4"   # urbano / entorno / misto
C_GOES = "#d0d0d0"    # grade GOES = cinza-claro sobre as áreas temáticas
C_PR   = "#256abf"    # realce do Parana no inset
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": INK2, "axes.linewidth": 0.9,
    "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

EPSG_M = 5880   # metrico p/ recortes e escala; exibicao em 4326

# ---- helpers de mapa --------------------------------------------------------
def graticule(ax, dec=0):
    ax.tick_params(labelsize=7)
    ax.grid(True, color=GRIDC, linewidth=0.5, linestyle=":")
    ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.xaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{abs(v):.{dec}f}°{'W' if v < 0 else 'E'}"))
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _: f"{abs(v):.{dec}f}°{'S' if v < 0 else 'N'}"))

def north_arrow(ax, x=0.94, y=0.79, size=0.10):
    ax.annotate("", xy=(x, y + size), xytext=(x, y), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6))
    ax.text(x, y + size + 0.015, "N", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=9, fontweight="bold", color=INK)

def scalebar(ax, lat, km, xf=0.07, yf=0.07):
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    deg = km / (111.320 * np.cos(np.radians(lat)))
    bx = x0 + xf * (x1 - x0); by = y0 + yf * (y1 - y0)
    ax.plot([bx, bx + deg], [by, by], color=INK, lw=2.6, solid_capstyle="butt")
    ax.text(bx + deg / 2, by, f"{km} km", ha="center", va="bottom",
            fontsize=7.5, color=INK)

# ---- carga ------------------------------------------------------------------
br  = gpd.read_file(BR_UF)
sig = next((c for c in br.columns if br[c].astype(str).str.upper().eq("PR").any()), None)
br  = br.to_crs(epsg=4326)
pr  = br[br[sig].astype(str).str.upper() == "PR"]
mun = gpd.read_file(MUNPR).to_crs(epsg=4326)

grid_m = gpd.read_file(GRID).to_crs(epsg=EPSG_M)
urb_m  = gpd.read_file(URBANO).to_crs(epsg=EPSG_M).reset_index(drop=True)
peri_m = gpd.read_file(PERI).to_crs(epsg=EPSG_M)

# estrato por pixel (para colorir (b) igual a (c))
strat = (pd.read_parquet(ATIPQ, columns=["goes_pixel_id", "strata"])
           .drop_duplicates("goes_pixel_id"))
# A figura deve mostrar o que foi analisado, e não o que foi apenas qualificado:
# 26 pixels passam na cobertura mas não entram no domínio da inversão.
domain = set(pd.read_csv(MANIFEST, usecols=["goes_pixel_id"])["goes_pixel_id"])
strat = strat[strat["goes_pixel_id"].isin(domain)]
grid_q = grid_m[grid_m["goes_pixel_id"].isin(strat["goes_pixel_id"])].merge(
    strat, on="goes_pixel_id", how="left").to_crs(epsg=4326)
print(f"[info] grade total {len(grid_m):,} | no domínio auditado {len(grid_q):,}")

# cidade exemplo do zoom
urb_m["a"] = urb_m.geometry.area
cand = urb_m.sort_values("a", ascending=False).head(30)["NM_MUN"].tolist()
ex = next((n for n in ["Maringá", "Cascavel", "Ponta Grossa", "Londrina"] if n in cand), cand[0])
print(f"[info] cidade exemplo: {ex}")
ex_urb_m = urb_m[urb_m["NM_MUN"] == ex]
ncol = "NM_MUN" if "NM_MUN" in peri_m.columns else peri_m.columns[0]
ex_peri_m = peri_m[peri_m[ncol].astype(str) == ex]
if ex_peri_m.empty:
    ex_peri_m = peri_m[peri_m.intersects(ex_urb_m.geometry.buffer(200).union_all())]
# janela na extensao do entorno; recorta grade em metrico, depois reprojeta
minx, miny, maxx, maxy = ex_peri_m.total_bounds
pad = 0.10 * max(maxx - minx, maxy - miny) + 1500
win_m = grid_m.cx[minx - pad:maxx + pad, miny - pad:maxy + pad]
ex_urb, ex_peri, win = (g.to_crs(epsg=4326) for g in (ex_urb_m, ex_peri_m, win_m))

# ---- figura: 2 linhas -------------------------------------------------------
fig = plt.figure(figsize=(12, 10.4))
gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.12], wspace=0.9, hspace=0.22)
axA = fig.add_subplot(gs[0, 0:2])
axB = fig.add_subplot(gs[0, 2:6])
axC = fig.add_subplot(gs[1, 1:5])

# (a) Brasil + Parana
br.plot(ax=axA, facecolor=NEUTRAL, edgecolor="white", linewidth=0.4)
pr.plot(ax=axA, facecolor=C_PR, edgecolor=INK, linewidth=0.6)
cx, cy = pr.geometry.union_all().centroid.coords[0]
axA.annotate("PR", (cx, cy), color="white", fontsize=9, fontweight="bold",
             ha="center", va="center")
axA.set_title("(a) Paraná in Brazil", fontsize=11, loc="left")
graticule(axA); north_arrow(axA, x=0.9, y=0.79)

# (b) Parana: pixels por estrato (mesmas cores de (c))
mun.plot(ax=axB, facecolor=NEUTRAL, edgecolor="white", linewidth=0.3)
pr.boundary.plot(ax=axB, color=INK, linewidth=0.8)
for s, c in [("mixed", C_MIX), ("periurban", C_ENT), ("urban", C_URB)]:
    sub = grid_q[grid_q["strata"] == s]
    if not sub.empty:
        sub.plot(ax=axB, facecolor=c, edgecolor="none", alpha=1.0)
exc = ex_urb.geometry.union_all().centroid
axB.plot(exc.x, exc.y, marker="s", color=INK, markersize=7)
axB.annotate(ex, (exc.x, exc.y), xytext=(6, 6), textcoords="offset points",
             fontsize=8, color=INK)
axB.set_title(f"(b) Paraná — {len(grid_q):,} analysed GOES pixels by stratum",
              fontsize=11, loc="left")
graticule(axB); north_arrow(axB); scalebar(axB, lat=-24.5, km=100, xf=0.42, yf=0.04)
legB = [Patch(facecolor=C_URB, label="Urban"),
        Patch(facecolor=C_ENT, label="Surroundings"),
        Patch(facecolor=C_MIX, label="Mixed"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=INK,
               markersize=7, label=f"Detail: {ex}")]
axB.legend(handles=legB, loc="lower left", frameon=True, framealpha=0.9,
           edgecolor=BASELINE, fontsize=8)

# (c) zoom: urbano, entorno, grade GOES (cores sólidas iguais às do painel b)
ex_peri.plot(ax=axC, facecolor=C_ENT, edgecolor=C_ENT, linewidth=1.1, alpha=1.0)
ex_urb.plot(ax=axC, facecolor=C_URB, edgecolor="white", linewidth=0.5, alpha=1.0)
win.boundary.plot(ax=axC, color=C_GOES, linewidth=0.75, alpha=1.0, zorder=5)
b = ex_peri.total_bounds
padd = 0.05 * max(b[2] - b[0], b[3] - b[1])
axC.set_xlim(b[0] - padd, b[2] + padd); axC.set_ylim(b[1] - padd, b[3] + padd)
axC.set_title(f"(c) Detail — {ex}: urban area, surroundings and GOES grid",
              fontsize=11, loc="left")
graticule(axC, dec=1); north_arrow(axC)
scalebar(axC, lat=float(ex_urb.geometry.union_all().centroid.y), km=10)
legC = [Patch(facecolor=C_URB, alpha=1.0, label="Urban area"),
        Patch(facecolor=C_ENT, alpha=1.0, edgecolor=C_ENT, label="Surroundings (3×R)"),
        Line2D([0], [0], color=C_GOES, linewidth=1.2, label="GOES grid (2 km)")]
axC.legend(handles=legC, loc="lower right", frameon=True, framealpha=0.9,
           edgecolor=BASELINE, fontsize=8)

fig.savefig(OUT, dpi=300, bbox_inches="tight")
print(f"[ok] {OUT}")
