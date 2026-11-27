"""Figuras regionais: inércia térmica por estrato + gradiente, e velocidades.

fig04_inertia_by_stratum.png : mapas municipais de P mediana por estrato
    (urbano, misto, entorno) e o gradiente entorno-urbano por cidade.
fig05_heating_cooling_rates.png : mapas municipais das velocidades de
    aquecimento e de resfriamento.

Escala robusta (percentis 2-98) e mediana por cidade, para conter o efeito
de cidades com grandes corpos d'água (litoral, represas). Rótulos em inglês.
Também imprime os extremos regionais para o texto dos Resultados.
"""
import os
from pathlib import Path
import unicodedata
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MaxNLocator

ART   = Path(__file__).resolve().parents[1]
DS    = Path(os.environ.get("INERTIA_DATASET", ART / "dados" / "dataset_modelagem.parquet"))
MUNPR = ART / "dados" / "municipios_pr.gpkg"
CM    = Path(os.environ.get("INERTIA_BANCO_DIR", "banco")) / "base" / "cities_master.parquet"
FIG_DIR = Path(os.environ.get("INERTIA_FIG_DIR", ART / "figuras"))
FIG4  = FIG_DIR / "fig04_inertia_by_stratum.png"
FIG5  = FIG_DIR / "fig05_heating_cooling_rates.png"
FIG_DIR.mkdir(parents=True, exist_ok=True)

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRIDC, BASELINE, NEUTRAL = "#e1e0d9", "#c3c2b7", "#f0efec"
from figstyle import apply_style, save  # noqa: E402

apply_style()
plt.rcParams.update({
    "axes.edgecolor": INK2,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
})
P_UNIT = r"$\mathrm{J\,m^{-2}\,K^{-1}\,s^{-1/2}}$"

def _norm(s):
    return (unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore")
            .decode().lower().strip())

def graticule(ax):
    ax.tick_params(labelsize=6.5)
    ax.grid(True, color=GRIDC, linewidth=0.4, linestyle=":")
    ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}°{'W' if v<0 else 'E'}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}°{'S' if v<0 else 'N'}"))

def north(ax, x=0.93, y=0.80, s=0.13):
    ax.annotate("", xy=(x, y+s), xytext=(x, y), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
    ax.text(x, y+s+0.02, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, fontweight="bold", color=INK)

# ---- dados ------------------------------------------------------------------
# Mesmo frame analitico das tabelas 2-5: >=18 horas validas e r2>0.95. Sem isso,
# as figuras regionais usariam pixels de baixa qualidade e um N de cidades (46)
# divergente do contraste inferencial (45).
d = pd.read_parquet(DS, columns=["city_id", "strata", "P", "heat_rate",
                                 "cool_rate", "n_valid_hours", "dtc_r2"])
d = d[(d["n_valid_hours"] >= 18) & (d["dtc_r2"] > 0.95) & d["P"].notna()]
cm = pd.read_parquet(CM)
namecol = "city_name" if "city_name" in cm.columns else ("nome" if "nome" in cm.columns else cm.columns[1])
cm = cm[["city_id", namecol]].rename(columns={namecol: "city_name"})
mun = gpd.read_file(MUNPR).to_crs(epsg=4326)
mun["k"] = mun["name_muni"].map(_norm)
cm["k"] = cm["city_name"].map(_norm)
cm = cm.merge(mun[["k", "code_muni", "geometry"]], on="k", how="left")
gj = gpd.GeoDataFrame(cm.dropna(subset=["geometry"]), geometry="geometry", crs="EPSG:4326")

# P mediano por cidade x estrato; velocidades por cidade
cs = d.groupby(["city_id", "strata"])["P"].median().unstack()
grad = (cs.get("periurban") - cs.get("urban")).rename("grad")
hr = d.groupby("city_id")["heat_rate"].mean().rename("heat")
cr = d.groupby("city_id")["cool_rate"].mean().rename("cool")
stats = gj.merge(cs, on="city_id", how="left").merge(grad, on="city_id", how="left") \
          .merge(hr, on="city_id", how="left").merge(cr, on="city_id", how="left")

def draw(ax, col, title, cmap, vmin=None, vmax=None, norm=None, cbar_label=""):
    mun.plot(ax=ax, facecolor=NEUTRAL, edgecolor="white", linewidth=0.25)
    sub = stats[stats[col].notna()]
    kw = dict(cmap=cmap, edgecolor="white", linewidth=0.15, legend=True,
              legend_kwds=dict(shrink=0.6, label=cbar_label, orientation="vertical"))
    if norm is not None:
        sub.plot(ax=ax, column=col, norm=norm, **kw)
    else:
        sub.plot(ax=ax, column=col, vmin=vmin, vmax=vmax, **kw)
    ax.set_title(title, loc="left")  # rótulo de PAINEL — permanece
    graticule(ax); north(ax)

# escala robusta comum de P (percentis 2-98 sobre os 3 estratos)
allP = pd.concat([cs[c] for c in ["urban", "mixed", "periurban"] if c in cs])
p_lo, p_hi = np.nanpercentile(allP, [2, 98])

# ---- Figura 4: P por estrato + gradiente ------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
for a in axes.ravel():
    a.set_aspect("auto")   # evita a lacuna vertical do aspecto geográfico igual
draw(axes[0, 0], "urban", "(a) Urban stratum", "YlGnBu", p_lo, p_hi, cbar_label=f"P ({P_UNIT})")
draw(axes[0, 1], "mixed", "(b) Mixed stratum", "YlGnBu", p_lo, p_hi, cbar_label=f"P ({P_UNIT})")
draw(axes[1, 0], "periurban", "(c) Surroundings stratum", "YlGnBu", p_lo, p_hi, cbar_label=f"P ({P_UNIT})")
gl = np.nanpercentile(stats["grad"].dropna(), [4, 96]); gm = max(abs(gl[0]), abs(gl[1]))
draw(axes[1, 1], "grad", "(d) Gradient (surroundings − urban)", "RdBu",
     norm=TwoSlopeNorm(vcenter=0, vmin=-gm, vmax=gm),
     cbar_label=f"ΔP ({P_UNIT})")
# Sem título geral: quem titula é a legenda no manuscrito.
fig.tight_layout(h_pad=1.2)
save(fig, FIG4.stem, dirpath=FIG_DIR)
plt.close(fig)

# ---- Figura 5: velocidades --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for a in axes.ravel():
    a.set_aspect("auto")
hlo, hhi = np.nanpercentile(stats["heat"].dropna(), [2, 98])
draw(axes[0], "heat", "(a) Morning heating rate", "OrRd", hlo, hhi, cbar_label="°C h⁻¹")
# resfriamento: valores negativos; mapeia magnitude com azul (mais escuro = mais rápido)
stats["cool_mag"] = -stats["cool"]
clo, chi = np.nanpercentile(stats["cool_mag"].dropna(), [2, 98])
draw(axes[1], "cool_mag", "(b) Post-peak cooling rate (magnitude)", "PuBu", clo, chi,
     cbar_label="°C h⁻¹")
# Sem título geral: quem titula é a legenda no manuscrito.
fig.tight_layout()
save(fig, FIG5.stem, dirpath=FIG_DIR)
plt.close(fig)

# ---- extremos regionais para o texto ----------------------------------------
name = dict(zip(cm["city_id"], cm["city_name"]))
def top(s, n, big=True):
    s = s.dropna(); idx = s.nlargest(n).index if big else s.nsmallest(n).index
    return [f"{name.get(i,i)} ({s[i]:.0f})" for i in idx]
print("\n=== EXTREMOS REGIONAIS ===")
print("P entorno + alto:", top(cs["periurban"], 4))
print("P entorno + baixo:", top(cs["periurban"], 4, big=False))
print("gradiente + alto:", top(grad, 4))
print("gradiente + baixo:", top(grad, 4, big=False))
print("aquecimento + rapido:", top(hr, 4))
print("aquecimento + lento:", top(hr, 4, big=False))
print("resfriamento + rapido:", [f"{name.get(i,i)} ({v:.2f})" for i,v in cr.nsmallest(4).items()])
print("resfriamento + lento:", [f"{name.get(i,i)} ({v:.2f})" for i,v in cr.nlargest(4).items()])
