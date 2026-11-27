"""Estilo único das figuras do artigo.

Requisitos do autor: 300 dpi, fontes grandes o bastante para leitura na coluna
impressa e SEM título dentro da figura — o título é responsabilidade da legenda
no texto, e repeti-lo na imagem é redundante nas normas de periódico.

Uso:
    from figstyle import apply_style, save
    apply_style()
    ...
    save(fig, "fig04_inertia_by_stratum")

`save` grava em 300 dpi com bbox justo e REMOVE qualquer suptitle remanescente,
de modo que a regra vale mesmo se algum script antigo ainda chamar suptitle.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FIGURAS = Path(__file__).resolve().parent.parent / "figuras"
DPI = 300

# Fontes: base 13 pt. Em uma figura de 15 cm de largura reproduzida a 100%,
# 13 pt no eixo continua legível após a redução típica da diagramação.
BASE = 13


def apply_style(base: int = BASE) -> None:
    """Aplica o estilo global. Chamar UMA vez, antes de criar as figuras."""
    mpl.rcParams.update({
        "figure.dpi": 110,          # tela; a gravação usa DPI
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,

        "font.size": base,
        "axes.titlesize": base,     # títulos de PAINEL (a), (b)...
        "axes.labelsize": base + 1,
        "xtick.labelsize": base - 1,
        "ytick.labelsize": base - 1,
        "legend.fontsize": base - 1,
        "legend.title_fontsize": base - 1,
        "figure.titlesize": base + 2,

        "axes.titleweight": "normal",
        "axes.labelweight": "normal",
        "axes.linewidth": 0.9,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,

        "lines.linewidth": 1.8,
        "lines.markersize": 5,
        "legend.frameon": False,

        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,         # fontes como texto, não contorno
        "ps.fonttype": 42,
    })


def strip_titles(fig, panels: bool = False) -> None:
    """Remove o título GERAL da figura. Com panels=True, remove também os de painel.

    Os títulos de painel costumam identificar o subgráfico ou trazer informação
    que a legenda não repete; por isso não são removidos por padrão.
    """
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_visible(False)
    if panels:
        for ax in fig.get_axes():
            ax.set_title("")


def save(fig, nome: str, panels: bool = False, dirpath: Path | None = None) -> Path:
    """Grava a figura em PNG 300 dpi, sem título geral."""
    strip_titles(fig, panels=panels)
    out = (dirpath or FIGURAS) / f"{nome}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[FIG] {out.name} ({DPI} dpi)")
    return out
