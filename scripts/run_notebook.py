"""Executa as células de código de um notebook como script puro, no processo atual.

Motivo: nesta máquina o kernel Jupyter morre por falta de memória (OOM) ao rodar
os notebooks do artigo. Executar as células em um único processo, sem kernel,
elimina o overhead do ipykernel/zmq e o buffer de saída, e permite liberar
memória entre células. Os notebooks não usam magics, então são script-compatível.

Uso:
    python scripts/run_notebook.py nb_inercia_exploratoria
    python scripts/run_notebook.py nb_inercia_inferencial
"""
from __future__ import annotations

import gc
import sys
import time
import traceback
from pathlib import Path

import nbformat

BASE = Path(__file__).resolve().parent.parent
NBDIR = BASE / "notebooks"


def run(nome: str) -> int:
    path = NBDIR / (nome if nome.endswith(".ipynb") else f"{nome}.ipynb")
    if not path.exists():
        print(f"[ERRO] {path} não encontrado.")
        return 1

    nb = nbformat.read(path, as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "code"]
    print(f"[INFO] {path.name}: {len(cells)} células de código")

    # matplotlib sem janela; o notebook chama plt.show(), que vira no-op
    import matplotlib
    matplotlib.use("Agg")

    ns: dict = {"__name__": "__main__", "__file__": str(path)}
    cwd = Path.cwd()
    try:
        import os
        os.chdir(NBDIR)
        for i, cell in enumerate(cells, 1):
            t0 = time.time()
            try:
                exec(compile(cell.source, f"<cell {i}>", "exec"), ns)
            except Exception:
                print(f"[FALHA] célula {i} após {time.time() - t0:.0f}s")
                traceback.print_exc()
                return 1
            gc.collect()
            print(f"[OK] célula {i}/{len(cells)} em {time.time() - t0:.0f}s", flush=True)
    finally:
        os.chdir(cwd)
    print(f"[DONE] {path.name}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(run(sys.argv[1]))
