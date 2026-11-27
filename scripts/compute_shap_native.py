"""Ranking SHAP da inércia térmica P via TreeSHAP NATIVO do XGBoost.

Motivo: neste ambiente `import shap` falha (numba 0.59 exige numpy <=1.26, mas há
numpy 2.4). O XGBoost calcula TreeSHAP exato por conta própria, sem a biblioteca
`shap` nem numba, via Booster.predict(..., pred_contribs=True). Os valores são
idênticos aos de shap.TreeExplainer para modelos de árvore.

Reproduz fielmente a célula 5 do nb_inercia_inferencial:
  - filtro de análise: n_valid_hours>=18 & dtc_r2>=0.95 & P not-null
  - mesmas FEATURES e XGB_PARAMS
  - modelo treinado em TODAS as linhas
  - SHAP num sample estratificado de 20.000 (season x strata, random_state=42)

Saídas:
  - tabelas/tab04_shap_importance.csv (sobrescrita, agora com o estágio corrigido)
  - dados/shap_values_sample.parquet (matriz SHAP + valores das features p/ figuras)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

BASE = Path(__file__).resolve().parent.parent
DADOS = BASE / "dados"
TAB = BASE / "tabelas"

FEATURES = ["frac_urbano", "frac_floresta", "frac_agropecuaria",
            "frac_natural", "cohesion_urbano", "cohesion_floresta",
            "cohesion_agropecuaria", "optram", "pct_argilosa", "pct_arenosa_media",
            "agri_pland_solo_nu", "agri_pland_palhada", "agri_pland_emergencia",
            "agri_pland_desenvolvimento", "agri_pland_maturacao",
            "month_sin", "month_cos"]

LABELS = {
    "frac_agropecuaria": "Agriculture fraction (%)",
    "month_sin": "Month (sine)", "month_cos": "Month (cosine)",
    "agri_pland_palhada": "Cropland: straw/residue (%)",
    "agri_pland_maturacao": "Cropland: maturation (%)",
    "agri_pland_desenvolvimento": "Cropland: development (%)",
    "agri_pland_emergencia": "Cropland: emergence (%)",
    "agri_pland_solo_nu": "Cropland: bare soil (%)",
    "frac_urbano": "Urban fraction (%)", "frac_floresta": "Forest fraction (%)",
    "frac_natural": "Other natural fraction (%)",
    "cohesion_urbano": "Urban cohesion", "cohesion_floresta": "Forest cohesion",
    "cohesion_agropecuaria": "Agriculture cohesion",
    "optram": "OPTRAM soil moisture",
    "pct_argilosa": "Clayey soil (%)", "pct_arenosa_media": "Sandy/medium soil (%)",
}

XGB_PARAMS = dict(n_estimators=600, learning_rate=0.05, max_depth=6,
                  subsample=0.8, colsample_bytree=0.8, random_state=42,
                  n_jobs=-1, tree_method="hist")


def main() -> int:
    raw = pd.read_parquet(DADOS / "dataset_modelagem.parquet")
    d = raw[(raw["n_valid_hours"] >= 18) & (raw["dtc_r2"] >= 0.95)].copy()
    d_P = d[d["P"].notna()].copy()
    d_P["month_sin"] = np.sin(2 * np.pi * d_P["month"] / 12.0)
    d_P["month_cos"] = np.cos(2 * np.pi * d_P["month"] / 12.0)
    print(f"[INFO] frame de análise: {len(d_P):,} pixels-mês")
    print(f"[CHECK] agri_pland_desenvolvimento: mediana={d_P.agri_pland_desenvolvimento.median():.1f} "
          f"max={d_P.agri_pland_desenvolvimento.max():.1f}")

    X = d_P[FEATURES]
    y = d_P["P"].to_numpy()
    model = xgb.XGBRegressor(**XGB_PARAMS)
    model.fit(X, y)

    frac = 20000 / len(d_P)
    samp = (d_P.groupby(["season", "strata"], observed=True, group_keys=False)
            .sample(frac=frac, random_state=42))
    X_samp = samp[FEATURES]
    print(f"[INFO] sample SHAP: {len(X_samp):,} linhas")

    # TreeSHAP EXATO nativo: a última coluna é o valor-base; descarta-se.
    booster = model.get_booster()
    dm = xgb.DMatrix(X_samp, feature_names=FEATURES)
    contribs = booster.predict(dm, pred_contribs=True)
    sv = contribs[:, :-1]
    assert sv.shape[1] == len(FEATURES)

    mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    out = (mean_abs.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"}))
    out["label"] = out["feature"].map(LABELS)
    out["rank"] = np.arange(1, len(out) + 1)
    out.to_csv(TAB / "tab04_shap_importance.csv", index=False)

    print("\n=== RANKING SHAP (TreeSHAP nativo, estágio corrigido) ===")
    for _, r in out.iterrows():
        print(f"  {int(r['rank']):>2}. {r['feature']:<28} {r['mean_abs_shap']:8.2f}  {r['label']}")

    # matriz SHAP + valores das features p/ regenerar beeswarm/dependence sem `shap`
    sv_df = pd.DataFrame(sv, columns=[f"shap_{f}" for f in FEATURES], index=X_samp.index)
    feat_df = X_samp.add_prefix("val_")
    keep = ["season", "strata"]
    dump = pd.concat([samp[keep].reset_index(drop=True),
                      feat_df.reset_index(drop=True),
                      sv_df.reset_index(drop=True)], axis=1)
    dump.to_parquet(DADOS / "shap_values_sample.parquet", index=False)
    print(f"\n[OK] tab04_shap_importance.csv e shap_values_sample.parquet gravados.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
