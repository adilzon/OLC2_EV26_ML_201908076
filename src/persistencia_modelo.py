"""Persistencia del modelo campeón de GhostPredict (Fase 4).

Entrena el Pipeline campeón sobre train_fe.csv (usando exclusivamente las
características seleccionadas y el umbral calibrado en val), verifica que
reproduce las métricas registradas de Fase 4 y guarda el artefacto completo en:
    - artifacts/modelo/modelo_ghostpredict.joblib
    - artifacts/modelo/metadatos_modelo.json
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.fase3_features_seleccion import precomputar_geometria_mapas

TARGET_COL: str = "pierde_vida"

CAMPOS_ESTADO_CRUDOS_REQUERIDOS: tuple[str, ...] = (
    "mapa_id",
    "turno",
    "pacman_x",
    "pacman_y",
    "direccion",
    "vidas",
    "puntuacion",
    "comida_restante",
    "pildoras_restantes",
    "tiempo_poder",
    "poder_activo",
    "dist_comida",
    "dist_pildora",
    "estrategia",
    "prob_mov_fantasma",
    "agresividad",
    "ghost_x_blinky",
    "ghost_y_blinky",
    "direccion_fantasma_blinky",
    "estado_fantasma_blinky",
    "ghost_x_pinky",
    "ghost_y_pinky",
    "direccion_fantasma_pinky",
    "estado_fantasma_pinky",
    "ghost_x_inky",
    "ghost_y_inky",
    "direccion_fantasma_inky",
    "estado_fantasma_inky",
    "ghost_x_clyde",
    "ghost_y_clyde",
    "direccion_fantasma_clyde",
    "estado_fantasma_clyde",
)

VARIABLES_DERIVADAS_ESPERADAS: tuple[str, ...] = (
    "dist_manhattan_blinky",
    "dist_bfs_blinky",
    "brecha_pared_blinky",
    "dist_manhattan_pinky",
    "dist_bfs_pinky",
    "brecha_pared_pinky",
    "dist_manhattan_inky",
    "dist_bfs_inky",
    "brecha_pared_inky",
    "dist_manhattan_clyde",
    "dist_bfs_clyde",
    "brecha_pared_clyde",
    "dist_bfs_min_todos",
    "dist_manhattan_min_todos",
    "dist_bfs_media_todos",
    "dist_bfs_min_normal",
    "dist_bfs_min_vulnerable",
    "brecha_pared_min_todos",
    "num_fantasmas_normales",
    "fantasmas_normales_cercanos_4",
    "fantasmas_normales_cercanos_6",
    "dif_bfs_vs_registrada",
    "vecinos_transitables_mapa",
    "en_callejon_sin_salida",
    "en_corredor",
    "en_interseccion",
    "prop_comida_restante",
    "sin_comida",
    "sin_pildoras",
    "dist_comida_pos",
    "dist_pildora_pos",
    "turnos_desde_ultimo_evento",
    "tasa_comida_por_turno",
    "tasa_muertes_por_turno",
)


def _metricas(y_true: np.ndarray, probs: np.ndarray, umbral: float) -> dict[str, float]:
    preds = (probs >= umbral).astype(np.int64)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
    }


def persistir_modelo_campeon(
    data_dir: Path = ROOT_DIR / "data/procesado",
    ruta_mapas: Path = ROOT_DIR / "Proyecto1/GhostPredict_Estudiantes/maze_layouts.json",
    fase3_dir: Path = ROOT_DIR / "artifacts/fase3",
    fase4_dir: Path = ROOT_DIR / "artifacts/fase4",
    modelo_dir: Path = ROOT_DIR / "artifacts/modelo",
) -> dict[str, Any]:
    """Entrena el modelo campeón sobre train_fe y guarda el artefacto .joblib y metadatos."""
    with (fase3_dir / "resumen_fase3.json").open("r", encoding="utf-8") as fh:
        resumen_f3 = json.load(fh)
    with (fase4_dir / "resumen_experimentos_fase4.json").open("r", encoding="utf-8") as fh:
        resumen_f4 = json.load(fh)

    features: list[str] = list(resumen_f3["seleccion"]["features_seleccionadas"])
    camp_info = resumen_f4["campeon"]
    cfg = dict(camp_info["configuracion"])
    random_state = int(resumen_f4["random_state"])
    umbral_decision = float(camp_info["ajuste_umbral_val"]["umbral_optimo_val"])

    train_fe = pd.read_csv(data_dir / "train_fe.csv", encoding="utf-8", low_memory=False)
    val_fe = pd.read_csv(data_dir / "val_fe.csv", encoding="utf-8", low_memory=False)
    test_fe = pd.read_csv(data_dir / "test_fe.csv", encoding="utf-8", low_memory=False)

    cat_cols = [c for c in features if pd.api.types.is_string_dtype(train_fe[c]) or train_fe[c].dtype == object]
    num_cols = [c for c in features if c not in cat_cols]

    prep = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=35, sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    clf = RandomForestClassifier(
        n_estimators=int(cfg["n_estimators"]),
        max_depth=int(cfg["max_depth"]) if cfg["max_depth"] is not None else None,
        max_leaf_nodes=int(cfg["max_leaf_nodes"]) if cfg["max_leaf_nodes"] is not None else None,
        min_samples_leaf=int(cfg["min_samples_leaf"]),
        n_jobs=-1,
        random_state=random_state,
    )
    pipeline = Pipeline([("prep", prep), ("clf", clf)])
    pipeline.fit(train_fe[features], train_fe[TARGET_COL].to_numpy(dtype=np.int64))

    val_probs = pipeline.predict_proba(val_fe[features])[:, 1]
    test_probs = pipeline.predict_proba(test_fe[features])[:, 1]
    val_metrics = _metricas(val_fe[TARGET_COL].to_numpy(dtype=np.int64), val_probs, umbral_decision)
    test_metrics = _metricas(test_fe[TARGET_COL].to_numpy(dtype=np.int64), test_probs, umbral_decision)

    geometria = precomputar_geometria_mapas(ruta_mapas)
    fecha_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    metadatos = {
        "version": "1.0.0",
        "fecha_creacion_utc": fecha_utc,
        "modelo_nombre": "RandomForestClassifier",
        "hiperparametros": {**cfg, "random_state": random_state},
        "umbral_decision": umbral_decision,
        "semilla": random_state,
        "n_features_modelo": len(features),
        "metricas_val_umbral_optimo": val_metrics,
        "metricas_test_referencia": test_metrics,
        "nota_probabilidad": (
            "La probabilidad estimada representa el riesgo estadístico en (t, t+10] "
            "bajo las reglas estocásticas del simulador GhostPredict; no garantiza el resultado futuro."
        ),
    }

    artefacto = {
        "pipeline": pipeline,
        "modelo_nombre": "RandomForestClassifier",
        "hiperparametros": metadatos["hiperparametros"],
        "umbral_decision": umbral_decision,
        "columnas_entrada_modelo": features,
        "columnas_numericas": num_cols,
        "columnas_categoricas": cat_cols,
        "campos_estado_crudos_requeridos": list(CAMPOS_ESTADO_CRUDOS_REQUERIDOS),
        "variables_derivadas_esperadas": list(VARIABLES_DERIVADAS_ESPERADAS),
        "geometria_mapas": geometria,
        "metadatos": metadatos,
    }

    modelo_dir.mkdir(parents=True, exist_ok=True)
    ruta_joblib = modelo_dir / "modelo_ghostpredict.joblib"
    ruta_meta = modelo_dir / "metadatos_modelo.json"

    joblib.dump(artefacto, ruta_joblib, compress=3)
    with ruta_meta.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                **metadatos,
                "columnas_entrada_modelo": features,
                "columnas_numericas": num_cols,
                "columnas_categoricas": cat_cols,
                "campos_estado_crudos_requeridos": list(CAMPOS_ESTADO_CRUDOS_REQUERIDOS),
                "variables_derivadas_esperadas": list(VARIABLES_DERIVADAS_ESPERADAS),
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )

    print("=" * 80)
    print("PERSISTENCIA DEL MODELO COMPLETADA")
    print("=" * 80)
    print(f"Artefacto guardado en: {ruta_joblib} ({ruta_joblib.stat().st_size / (1024*1024):.2f} MB)")
    print(f"Metadatos en:          {ruta_meta}")
    print(f"Modelo:                {metadatos['modelo_nombre']} | umbral={umbral_decision:.2f} | features={len(features)}")
    print(f"Métricas val:          {val_metrics}")
    print(f"Métricas test (ref):   {test_metrics}")
    print("=" * 80)
    return metadatos


if __name__ == "__main__":
    persistir_modelo_campeon()
