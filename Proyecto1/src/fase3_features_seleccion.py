"""Fase 3 de GhostPredict: ingeniería de características espaciales (Manhattan vs BFS),
selección de características sin fuga temporal y comparación experimental en train/val.

Parte de data/procesado/train.csv, val.csv, test.csv (y particiones_partida_id.json)
junto con GhostPredict_Estudiantes/maze_layouts.json sin modificar los
archivos originales ni utilizar test para tomar decisiones.

Salidas generadas:
    - data/procesado/train_fe.csv
    - data/procesado/val_fe.csv
    - data/procesado/test_fe.csv
    - artifacts/fase3/reporte_fase3_features.md
    - artifacts/fase3/resumen_fase3.json
    - artifacts/fase3/importancia_features_train.csv
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE: int = 42
FANTASMAS: tuple[str, ...] = ("blinky", "pinky", "inky", "clyde")

# Columnas estrictamente excluidas del modelado por fuga temporal, IDs o ruido sintético.
EXCLUIDAS_FUGA_FUTURA: tuple[str, ...] = (
    "turnos_finales",
    "puntuacion_final",
    "vidas_finales",
    "resultado_final",
)
EXCLUIDAS_IDENTIFICADORES: tuple[str, ...] = (
    "partida_id",
    "codigo_sesion",
    "semilla_simulacion",
)
EXCLUIDAS_METADATOS_SINTETICOS: tuple[str, ...] = (
    "tema_visual",
    "volumen",
    "resolucion",
    "control",
    "ruido_aleatorio",
    "idioma",
)
EXCLUIDAS_REEMPLAZADAS_O_CONSTANTES: tuple[str, ...] = (
    "vidas_iniciales",
    "ev_acum_victoria",
    "ev_turno_victoria",
    "dist_comida",
    "dist_pildora",
    "ev_ultimo_turno_evento",
)
COLUMNA_OBJETIVO: str = "pierde_vida"

# Pares con colinealidad casi perfecta (|r| >= 0.99 en EDA Fase 2) a podar en selección.
REDUNDANTES_EXACTAS_A_PODAR: tuple[str, ...] = (
    "ev_acum_muerte",  # r = -1.0000 con vidas
    "ev_acum_puntos",  # r = +1.0000 con puntuacion
    "ev_acum_poder",   # r = -1.0000 con pildoras_restantes
    "ev_acum_comida",  # r = -0.9985 con comida_restante
)


def precomputar_geometria_mapas(ruta_json: Path) -> dict[str, Any]:
    """Precalcula matrices de distancia BFS entre todas las celdas transitables de cada mapa."""
    if not ruta_json.is_file():
        raise FileNotFoundError(f"No se encontró maze_layouts.json en: {ruta_json}")

    with ruta_json.open("r", encoding="utf-8") as fh:
        maze = json.load(fh)

    geometria: dict[str, Any] = {}
    for mapa in maze["mapas"]:
        mapa_id = str(mapa["mapa_id"]).strip().upper()
        ancho = int(mapa["ancho"])
        alto = int(mapa["alto"])
        filas = mapa["filas"]

        cell_id_grid = np.full((alto, ancho), -1, dtype=np.int32)
        neighbor_grid = np.full((alto, ancho), -1, dtype=np.int32)
        celdas: list[tuple[int, int]] = []

        for y, fila in enumerate(filas):
            for x, ch in enumerate(fila):
                if ch == ".":
                    cell_id_grid[y, x] = len(celdas)
                    celdas.append((x, y))

        n_celdas = len(celdas)
        celdas_set = set(celdas)
        bfs_matrix = np.full((n_celdas, n_celdas), np.nan, dtype=np.float64)

        for src_id, (sx, sy) in enumerate(celdas):
            vecinos_validos = 0
            for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                if (sx + dx, sy + dy) in celdas_set:
                    vecinos_validos += 1
            neighbor_grid[sy, sx] = vecinos_validos

            dist_arr = np.full(n_celdas, np.nan, dtype=np.float64)
            dist_arr[src_id] = 0.0
            cola: deque[tuple[int, int]] = deque([(sx, sy)])
            while cola:
                cx, cy = cola.popleft()
                d_actual = dist_arr[cell_id_grid[cy, cx]]
                for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                    nx, ny = cx + dx, cy + dy
                    if 0 <= nx < ancho and 0 <= ny < alto:
                        nid = cell_id_grid[ny, nx]
                        if nid != -1 and np.isnan(dist_arr[nid]):
                            dist_arr[nid] = d_actual + 1.0
                            cola.append((nx, ny))
            bfs_matrix[src_id, :] = dist_arr

        no_comida = (
            {tuple(mapa["inicio_pacman"])}
            | {tuple(pos) for pos in mapa["inicio_fantasmas"].values()}
            | {tuple(p) for p in mapa["pildoras"]}
        )
        comida_inicial = len(celdas_set - no_comida)

        geometria[mapa_id] = {
            "ancho": ancho,
            "alto": alto,
            "cell_id_grid": cell_id_grid,
            "neighbor_grid": neighbor_grid,
            "bfs_matrix": bfs_matrix,
            "comida_inicial": comida_inicial,
            "conexo": bool(not np.isnan(bfs_matrix).any()),
        }

    return geometria


def _lookup_bfs_vectorizado(
    mapa_ids: pd.Series,
    px: pd.Series,
    py: pd.Series,
    gx: pd.Series,
    gy: pd.Series,
    geometria: dict[str, Any],
) -> np.ndarray:
    """Obtiene distancias BFS vectorizadas para pares (px, py)-(gx, gy); NaN si falta coord o no hay camino."""
    n = len(mapa_ids)
    out = np.full(n, np.nan, dtype=np.float64)

    valid_base = (
        mapa_ids.notna().to_numpy()
        & px.notna().to_numpy()
        & py.notna().to_numpy()
        & gx.notna().to_numpy()
        & gy.notna().to_numpy()
    )
    if not valid_base.any():
        return out

    px_arr = px.fillna(-1).to_numpy(dtype=np.int64)
    py_arr = py.fillna(-1).to_numpy(dtype=np.int64)
    gx_arr = gx.fillna(-1).to_numpy(dtype=np.int64)
    gy_arr = gy.fillna(-1).to_numpy(dtype=np.int64)
    m_arr = mapa_ids.astype(str).to_numpy()

    for mid, geo in geometria.items():
        mask = valid_base & (m_arr == mid)
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        ancho, alto = geo["ancho"], geo["alto"]
        x1, y1 = px_arr[idx], py_arr[idx]
        x2, y2 = gx_arr[idx], gy_arr[idx]

        en_rango = (
            (x1 >= 0) & (x1 < ancho) & (y1 >= 0) & (y1 < alto)
            & (x2 >= 0) & (x2 < ancho) & (y2 >= 0) & (y2 < alto)
        )
        if not en_rango.any():
            continue

        idx_r = idx[en_rango]
        cgrid = geo["cell_id_grid"]
        cid1 = cgrid[y1[en_rango], x1[en_rango]]
        cid2 = cgrid[y2[en_rango], x2[en_rango]]
        transitables = (cid1 >= 0) & (cid2 >= 0)
        if transitables.any():
            out[idx_r[transitables]] = geo["bfs_matrix"][cid1[transitables], cid2[transitables]]

    return out


def _lookup_vecinos_vectorizado(
    mapa_ids: pd.Series,
    px: pd.Series,
    py: pd.Series,
    geometria: dict[str, Any],
) -> np.ndarray:
    """Obtiene el número de vecinos transitables (1..4) en la celda de Pac-Man."""
    n = len(mapa_ids)
    out = np.full(n, np.nan, dtype=np.float64)
    valid_base = mapa_ids.notna().to_numpy() & px.notna().to_numpy() & py.notna().to_numpy()
    if not valid_base.any():
        return out

    px_arr = px.fillna(-1).to_numpy(dtype=np.int64)
    py_arr = py.fillna(-1).to_numpy(dtype=np.int64)
    m_arr = mapa_ids.astype(str).to_numpy()

    for mid, geo in geometria.items():
        mask = valid_base & (m_arr == mid)
        if not mask.any():
            continue
        idx = np.where(mask)[0]
        x, y = px_arr[idx], py_arr[idx]
        en_rango = (x >= 0) & (x < geo["ancho"]) & (y >= 0) & (y < geo["alto"])
        if not en_rango.any():
            continue
        ng = geo["neighbor_grid"][y[en_rango], x[en_rango]]
        trans = ng >= 0
        if trans.any():
            out[idx[en_rango][trans]] = ng[trans].astype(np.float64)

    return out


def _nan_reduce_filas(arr: np.ndarray, func: Any) -> np.ndarray:
    """Aplica `func(..., axis=1)` solo en filas con al menos un valor no-NaN; las demás quedan en NaN."""
    out = np.full(arr.shape[0], np.nan, dtype=np.float64)
    filas_validas = ~np.isnan(arr).all(axis=1)
    if filas_validas.any():
        out[filas_validas] = func(arr[filas_validas], axis=1)
    return out


def _nanmin_seguro(arr: np.ndarray) -> np.ndarray:
    """Calcula `np.nanmin` por fila sin emitir RuntimeWarning cuando toda la fila es NaN."""
    return _nan_reduce_filas(arr, np.nanmin)


def _nanmean_seguro(arr: np.ndarray) -> np.ndarray:
    """Calcula `np.nanmean` por fila sin emitir RuntimeWarning cuando toda la fila es NaN."""
    return _nan_reduce_filas(arr, np.nanmean)


def construir_features(df: pd.DataFrame, geometria: dict[str, Any]) -> pd.DataFrame:
    """Transformación determinista y sin fuga de características aplicada igual en train/val/test/inferencia.

    Nota sobre manejo de coordenadas faltantes o sin camino:
        Si Pac-Man o algún fantasma carece de coordenada válida (NA) o cae fuera de
        celda transitable, tanto `dist_manhattan_*` como `dist_bfs_*` se asignan a `NaN`
        para evitar centinelas artificiales que sesguen correlaciones e imputación posterior.
    """
    out = df.copy()

    # 1. Distancias espaciales Manhattan y BFS por cada uno de los 4 fantasmas
    cols_bfs: list[str] = []
    cols_man: list[str] = []
    for g in FANTASMAS:
        gx = out[f"ghost_x_{g}"]
        gy = out[f"ghost_y_{g}"]
        valid_xy = out["pacman_x"].notna() & out["pacman_y"].notna() & gx.notna() & gy.notna()

        man = np.full(len(out), np.nan, dtype=np.float64)
        man[valid_xy.to_numpy()] = (
            np.abs(out.loc[valid_xy, "pacman_x"].to_numpy(dtype=np.float64) - gx.loc[valid_xy].to_numpy(dtype=np.float64))
            + np.abs(out.loc[valid_xy, "pacman_y"].to_numpy(dtype=np.float64) - gy.loc[valid_xy].to_numpy(dtype=np.float64))
        )
        bfs = _lookup_bfs_vectorizado(out["mapa_id"], out["pacman_x"], out["pacman_y"], gx, gy, geometria)

        # Mantener consistencia estricta: si BFS es NaN (ej. coordenada fuera de celda '.'), Manhattan también NaN
        man = np.where(np.isnan(bfs), np.nan, man)

        c_man = f"dist_manhattan_{g}"
        c_bfs = f"dist_bfs_{g}"
        c_brecha = f"brecha_pared_{g}"
        out[c_man] = man
        out[c_bfs] = bfs
        out[c_brecha] = bfs - man
        cols_man.append(c_man)
        cols_bfs.append(c_bfs)

    # 2. Agregados espaciales considerando vulnerabilidad ('normal' vs 'vulnerable')
    bfs_mat = out[cols_bfs].to_numpy(dtype=np.float64)
    man_mat = out[cols_man].to_numpy(dtype=np.float64)
    normal_mask = np.column_stack(
        [(out[f"estado_fantasma_{g}"].astype(str) == "normal").to_numpy() for g in FANTASMAS]
    )
    vuln_mask = np.column_stack(
        [(out[f"estado_fantasma_{g}"].astype(str) == "vulnerable").to_numpy() for g in FANTASMAS]
    )

    bfs_normales = np.where(normal_mask, bfs_mat, np.nan)
    bfs_vulnerables = np.where(vuln_mask, bfs_mat, np.nan)

    out["dist_bfs_min_todos"] = _nanmin_seguro(bfs_mat)
    out["dist_manhattan_min_todos"] = _nanmin_seguro(man_mat)
    out["dist_bfs_media_todos"] = _nanmean_seguro(bfs_mat)
    out["dist_bfs_min_normal"] = _nanmin_seguro(bfs_normales)
    out["dist_bfs_min_vulnerable"] = _nanmin_seguro(bfs_vulnerables)

    out["brecha_pared_min_todos"] = out["dist_bfs_min_todos"] - out["dist_manhattan_min_todos"]
    out["num_fantasmas_normales"] = normal_mask.sum(axis=1).astype(np.int64)
    out["fantasmas_normales_cercanos_4"] = ((bfs_normales <= 4.0) & ~np.isnan(bfs_normales)).sum(axis=1).astype(np.int64)
    out["fantasmas_normales_cercanos_6"] = ((bfs_normales <= 6.0) & ~np.isnan(bfs_normales)).sum(axis=1).astype(np.int64)
    out["dif_bfs_vs_registrada"] = out["dist_bfs_min_todos"] - out["dist_min_registrada"].astype("float64")

    # 3. Topología del laberinto en la posición actual de Pac-Man
    vecinos = _lookup_vecinos_vectorizado(out["mapa_id"], out["pacman_x"], out["pacman_y"], geometria)
    out["vecinos_transitables_mapa"] = vecinos
    out["en_callejon_sin_salida"] = np.where(np.isnan(vecinos), np.nan, (vecinos == 1.0).astype(np.float64))
    out["en_corredor"] = np.where(np.isnan(vecinos), np.nan, (vecinos == 2.0).astype(np.float64))
    out["en_interseccion"] = np.where(np.isnan(vecinos), np.nan, (vecinos >= 3.0).astype(np.float64))

    # 4. Recursos, manejo limpio de -1 e historia de eventos hasta t
    comida_ini = out["mapa_id"].map({k: v["comida_inicial"] for k, v in geometria.items()}).astype("float64")
    out["prop_comida_restante"] = out["comida_restante"].astype("float64") / comida_ini

    dc = out["dist_comida"].astype("float64")
    dp = out["dist_pildora"].astype("float64")
    out["sin_comida"] = np.where(dc.isna(), np.nan, (dc == -1.0).astype(np.float64))
    out["sin_pildoras"] = np.where(dp.isna(), np.nan, (dp == -1.0).astype(np.float64))
    out["dist_comida_pos"] = np.where(dc == -1.0, np.nan, dc)
    out["dist_pildora_pos"] = np.where(dp == -1.0, np.nan, dp)

    turnos_denom = np.maximum(out["turno"].to_numpy(dtype=np.float64), 1.0)
    ult_ev = out["ev_ultimo_turno_evento"].to_numpy(dtype=np.float64)
    turno_arr = out["turno"].to_numpy(dtype=np.float64)
    out["turnos_desde_ultimo_evento"] = np.where(np.isnan(ult_ev), turno_arr, turno_arr - ult_ev)
    out["tasa_comida_por_turno"] = out["ev_acum_comida"].to_numpy(dtype=np.float64) / turnos_denom
    out["tasa_muertes_por_turno"] = out["ev_acum_muerte"].to_numpy(dtype=np.float64) / turnos_denom

    return out


def comparar_manhattan_vs_bfs(train_fe: pd.DataFrame) -> dict[str, Any]:
    """Calcula comparación cuantitativa entre distancias Manhattan y BFS sobre train."""
    filas: list[dict[str, Any]] = []
    pares = [(g, f"dist_manhattan_{g}", f"dist_bfs_{g}") for g in FANTASMAS] + [
        ("min_todos", "dist_manhattan_min_todos", "dist_bfs_min_todos")
    ]
    y = train_fe[COLUMNA_OBJETIVO].astype(np.float64)

    for nombre, col_m, col_b in pares:
        valido = train_fe[col_m].notna() & train_fe[col_b].notna()
        m = train_fe.loc[valido, col_m]
        b = train_fe.loc[valido, col_b]
        diff = b - m
        filas.append(
            {
                "entidad": nombre,
                "n_validos": int(valido.sum()),
                "n_nan": int((~valido).sum()),
                "manhattan_media": round(float(m.mean()), 4),
                "bfs_media": round(float(b.mean()), 4),
                "brecha_media_bfs_menos_man": round(float(diff.mean()), 4),
                "brecha_max": round(float(diff.max()), 4),
                "pct_subestimada_por_manhattan": round(float((diff > 0).mean() * 100), 2),
                "corr_manhattan_target": round(float(m.corr(y.loc[valido])), 4),
                "corr_bfs_target": round(float(b.corr(y.loc[valido])), 4),
            }
        )

    reg_valid = train_fe["dist_bfs_min_todos"].notna() & train_fe["dist_min_registrada"].notna()
    discrep = train_fe.loc[reg_valid, "dist_bfs_min_todos"] - train_fe.loc[reg_valid, "dist_min_registrada"].astype(float)
    return {
        "tabla_comparativa": filas,
        "validacion_bfs_vs_dist_min_registrada": {
            "n_validos": int(reg_valid.sum()),
            "pct_coincidencia_exacta": round(float((discrep == 0).mean() * 100), 2),
            "n_discrepancias_medicion_alterada": int((discrep != 0).sum()),
            "corr_dist_min_registrada_target": round(
                float(train_fe.loc[reg_valid, "dist_min_registrada"].astype(float).corr(y.loc[reg_valid])), 4
            ),
            "corr_dist_bfs_min_todos_target": round(
                float(train_fe.loc[reg_valid, "dist_bfs_min_todos"].corr(y.loc[reg_valid])), 4
            ),
        },
    }


def clasificar_columnas(df_fe: pd.DataFrame) -> dict[str, list[str]]:
    """Clasifica explícitamente todas las columnas en válidas candidatas vs excluidas."""
    excluidas_set = (
        set(EXCLUIDAS_FUGA_FUTURA)
        | set(EXCLUIDAS_IDENTIFICADORES)
        | set(EXCLUIDAS_METADATOS_SINTETICOS)
        | set(EXCLUIDAS_REEMPLAZADAS_O_CONSTANTES)
        | {COLUMNA_OBJETIVO}
    )
    candidatas = [c for c in df_fe.columns if c not in excluidas_set]
    cat_cols = [c for c in candidatas if pd.api.types.is_string_dtype(df_fe[c]) or df_fe[c].dtype == object]
    num_cols = [c for c in candidatas if c not in cat_cols]

    return {
        "candidatas_todas": candidatas,
        "candidatas_numericas": num_cols,
        "candidatas_categoricas": cat_cols,
        "excluidas_fuga_futura": list(EXCLUIDAS_FUGA_FUTURA),
        "excluidas_identificadores": list(EXCLUIDAS_IDENTIFICADORES),
        "excluidas_metadatos_sinteticos": list(EXCLUIDAS_METADATOS_SINTETICOS),
        "excluidas_reemplazadas_o_constantes": list(EXCLUIDAS_REEMPLAZADAS_O_CONSTANTES),
    }


def _crear_pipeline(num_cols: list[str], cat_cols: list[str], modelo: Any) -> Pipeline:
    """Construye Pipeline con preprocesador ajustado exclusivamente dentro de cada fold/train."""
    pre = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )
    return Pipeline([("prep", pre), ("clf", modelo)])


def evaluar_modelo_cv_y_val(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    features: list[str],
    nombre_modelo: str,
    fabrica_modelo: Any,
) -> dict[str, Any]:
    """Evalúa un conjunto de features con StratifiedGroupKFold(5) en train y en val (sin tocar test)."""
    cat_cols = [c for c in features if pd.api.types.is_string_dtype(train_df[c]) or train_df[c].dtype == object]
    num_cols = [c for c in features if c not in cat_cols]

    X_train = train_df[features]
    y_train = train_df[COLUMNA_OBJETIVO].to_numpy(dtype=np.int64)
    groups = train_df["partida_id"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=5)
    fold_metrics: list[dict[str, float]] = []

    for tr_idx, va_idx in cv.split(X_train, y_train, groups=groups):
        pipe = _crear_pipeline(num_cols, cat_cols, fabrica_modelo())
        pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        probs = pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
        preds = (probs >= 0.5).astype(np.int64)
        fold_metrics.append(
            {
                "roc_auc": float(roc_auc_score(y_train[va_idx], probs)),
                "pr_auc": float(average_precision_score(y_train[va_idx], probs)),
                "f1": float(f1_score(y_train[va_idx], preds)),
                "accuracy": float(accuracy_score(y_train[va_idx], preds)),
            }
        )

    cv_mean = {k: round(float(np.mean([m[k] for m in fold_metrics])), 4) for k in fold_metrics[0]}
    cv_std = {k: round(float(np.std([m[k] for m in fold_metrics])), 4) for k in fold_metrics[0]}

    # Ajuste final en todo train y evaluación en val (nunca test)
    pipe_final = _crear_pipeline(num_cols, cat_cols, fabrica_modelo())
    pipe_final.fit(X_train, y_train)
    val_probs = pipe_final.predict_proba(val_df[features])[:, 1]
    val_preds = (val_probs >= 0.5).astype(np.int64)
    y_val = val_df[COLUMNA_OBJETIVO].to_numpy(dtype=np.int64)

    val_metrics = {
        "roc_auc": round(float(roc_auc_score(y_val, val_probs)), 4),
        "pr_auc": round(float(average_precision_score(y_val, val_probs)), 4),
        "f1": round(float(f1_score(y_val, val_preds)), 4),
        "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
    }

    return {
        "modelo": nombre_modelo,
        "num_features_entrada": len(features),
        "cv_train_mean": cv_mean,
        "cv_train_std": cv_std,
        "val_metrics": val_metrics,
    }


def seleccionar_features_en_train(
    train_fe: pd.DataFrame,
    candidatas: list[str],
) -> tuple[list[str], pd.DataFrame, dict[str, Any]]:
    """Calcula importancia (RF + Mutual Information) exclusivamente en train y selecciona subconjunto."""
    candidatas_sin_exactas = [c for c in candidatas if c not in REDUNDANTES_EXACTAS_A_PODAR]

    cat_cols = [c for c in candidatas_sin_exactas if pd.api.types.is_string_dtype(train_fe[c]) or train_fe[c].dtype == object]
    num_cols = [c for c in candidatas_sin_exactas if c not in cat_cols]

    X_train = train_fe[candidatas_sin_exactas]
    y_train = train_fe[COLUMNA_OBJETIVO].to_numpy(dtype=np.int64)

    pipe = _crear_pipeline(
        num_cols,
        cat_cols,
        RandomForestClassifier(
            n_estimators=100,
            max_depth=14,
            min_samples_leaf=10,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    )
    pipe.fit(X_train, y_train)

    # Extraer nombres transformados y agrupar importancias por variable original
    prep: ColumnTransformer = pipe.named_steps["prep"]
    ohe: OneHotEncoder = prep.named_transformers_["cat"].named_steps["ohe"]
    ohe_names = list(ohe.get_feature_names_out(cat_cols))
    nombres_trans = num_cols + ohe_names

    # Mapear cada columna transformada a su feature original
    origen: list[str] = list(num_cols)
    for cat_c, cats in zip(cat_cols, ohe.categories_):
        origen.extend([cat_c] * len(cats))

    rf_imp = pipe.named_steps["clf"].feature_importances_
    X_trans = prep.transform(X_train)

    # Mutual Information sobre una muestra estratificada determinista de train para eficiencia
    rng = np.random.default_rng(RANDOM_STATE)
    idx_mi = rng.choice(len(y_train), size=min(30000, len(y_train)), replace=False)
    mi_vals = mutual_info_classif(
        X_trans[idx_mi],
        y_train[idx_mi],
        discrete_features=[i >= len(num_cols) for i in range(len(nombres_trans))],
        random_state=RANDOM_STATE,
    )

    df_imp_trans = pd.DataFrame(
        {"feature_original": origen, "rf_importance": rf_imp, "mutual_info": mi_vals}
    )
    df_imp = (
        df_imp_trans.groupby("feature_original", as_index=False)
        .agg(rf_importance=("rf_importance", "sum"), mutual_info=("mutual_info", "max"))
        .sort_values(["rf_importance", "mutual_info"], ascending=False)
        .reset_index(drop=True)
    )
    df_imp["tipo"] = np.where(df_imp["feature_original"].isin(cat_cols), "categorica", "numerica")

    # Selección: conservar variables con rf_importance >= 0.005 o mutual_info >= 0.015 (criterio combinado en train)
    df_imp["seleccionada"] = (df_imp["rf_importance"] >= 0.005) | (df_imp["mutual_info"] >= 0.015)
    seleccionadas = df_imp.loc[df_imp["seleccionada"], "feature_original"].tolist()
    descartadas_baja = df_imp.loc[~df_imp["seleccionada"], "feature_original"].tolist()

    resumen_sel = {
        "candidatas_iniciales": len(candidatas),
        "podadas_redundancia_exacta": list(REDUNDANTES_EXACTAS_A_PODAR),
        "candidatas_evaluadas_en_train": len(candidatas_sin_exactas),
        "criterio_seleccion": "rf_importance >= 0.005 OR mutual_info >= 0.015 (ajustado solo en train)",
        "cantidad_seleccionadas": len(seleccionadas),
        "features_seleccionadas": seleccionadas,
        "descartadas_baja_utilidad": descartadas_baja,
    }
    return seleccionadas, df_imp, resumen_sel


def generar_reporte_markdown(resumen: dict[str, Any], df_imp: pd.DataFrame) -> str:
    """Genera reporte Markdown completo de Fase 3."""
    lineas = [
        "# Reporte de Fase 3 — Ingeniería y Selección de Características (`GhostPredict`)",
        "",
        "> **Regla anti-fuga:** Toda selección, imputación, codificación y ajuste se realizó **exclusivamente en `train`** (CV `StratifiedGroupKFold` por `partida_id`) con evaluación auxiliar en `val`. El conjunto `test` no fue utilizado en ninguna decisión.",
        "",
        "## 1. Comparación cuantitativa: Distancia Manhattan vs. BFS (en `train`)",
        "",
        "| Entidad | Válidos | NaN | Manhattan media | BFS media | Brecha media (BFS − Man) | Brecha máx. | % subestimada por Manhattan | Corr. Manhattan | Corr. BFS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in resumen["manhattan_vs_bfs"]["tabla_comparativa"]:
        lineas.append(
            f"| `{r['entidad']}` | {r['n_validos']:,} | {r['n_nan']:,} | {r['manhattan_media']:.3f} | "
            f"{r['bfs_media']:.3f} | +{r['brecha_media_bfs_menos_man']:.3f} | {r['brecha_max']:.0f} | "
            f"{r['pct_subestimada_por_manhattan']:.2f}% | {r['corr_manhattan_target']:+.4f} | {r['corr_bfs_target']:+.4f} |"
        )

    val_reg = resumen["manhattan_vs_bfs"]["validacion_bfs_vs_dist_min_registrada"]
    lineas.extend(
        [
            "",
            f"- **Validación contra `dist_min_registrada` del simulador:** coincidencia exacta en **{val_reg['pct_coincidencia_exacta']}%** ({val_reg['n_discrepancias_medicion_alterada']:,} discrepancias corresponden al ruido de medición alterada del simulador; correlación con objetivo: `dist_bfs_min_todos` = `{val_reg['corr_dist_bfs_min_todos_target']:+.4f}` vs `dist_min_registrada` = `{val_reg['corr_dist_min_registrada_target']:+.4f}`).",
            "- **Manejo de coordenadas inválidas (`NA`):** cuando Pac-Man o un fantasma tiene coordenada faltante/fuera de celda `.`, ambas distancias (`Manhattan` y `BFS`) quedan como `NaN` para imputación mediana exclusiva en `train`.",
            "",
            "## 2. Inventario de variables nuevas y exclusiones",
            "",
            f"- **Variables excluidas por fuga futura:** `{resumen['clasificacion_columnas']['excluidas_fuga_futura']}`",
            f"- **Variables excluidas por identificadores:** `{resumen['clasificacion_columnas']['excluidas_identificadores']}`",
            f"- **Variables excluidas por metadatos sintéticos sin efecto:** `{resumen['clasificacion_columnas']['excluidas_metadatos_sinteticos']}`",
            f"- **Variables excluidas por reemplazo o varianza cero:** `{resumen['clasificacion_columnas']['excluidas_reemplazadas_o_constantes']}`",
            f"- **Variables podadas por colinealidad `|r| >= 0.99`:** `{resumen['seleccion']['podadas_redundancia_exacta']}`",
            "",
            "### Top 20 características según importancia en `train` (Random Forest + Mutual Information)",
            "",
            "| Feature | Tipo | RF Importance | Mutual Info | Seleccionada |",
            "|---|---|---:|---:|:---:|",
        ]
    )
    for row in df_imp.head(20).itertuples():
        mark = "Sí" if row.seleccionada else "No"
        lineas.append(
            f"| `{row.feature_original}` | {row.tipo} | {row.rf_importance:.4f} | {row.mutual_info:.4f} | {mark} |"
        )

    lineas.extend(
        [
            "",
            f"- **Total seleccionadas:** {resumen['seleccion']['cantidad_seleccionadas']} de {resumen['seleccion']['candidatas_evaluadas_en_train']} evaluadas ({len(resumen['seleccion']['descartadas_baja_utilidad'])} descartadas por baja utilidad).",
            f"- **Descartadas por baja utilidad:** `{resumen['seleccion']['descartadas_baja_utilidad']}`",
            "",
            "## 3. Comparación experimental: Todas las variables válidas vs. Selección de características",
            "",
            "| Modelo y configuración | N.º features | CV Train ROC-AUC | CV Train PR-AUC | CV Train F1 | Val ROC-AUC | Val PR-AUC | Val F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for exp in resumen["experimentos"]:
        cm = exp["cv_train_mean"]
        vm = exp["val_metrics"]
        lineas.append(
            f"| {exp['modelo']} | {exp['num_features_entrada']} | {cm['roc_auc']:.4f} | {cm['pr_auc']:.4f} | {cm['f1']:.4f} | "
            f"{vm['roc_auc']:.4f} | {vm['pr_auc']:.4f} | {vm['f1']:.4f} |"
        )
    lineas.append("")
    return "\n".join(lineas)


def imprimir_resumen_consola(resumen: dict[str, Any], df_imp: pd.DataFrame) -> None:
    """Imprime un resumen estructurado en consola."""
    print("=" * 84)
    print("GHOSTPREDICT — FASE 3: INGENIERÍA DE CARACTERÍSTICAS Y SELECCIÓN (SIN FUGA)")
    print("=" * 84)
    print("Comparación Manhattan vs BFS (train):")
    for r in resumen["manhattan_vs_bfs"]["tabla_comparativa"]:
        print(
            f"  - {r['entidad']:10s} | valid={r['n_validos']:,} | Man={r['manhattan_media']:.2f} | "
            f"BFS={r['bfs_media']:.2f} | brecha=+{r['brecha_media_bfs_menos_man']:.2f} ({r['pct_subestimada_por_manhattan']:.1f}% subest.) | "
            f"r_Man={r['corr_manhattan_target']:+.4f} vs r_BFS={r['corr_bfs_target']:+.4f}"
        )
    vr = resumen["manhattan_vs_bfs"]["validacion_bfs_vs_dist_min_registrada"]
    print(f"  * Coincidencia BFS vs dist_min_registrada: {vr['pct_coincidencia_exacta']}% | r_BFS={vr['corr_dist_bfs_min_todos_target']:+.4f} vs r_reg={vr['corr_dist_min_registrada_target']:+.4f}")
    print("-" * 84)
    sel = resumen["seleccion"]
    print(f"Candidatas válidas: {sel['candidatas_iniciales']} -> sin colineales: {sel['candidatas_evaluadas_en_train']} -> seleccionadas: {sel['cantidad_seleccionadas']}")
    print("Top 12 features en train:")
    for row in df_imp.head(12).itertuples():
        print(f"  {row.feature_original:30s} | RF={row.rf_importance:.4f} | MI={row.mutual_info:.4f} | sel={row.seleccionada}")
    print("-" * 84)
    print("Comparación experimental (StratifiedGroupKFold 5-fold en train + evaluación en val):")
    for exp in resumen["experimentos"]:
        cm, vm = exp["cv_train_mean"], exp["val_metrics"]
        print(
            f"  - {exp['modelo']:42s} ({exp['num_features_entrada']:2d} feats) | "
            f"CV AUC={cm['roc_auc']:.4f} PR={cm['pr_auc']:.4f} F1={cm['f1']:.4f} | "
            f"VAL AUC={vm['roc_auc']:.4f} PR={vm['pr_auc']:.4f} F1={vm['f1']:.4f}"
        )
    print("=" * 84)


def ejecutar_fase3(
    data_dir: Path = Path("data/procesado"),
    ruta_mapas: Path = Path("GhostPredict_Estudiantes/maze_layouts.json"),
    artifacts_dir: Path = Path("artifacts/fase3"),
) -> dict[str, Any]:
    """Ejecuta la Fase 3 completa y persiste datasets enriquecidos y reportes."""
    train_df = pd.read_csv(data_dir / "train.csv", encoding="utf-8", low_memory=False)
    val_df = pd.read_csv(data_dir / "val.csv", encoding="utf-8", low_memory=False)
    test_df = pd.read_csv(data_dir / "test.csv", encoding="utf-8", low_memory=False)

    geometria = precomputar_geometria_mapas(ruta_mapas)

    # Aplicar exactamente la misma función determinista de ingeniería de características
    train_fe = construir_features(train_df, geometria)
    val_fe = construir_features(val_df, geometria)
    test_fe = construir_features(test_df, geometria)

    # Verificación explícita de particiones disjuntas heredadas de Fase 2
    assert set(train_fe["partida_id"]).isdisjoint(set(val_fe["partida_id"]))
    assert set(train_fe["partida_id"]).isdisjoint(set(test_fe["partida_id"]))
    assert set(val_fe["partida_id"]).isdisjoint(set(test_fe["partida_id"]))

    comp_espacial = comparar_manhattan_vs_bfs(train_fe)
    clasif = clasificar_columnas(train_fe)
    todas_validas = clasif["candidatas_todas"]

    seleccionadas, df_imp, resumen_sel = seleccionar_features_en_train(train_fe, todas_validas)

    experimentos = [
        evaluar_modelo_cv_y_val(
            train_fe,
            val_fe,
            todas_validas,
            "DecisionTree (Todas las válidas)",
            lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=RANDOM_STATE),
        ),
        evaluar_modelo_cv_y_val(
            train_fe,
            val_fe,
            seleccionadas,
            "DecisionTree (Con selección)",
            lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, random_state=RANDOM_STATE),
        ),
        evaluar_modelo_cv_y_val(
            train_fe,
            val_fe,
            todas_validas,
            "RandomForest (Todas las válidas)",
            lambda: RandomForestClassifier(
                n_estimators=100,
                max_depth=14,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
        evaluar_modelo_cv_y_val(
            train_fe,
            val_fe,
            seleccionadas,
            "RandomForest (Con selección)",
            lambda: RandomForestClassifier(
                n_estimators=100,
                max_depth=14,
                min_samples_leaf=10,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        ),
    ]

    resumen = {
        "formas": {
            "train_fe": list(train_fe.shape),
            "val_fe": list(val_fe.shape),
            "test_fe": list(test_fe.shape),
        },
        "manhattan_vs_bfs": comp_espacial,
        "clasificacion_columnas": clasif,
        "seleccion": resumen_sel,
        "experimentos": experimentos,
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    train_fe.to_csv(data_dir / "train_fe.csv", index=False, encoding="utf-8")
    val_fe.to_csv(data_dir / "val_fe.csv", index=False, encoding="utf-8")
    test_fe.to_csv(data_dir / "test_fe.csv", index=False, encoding="utf-8")

    df_imp.to_csv(artifacts_dir / "importancia_features_train.csv", index=False, encoding="utf-8")
    with (artifacts_dir / "resumen_fase3.json").open("w", encoding="utf-8") as fh:
        json.dump(resumen, fh, ensure_ascii=False, indent=2)
    (artifacts_dir / "reporte_fase3_features.md").write_text(
        generar_reporte_markdown(resumen, df_imp), encoding="utf-8"
    )

    imprimir_resumen_consola(resumen, df_imp)
    return resumen


if __name__ == "__main__":
    ejecutar_fase3()
