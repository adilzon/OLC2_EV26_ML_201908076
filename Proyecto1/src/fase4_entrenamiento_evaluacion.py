"""Fase 4 de GhostPredict: entrenamiento de 3 modelos, 4 etapas experimentales,
búsqueda de hiperparámetros con CV agrupada, ajuste de umbral en val y evaluación final.

Restricciones garantizadas:
    - Usa particiones fijas y disjuntas por partida_id (artifacts/fase2/particiones_partida_id.json).
    - Ajusta imputación, escalado, codificación y ponderación exclusivamente dentro de train / cada fold.
    - No usa test para seleccionar modelos, hiperparámetros ni umbrales.
    - No modifica archivos originales de entrada.

Salidas generadas en artifacts/fase4/:
    - reporte_fase4_evaluacion.md
    - resumen_experimentos_fase4.json
    - tabla_4_etapas_3_modelos.csv
    - busqueda_hiperparametros.csv
    - errores_por_mapa_estrategia.csv
    - figuras/01_comparacion_4_etapas.png
    - figuras/02_matriz_confusion_y_errores.png
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE: int = 42
N_FOLDS_CV: int = 3
TARGET_COL: str = "pierde_vida"

EXCLUIDAS_PROHIBIDAS_Y_CONSTANTES: set[str] = {
    "partida_id",
    "codigo_sesion",
    "semilla_simulacion",
    "turnos_finales",
    "puntuacion_final",
    "vidas_finales",
    "resultado_final",
    "tema_visual",
    "volumen",
    "resolucion",
    "control",
    "ruido_aleatorio",
    "idioma",
    "vidas_iniciales",
    "ev_acum_victoria",
    "ev_turno_victoria",
    TARGET_COL,
}

REDUNDANTES_BASE_STAGE3: set[str] = {
    "ev_acum_muerte",
    "ev_acum_puntos",
    "ev_acum_poder",
    "ev_acum_comida",
}


def _crear_pipeline(
    df_ref: pd.DataFrame,
    features: list[str],
    modelo: Any,
    escalar_numericas: bool = False,
) -> Pipeline:
    """Construye Pipeline con imputación, codificación y escalado opcional ajustados solo en train/fold."""
    cat_cols = [c for c in features if pd.api.types.is_string_dtype(df_ref[c]) or df_ref[c].dtype == object]
    num_cols = [c for c in features if c not in cat_cols]

    num_steps: list[tuple[str, Any]] = [("imp", SimpleImputer(strategy="median"))]
    if escalar_numericas:
        num_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(("num", Pipeline(num_steps), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=35, sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )

    prep = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("prep", prep), ("clf", modelo)])


def _calcular_metricas(y_true: np.ndarray, probs: np.ndarray, umbral: float = 0.50) -> dict[str, Any]:
    """Calcula Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC y matriz de confusión."""
    preds = (probs >= umbral).astype(np.int64)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    try:
        auc = float(roc_auc_score(y_true, probs))
    except ValueError:
        auc = float("nan")
    try:
        pr_auc = float(average_precision_score(y_true, probs))
    except ValueError:
        pr_auc = float("nan")

    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def evaluar_modelo_cv_y_val(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    features: list[str],
    nombre_etapa: str,
    nombre_modelo: str,
    config_desc: dict[str, Any],
    fabrica_modelo: Any,
    escalar_numericas: bool,
) -> tuple[dict[str, Any], Pipeline, np.ndarray]:
    """Evalúa un modelo con StratifiedGroupKFold(N_FOLDS_CV) en train y luego en val (sin tocar test)."""
    X_train = train_df[features]
    y_train = train_df[TARGET_COL].to_numpy(dtype=np.int64)
    groups = train_df["partida_id"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=N_FOLDS_CV)
    fold_scores: list[dict[str, float]] = []

    t0_cv = time.perf_counter()
    for tr_idx, va_idx in cv.split(X_train, y_train, groups=groups):
        pipe_fold = _crear_pipeline(train_df, features, fabrica_modelo(), escalar_numericas)
        pipe_fold.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        probs_fold = pipe_fold.predict_proba(X_train.iloc[va_idx])[:, 1]
        m_fold = _calcular_metricas(y_train[va_idx], probs_fold, umbral=0.50)
        fold_scores.append({k: m_fold[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")})
    cv_time = time.perf_counter() - t0_cv

    cv_mean = {k: round(float(np.mean([f[k] for f in fold_scores])), 4) for k in fold_scores[0]}
    cv_std = {k: round(float(np.std([f[k] for f in fold_scores])), 4) for k in fold_scores[0]}

    t0_fit = time.perf_counter()
    pipe_final = _crear_pipeline(train_df, features, fabrica_modelo(), escalar_numericas)
    pipe_final.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0_fit

    y_val = val_df[TARGET_COL].to_numpy(dtype=np.int64)
    val_probs = pipe_final.predict_proba(val_df[features])[:, 1]
    val_metrics = _calcular_metricas(y_val, val_probs, umbral=0.50)

    registro = {
        "etapa": nombre_etapa,
        "modelo": nombre_modelo,
        "configuracion": config_desc,
        "random_state": RANDOM_STATE,
        "n_features": len(features),
        "cv_folds": N_FOLDS_CV,
        "tiempo_cv_seg": round(cv_time, 3),
        "tiempo_fit_train_seg": round(fit_time, 3),
        "cv_train_mean": cv_mean,
        "cv_train_std": cv_std,
        "val_metrics_050": val_metrics,
    }
    return registro, pipe_final, val_probs


def seleccionar_features_etapa3(train_limpio: pd.DataFrame, features_base: list[str]) -> list[str]:
    """Aplica selección cuantitativa en train sobre features base limpias (sin ingeniería de Fase 3)."""
    candidatas = [c for c in features_base if c not in REDUNDANTES_BASE_STAGE3]
    y_train = train_limpio[TARGET_COL].to_numpy(dtype=np.int64)

    pipe = _crear_pipeline(
        train_limpio,
        candidatas,
        RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=15,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        escalar_numericas=False,
    )
    pipe.fit(train_limpio[candidatas], y_train)

    prep: ColumnTransformer = pipe.named_steps["prep"]
    cat_cols = [c for c in candidatas if pd.api.types.is_string_dtype(train_limpio[c]) or train_limpio[c].dtype == object]
    num_cols = [c for c in candidatas if c not in cat_cols]

    origen: list[str] = list(num_cols)
    if cat_cols:
        ohe: OneHotEncoder = prep.named_transformers_["cat"].named_steps["ohe"]
        for cat_c, cats in zip(cat_cols, ohe.categories_):
            origen.extend([cat_c] * len(cats))

    imp_df = (
        pd.DataFrame({"feature": origen, "importance": pipe.named_steps["clf"].feature_importances_})
        .groupby("feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False)
    )
    seleccionadas = imp_df.loc[imp_df["importance"] >= 0.008, "feature"].tolist()
    return seleccionadas


def ajustar_umbral_en_val(y_val: np.ndarray, val_probs: np.ndarray) -> dict[str, Any]:
    """Busca el umbral óptimo sobre val maximizando F1 de la clase positiva (sin tocar test)."""
    umbrales = np.round(np.arange(0.20, 0.81, 0.01), 2)
    mejor_umbral = 0.50
    mejor_f1 = -1.0
    trayectoria: list[dict[str, float]] = []

    for u in umbrales:
        preds = (val_probs >= u).astype(np.int64)
        f1 = float(f1_score(y_val, preds, zero_division=0))
        prec = float(precision_score(y_val, preds, zero_division=0))
        rec = float(recall_score(y_val, preds, zero_division=0))
        acc = float(accuracy_score(y_val, preds))
        trayectoria.append({"umbral": float(u), "f1": round(f1, 4), "precision": round(prec, 4), "recall": round(rec, 4), "accuracy": round(acc, 4)})
        if f1 > mejor_f1:
            mejor_f1 = f1
            mejor_umbral = float(u)

    return {
        "umbral_default": 0.50,
        "metricas_val_default": _calcular_metricas(y_val, val_probs, 0.50),
        "umbral_optimo_val": mejor_umbral,
        "metricas_val_optimo": _calcular_metricas(y_val, val_probs, mejor_umbral),
        "curva_umbrales_val": trayectoria,
    }


def analizar_errores(
    df_eval: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    umbral: float,
) -> dict[str, Any]:
    """Analiza FP/FN y tasas de error por mapa_id y estrategia."""
    preds = (probs >= umbral).astype(np.int64)
    analisis = pd.DataFrame(
        {
            "mapa_id": df_eval["mapa_id"].astype(str).to_numpy(),
            "estrategia": df_eval["estrategia"].astype(str).to_numpy(),
            "dist_bfs_min_normal": df_eval["dist_bfs_min_normal"].to_numpy(dtype=np.float64),
            "tiempo_poder": df_eval["tiempo_poder"].to_numpy(dtype=np.float64),
            "y_true": y_true,
            "y_pred": preds,
            "prob": probs,
        }
    )
    analisis["error"] = (analisis["y_true"] != analisis["y_pred"]).astype(int)
    analisis["fp"] = ((analisis["y_true"] == 0) & (analisis["y_pred"] == 1)).astype(int)
    analisis["fn"] = ((analisis["y_true"] == 1) & (analisis["y_pred"] == 0)).astype(int)

    por_mapa = (
        analisis.groupby("mapa_id", as_index=False)
        .agg(
            n=("y_true", "count"),
            tasa_real=("y_true", "mean"),
            tasa_error=("error", "mean"),
            fp=("fp", "sum"),
            fn=("fn", "sum"),
        )
        .round(4)
        .to_dict(orient="records")
    )
    por_estrategia = (
        analisis.groupby("estrategia", as_index=False)
        .agg(
            n=("y_true", "count"),
            tasa_real=("y_true", "mean"),
            tasa_error=("error", "mean"),
            fp=("fp", "sum"),
            fn=("fn", "sum"),
        )
        .round(4)
        .to_dict(orient="records")
    )

    tabla_segmentos = (
        analisis.groupby(["mapa_id", "estrategia"], as_index=False)
        .agg(n=("y_true", "count"), tasa_real=("y_true", "mean"), tasa_error=("error", "mean"), fp=("fp", "sum"), fn=("fn", "sum"))
        .round(4)
    )

    perfil_fp = analisis.loc[analisis["fp"] == 1, ["dist_bfs_min_normal", "tiempo_poder", "prob"]].mean().round(3).to_dict()
    perfil_fn = analisis.loc[analisis["fn"] == 1, ["dist_bfs_min_normal", "tiempo_poder", "prob"]].mean().round(3).to_dict()

    return {
        "totales": {
            "n": int(len(analisis)),
            "errores": int(analisis["error"].sum()),
            "tasa_error": round(float(analisis["error"].mean()), 4),
            "fp": int(analisis["fp"].sum()),
            "fn": int(analisis["fn"].sum()),
        },
        "por_mapa": por_mapa,
        "por_estrategia": por_estrategia,
        "tabla_segmentos": tabla_segmentos,
        "perfil_promedio_fp": perfil_fp,
        "perfil_promedio_fn": perfil_fn,
    }


def generar_graficas_fase4(
    tabla_etapas: pd.DataFrame,
    cm_test: dict[str, int],
    errores_test: dict[str, Any],
    figuras_dir: Path,
) -> list[str]:
    """Genera figuras comparativas de las 4 etapas y análisis de errores en test."""
    figuras_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})

    # Figura 1: Evolución de los 3 modelos en las 4 etapas (Val ROC-AUC y Val F1)
    etapas_orden = [
        "1. Preproc. básico",
        "2. Limpieza ampliada",
        "3. Selección features",
        "4. Ing. features + ajuste",
    ]
    modelos = ["LogisticRegression", "DecisionTree", "RandomForest"]
    colores = {"LogisticRegression": "#2b7bba", "DecisionTree": "#e6ab02", "RandomForest": "#1b9e77"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(etapas_orden))
    for m in modelos:
        sub = tabla_etapas[tabla_etapas["modelo"] == m].set_index("etapa").reindex(etapas_orden)
        axes[0].plot(x, sub["val_roc_auc"], marker="o", linewidth=2, label=m, color=colores[m])
        axes[1].plot(x, sub["val_f1"], marker="s", linewidth=2, label=m, color=colores[m])

    for ax, titulo, ylabel in [
        (axes[0], "Evolución en Validación: ROC-AUC (4 Etapas)", "ROC-AUC (val)"),
        (axes[1], "Evolución en Validación: F1 clase positiva (4 Etapas)", "F1-Score (val, u=0.50)"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels(["E1 Básico", "E2 Limpieza", "E3 Selección", "E4 FE+HPO"], fontsize=9)
        ax.set_title(titulo)
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figuras_dir / "01_comparacion_4_etapas.png")
    plt.close(fig)

    # Figura 2: Matriz de confusión final en Test (umbral ajustado en Val) y tasa de error por mapa/estrategia
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    mat = np.array([[cm_test["tn"], cm_test["fp"]], [cm_test["fn"], cm_test["tp"]]])
    im = axes[0].imshow(mat, cmap="Blues")
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Pred 0", "Pred 1"])
    axes[0].set_yticklabels(["Real 0", "Real 1"])
    axes[0].set_title("Matriz de Confusión en Test\n(Modelo campeón + umbral de Val)")
    etiquetas_cm = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            color_txt = "white" if mat[i, j] > mat.max() * 0.5 else "black"
            axes[0].text(j, i, f"{etiquetas_cm[i][j]}\n{mat[i, j]:,}", ha="center", va="center", color=color_txt, fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    df_m = pd.DataFrame(errores_test["por_mapa"]).sort_values("mapa_id")
    axes[1].bar(df_m["mapa_id"], df_m["tasa_error"] * 100, color="#d95f02")
    axes[1].set_title("Tasa de error en Test por mapa_id")
    axes[1].set_ylabel("% Error")
    axes[1].set_ylim(0, max(25, float(df_m["tasa_error"].max() * 100) * 1.25))
    for i, r in enumerate(df_m.itertuples()):
        axes[1].text(i, r.tasa_error * 100 + 0.5, f"{r.tasa_error*100:.1f}%", ha="center", fontsize=8.5)

    df_e = pd.DataFrame(errores_test["por_estrategia"]).sort_values("tasa_error", ascending=False)
    axes[2].bar(df_e["estrategia"], df_e["tasa_error"] * 100, color="#7570b3")
    axes[2].set_title("Tasa de error en Test por estrategia")
    axes[2].set_ylabel("% Error")
    axes[2].set_ylim(0, max(25, float(df_e["tasa_error"].max() * 100) * 1.25))
    for i, r in enumerate(df_e.itertuples()):
        axes[2].text(i, r.tasa_error * 100 + 0.5, f"{r.tasa_error*100:.1f}%", ha="center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figuras_dir / "02_matriz_confusion_y_errores.png")
    plt.close(fig)

    return ["01_comparacion_4_etapas.png", "02_matriz_confusion_y_errores.png"]


def generar_reporte_markdown(resumen: dict[str, Any]) -> str:
    """Construye el reporte completo en Markdown para la Fase 4."""
    base = resumen["baseline"]
    lines = [
        "# Reporte de Fase 4 — Entrenamiento, Ajuste y Evaluación Final (`GhostPredict`)",
        "",
        "> **Prevención de fuga:** Todos los experimentos, búsqueda de hiperparámetros (`StratifiedGroupKFold`, 3 folds por `partida_id`) y ajuste de umbral se realizaron exclusivamente sobre `train` y `val`. El conjunto `test` se evaluó una única vez al final sin reajustes.",
        "",
        "## 1. Baseline (`DummyClassifier` estrategia `most_frequent`)",
        "",
        f"- **CV `train` (`N_FOLDS_CV={N_FOLDS_CV}`):** Accuracy={base['cv_train_mean']['accuracy']:.4f}, Precision={base['cv_train_mean']['precision']:.4f}, Recall={base['cv_train_mean']['recall']:.4f}, F1={base['cv_train_mean']['f1']:.4f}, ROC-AUC={base['cv_train_mean']['roc_auc']:.4f}",
        f"- **Validación (`val`):** Accuracy={base['val_metrics_050']['accuracy']:.4f}, F1={base['val_metrics_050']['f1']:.4f}, ROC-AUC={base['val_metrics_050']['roc_auc']:.4f}",
        f"- **Test (`test`, referencia):** Accuracy={resumen['baseline_test']['accuracy']:.4f}, F1={resumen['baseline_test']['f1']:.4f}, ROC-AUC={resumen['baseline_test']['roc_auc']:.4f}",
        "",
        "## 2. Tabla consolidada: 3 modelos × 4 etapas experimentales",
        "",
        "| Etapa | Modelo | Features | CV Acc | CV Prec | CV Rec | CV F1 | CV ROC-AUC | Val Acc | Val Prec | Val Rec | Val F1 | Val ROC-AUC | Tiempo fit (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in resumen["tabla_4_etapas"]:
        lines.append(
            f"| {r['etapa']} | `{r['modelo']}` | {r['n_features']} | "
            f"{r['cv_acc']:.4f} | {r['cv_prec']:.4f} | {r['cv_rec']:.4f} | {r['cv_f1']:.4f} | {r['cv_roc_auc']:.4f} | "
            f"{r['val_acc']:.4f} | {r['val_prec']:.4f} | {r['val_rec']:.4f} | {r['val_f1']:.4f} | {r['val_roc_auc']:.4f} | {r['tiempo_fit_seg']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Búsqueda de hiperparámetros en Etapa 4 (`StratifiedGroupKFold` sobre `train`)",
            "",
            "| Modelo | Configuración | CV ROC-AUC | CV F1 | Val ROC-AUC | Val F1 | Tiempo CV (s) | Tiempo fit (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for h in resumen["busqueda_hiperparametros"]:
        cm, vm = h["cv_train_mean"], h["val_metrics_050"]
        lines.append(
            f"| `{h['modelo']}` | `{h['configuracion']}` | {cm['roc_auc']:.4f} | {cm['f1']:.4f} | {vm['roc_auc']:.4f} | {vm['f1']:.4f} | {h['tiempo_cv_seg']:.2f} | {h['tiempo_fit_train_seg']:.2f} |"
        )

    camp = resumen["campeon"]
    u_info = camp["ajuste_umbral_val"]
    t_def = camp["test_eval_default_050"]
    t_opt = camp["test_eval_umbral_val"]
    cm_t = t_opt["confusion_matrix"]

    lines.extend(
        [
            "",
            "## 4. Modelo campeón, ajuste de umbral en `val` y evaluación final en `test`",
            "",
            f"- **Modelo campeón seleccionado en `train`/`val`:** `{camp['modelo']}` con configuración `{camp['configuracion']}` (`random_state={RANDOM_STATE}`)",
            f"- **Comparación de umbral en `val`:**",
            f"  - Umbral por defecto (`0.50`): Accuracy={u_info['metricas_val_default']['accuracy']:.4f}, Precision={u_info['metricas_val_default']['precision']:.4f}, Recall={u_info['metricas_val_default']['recall']:.4f}, F1={u_info['metricas_val_default']['f1']:.4f}, ROC-AUC={u_info['metricas_val_default']['roc_auc']:.4f}",
            f"  - Umbral ajustado en `val` (**`{u_info['umbral_optimo_val']:.2f}`**): Accuracy={u_info['metricas_val_optimo']['accuracy']:.4f}, Precision={u_info['metricas_val_optimo']['precision']:.4f}, Recall={u_info['metricas_val_optimo']['recall']:.4f}, F1={u_info['metricas_val_optimo']['f1']:.4f}, ROC-AUC={u_info['metricas_val_optimo']['roc_auc']:.4f}",
            "",
            "### Evaluación final congelada en `test` (sin reajustar)",
            "",
            f"- **Con umbral `0.50`:** Accuracy={t_def['accuracy']:.4f}, Precision={t_def['precision']:.4f}, Recall={t_def['recall']:.4f}, F1={t_def['f1']:.4f}, ROC-AUC={t_def['roc_auc']:.4f}, CM={t_def['confusion_matrix']}",
            f"- **Con umbral ajustado (`{u_info['umbral_optimo_val']:.2f}`):** Accuracy={t_opt['accuracy']:.4f}, Precision={t_opt['precision']:.4f}, Recall={t_opt['recall']:.4f}, F1={t_opt['f1']:.4f}, ROC-AUC={t_opt['roc_auc']:.4f}",
            f"- **Matriz de confusión final en `test`:** `TN={cm_t['tn']:,}`, `FP={cm_t['fp']:,}`, `FN={cm_t['fn']:,}`, `TP={cm_t['tp']:,}` (distribución real: `0`={cm_t['tn']+cm_t['fp']:,}, `1`={cm_t['fn']+cm_t['tp']:,})",
            "",
            "## 5. Análisis de errores en `test` (`FP` vs `FN`, por `mapa_id` y `estrategia`)",
            "",
            f"- **Totales:** {resumen['analisis_errores_test']['totales']['errores']:,} errores de {resumen['analisis_errores_test']['totales']['n']:,} estados (`{resumen['analisis_errores_test']['totales']['tasa_error']*100:.2f}%`), desglosados en `{resumen['analisis_errores_test']['totales']['fp']:,}` Falsos Positivos y `{resumen['analisis_errores_test']['totales']['fn']:,}` Falsos Negativos.",
            f"- **Perfil promedio en errores:** FP={resumen['analisis_errores_test']['perfil_promedio_fp']} vs FN={resumen['analisis_errores_test']['perfil_promedio_fn']}.",
            "",
            "| mapa_id | Estados | Tasa real `pierde_vida` | Tasa error | FP | FN |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for m in resumen["analisis_errores_test"]["por_mapa"]:
        lines.append(
            f"| `{m['mapa_id']}` | {m['n']:,} | {m['tasa_real']*100:.2f}% | {m['tasa_error']*100:.2f}% | {m['fp']:,} | {m['fn']:,} |"
        )

    lines.extend(["", "| estrategia | Estados | Tasa real `pierde_vida` | Tasa error | FP | FN |", "|---|---:|---:|---:|---:|---:|"])
    for e in resumen["analisis_errores_test"]["por_estrategia"]:
        lines.append(
            f"| `{e['estrategia']}` | {e['n']:,} | {e['tasa_real']*100:.2f}% | {e['tasa_error']*100:.2f}% | {e['fp']:,} | {e['fn']:,} |"
        )

    lines.extend(
        [
            "",
            "## 6. Limitaciones técnicas",
            "",
            "1. **Estocasticidad intrínseca del simulador:** El movimiento de los fantasmas (`prob_mov_fantasma` y `agresividad`) y estrategias como `aleatorio` introducen incertidumbre irreducible a horizonte de 10 turnos, explicando gran parte de los falsos negativos/positivos en distancias medias.",
            "2. **Modelos tabulares sin memoria secuencial explícita:** Aunque se incorporaron acumulados históricos de eventos hasta `t`, los clasificadores evalúan el instante `t` de forma estática sin capturar secuencias completas de trayectorias recientes `(t-k .. t)`.",
            "3. **Imputación univariada mediana/moda:** Los valores `NA` inyectados en coordenadas de personajes (~1%) se imputan con la mediana global de `train`, lo que puede suavizar casos extremos donde faltan coordenadas simultáneamente.",
            "4. **Representatividad del dominio:** Los resultados reflejan exclusivamente las reglas y políticas sintéticas del simulador GhostPredict (15×13 sin túneles, 4 fantasmas) y no son extrapolables al videojuego comercial ni a jugadores humanos.",
            "",
            "## 7. Figuras generadas",
            "",
        ]
    )
    for f in resumen["figuras"]:
        lines.append(f"- `artifacts/fase4/figuras/{f}`")
    lines.append("")
    return "\n".join(lines)


def ejecutar_fase4(
    data_dir: Path = Path("data/procesado"),
    fase2_artifacts: Path = Path("artifacts/fase2"),
    fase3_artifacts: Path = Path("artifacts/fase3"),
    artifacts_dir: Path = Path("artifacts/fase4"),
) -> dict[str, Any]:
    """Ejecuta las 4 etapas, búsqueda de hiperparámetros, ajuste de umbral y evaluación final."""
    with (fase2_artifacts / "particiones_partida_id.json").open("r", encoding="utf-8") as fh:
        particiones = json.load(fh)
    with (fase3_artifacts / "resumen_fase3.json").open("r", encoding="utf-8") as fh:
        resumen_f3 = json.load(fh)

    ids_train = set(particiones["partida_ids"]["train"])
    ids_val = set(particiones["partida_ids"]["val"])
    ids_test = set(particiones["partida_ids"]["test"])

    # Carga de datasets para cada etapa manteniendo idénticas particiones por partida_id
    df_f1 = pd.read_csv(data_dir / "ghostpredict_fase1_integrado.csv", encoding="utf-8", low_memory=False)
    train_f1 = df_f1[df_f1["partida_id"].isin(ids_train)].reset_index(drop=True)
    val_f1 = df_f1[df_f1["partida_id"].isin(ids_val)].reset_index(drop=True)

    train_f2 = pd.read_csv(data_dir / "train.csv", encoding="utf-8", low_memory=False)
    val_f2 = pd.read_csv(data_dir / "val.csv", encoding="utf-8", low_memory=False)

    train_fe = pd.read_csv(data_dir / "train_fe.csv", encoding="utf-8", low_memory=False)
    val_fe = pd.read_csv(data_dir / "val_fe.csv", encoding="utf-8", low_memory=False)
    test_fe = pd.read_csv(data_dir / "test_fe.csv", encoding="utf-8", low_memory=False)

    assert set(train_f1["partida_id"]) == ids_train
    assert set(train_f2["partida_id"]) == ids_train
    assert set(train_fe["partida_id"]) == ids_train
    assert set(test_fe["partida_id"]) == ids_test

    features_base = [c for c in df_f1.columns if c not in EXCLUIDAS_PROHIBIDAS_Y_CONSTANTES]
    features_stage3_sel = seleccionar_features_etapa3(train_f2, features_base)
    features_stage4_fe = resumen_f3["seleccion"]["features_seleccionadas"]

    # 1. Baseline DummyClassifier (most_frequent)
    base_reg, base_pipe, _ = evaluar_modelo_cv_y_val(
        train_fe,
        val_fe,
        features_stage4_fe,
        "0. Baseline",
        "DummyClassifier",
        {"strategy": "most_frequent"},
        lambda: DummyClassifier(strategy="most_frequent"),
        escalar_numericas=False,
    )
    y_test = test_fe[TARGET_COL].to_numpy(dtype=np.int64)
    base_test_probs = base_pipe.predict_proba(test_fe[features_stage4_fe])[:, 1]
    base_test_metrics = _calcular_metricas(y_test, base_test_probs, 0.50)

    # Configuraciones base comparables entre Etapas 1, 2 y 3 (y luego HPO en Etapa 4)
    def _fabrica_modelos_base() -> list[tuple[str, dict[str, Any], Any, bool]]:
        return [
            (
                "LogisticRegression",
                {"C": 1.0, "class_weight": None, "max_iter": 1000},
                lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE),
                True,
            ),
            (
                "DecisionTree",
                {"max_depth": 10, "min_samples_leaf": 20, "max_leaf_nodes": 256},
                lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, max_leaf_nodes=256, random_state=RANDOM_STATE),
                False,
            ),
            (
                "RandomForest",
                {"n_estimators": 100, "max_depth": 14, "max_leaf_nodes": 512, "min_samples_leaf": 10},
                lambda: RandomForestClassifier(
                    n_estimators=100, max_depth=14, max_leaf_nodes=512, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE
                ),
                False,
            ),
        ]

    resultados_etapas: list[dict[str, Any]] = []
    etapas_1_3 = [
        ("1. Preproc. básico", train_f1, val_f1, features_base),
        ("2. Limpieza ampliada", train_f2, val_f2, features_base),
        ("3. Selección features", train_f2, val_f2, features_stage3_sel),
    ]
    for nombre_etapa, tr, va, feats in etapas_1_3:
        for mod_name, cfg, fab, esc in _fabrica_modelos_base():
            reg, _, _ = evaluar_modelo_cv_y_val(tr, va, feats, nombre_etapa, mod_name, cfg, fab, esc)
            resultados_etapas.append(reg)

    # Etapa 4: Ingeniería de características + Búsqueda de hiperparámetros (al menos 3 configs por modelo)
    espacio_hpo: list[tuple[str, dict[str, Any], Any, bool]] = [
        # LogisticRegression (4 configs)
        ("LogisticRegression", {"C": 0.1, "class_weight": None, "max_iter": 1000}, lambda: LogisticRegression(C=0.1, max_iter=1000, random_state=RANDOM_STATE), True),
        ("LogisticRegression", {"C": 1.0, "class_weight": None, "max_iter": 1000}, lambda: LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE), True),
        ("LogisticRegression", {"C": 0.25, "class_weight": "balanced", "max_iter": 1000}, lambda: LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE), True),
        ("LogisticRegression", {"C": 2.0, "class_weight": "balanced", "max_iter": 1000}, lambda: LogisticRegression(C=2.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE), True),
        # DecisionTreeClassifier (4 configs)
        ("DecisionTree", {"max_depth": 8, "min_samples_leaf": 20, "max_leaf_nodes": 128}, lambda: DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, max_leaf_nodes=128, random_state=RANDOM_STATE), False),
        ("DecisionTree", {"max_depth": 10, "min_samples_leaf": 20, "max_leaf_nodes": 256}, lambda: DecisionTreeClassifier(max_depth=10, min_samples_leaf=20, max_leaf_nodes=256, random_state=RANDOM_STATE), False),
        ("DecisionTree", {"max_depth": 12, "min_samples_leaf": 15, "max_leaf_nodes": 384}, lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=15, max_leaf_nodes=384, random_state=RANDOM_STATE), False),
        ("DecisionTree", {"max_depth": 14, "min_samples_leaf": 30, "max_leaf_nodes": 512}, lambda: DecisionTreeClassifier(max_depth=14, min_samples_leaf=30, max_leaf_nodes=512, random_state=RANDOM_STATE), False),
        # RandomForestClassifier (4 configs)
        ("RandomForest", {"n_estimators": 100, "max_depth": 12, "max_leaf_nodes": 256, "min_samples_leaf": 10}, lambda: RandomForestClassifier(n_estimators=100, max_depth=12, max_leaf_nodes=256, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE), False),
        ("RandomForest", {"n_estimators": 150, "max_depth": 14, "max_leaf_nodes": 512, "min_samples_leaf": 10}, lambda: RandomForestClassifier(n_estimators=150, max_depth=14, max_leaf_nodes=512, min_samples_leaf=10, n_jobs=-1, random_state=RANDOM_STATE), False),
        ("RandomForest", {"n_estimators": 200, "max_depth": 16, "max_leaf_nodes": 1024, "min_samples_leaf": 8}, lambda: RandomForestClassifier(n_estimators=200, max_depth=16, max_leaf_nodes=1024, min_samples_leaf=8, n_jobs=-1, random_state=RANDOM_STATE), False),
        ("RandomForest", {"n_estimators": 200, "max_depth": 18, "max_leaf_nodes": 1500, "min_samples_leaf": 5}, lambda: RandomForestClassifier(n_estimators=200, max_depth=18, max_leaf_nodes=1500, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE), False),
    ]

    hpo_registros: list[dict[str, Any]] = []
    mejores_stage4: dict[str, tuple[dict[str, Any], Pipeline, np.ndarray]] = {}

    for mod_name, cfg, fab, esc in espacio_hpo:
        reg, pipe, val_probs = evaluar_modelo_cv_y_val(
            train_fe, val_fe, features_stage4_fe, "4. Ing. features + ajuste", mod_name, cfg, fab, esc
        )
        hpo_registros.append(reg)
        # Selección por mayor ROC-AUC en CV de train (desempate por F1 en CV)
        actual = mejores_stage4.get(mod_name)
        score_nuevo = (reg["cv_train_mean"]["roc_auc"], reg["cv_train_mean"]["f1"])
        if actual is None or score_nuevo > (actual[0]["cv_train_mean"]["roc_auc"], actual[0]["cv_train_mean"]["f1"]):
            mejores_stage4[mod_name] = (reg, pipe, val_probs)

    for mod_name in ("LogisticRegression", "DecisionTree", "RandomForest"):
        resultados_etapas.append(mejores_stage4[mod_name][0])

    # Elegir campeón global por mejor ROC-AUC en CV de train (confirmado en val)
    campeon_mod = max(
        mejores_stage4.keys(),
        key=lambda m: (mejores_stage4[m][0]["cv_train_mean"]["roc_auc"], mejores_stage4[m][0]["cv_train_mean"]["f1"]),
    )
    camp_reg, camp_pipe, camp_val_probs = mejores_stage4[campeon_mod]

    y_val = val_fe[TARGET_COL].to_numpy(dtype=np.int64)
    umbral_info = ajustar_umbral_en_val(y_val, camp_val_probs)
    umbral_opt = umbral_info["umbral_optimo_val"]

    # Evaluación final congelada en test (sin reajustar nada)
    test_probs = camp_pipe.predict_proba(test_fe[features_stage4_fe])[:, 1]
    test_eval_default = _calcular_metricas(y_test, test_probs, umbral=0.50)
    test_eval_umbral = _calcular_metricas(y_test, test_probs, umbral=umbral_opt)
    errores_test = analizar_errores(test_fe, y_test, test_probs, umbral=umbral_opt)

    # Construir tablas planas para CSV y reporte
    filas_tabla_etapas = [
        {
            "etapa": r["etapa"],
            "modelo": r["modelo"],
            "n_features": r["n_features"],
            "cv_acc": r["cv_train_mean"]["accuracy"],
            "cv_prec": r["cv_train_mean"]["precision"],
            "cv_rec": r["cv_train_mean"]["recall"],
            "cv_f1": r["cv_train_mean"]["f1"],
            "cv_roc_auc": r["cv_train_mean"]["roc_auc"],
            "val_acc": r["val_metrics_050"]["accuracy"],
            "val_prec": r["val_metrics_050"]["precision"],
            "val_rec": r["val_metrics_050"]["recall"],
            "val_f1": r["val_metrics_050"]["f1"],
            "val_roc_auc": r["val_metrics_050"]["roc_auc"],
            "tiempo_fit_seg": r["tiempo_fit_train_seg"],
            "configuracion": json.dumps(r["configuracion"], ensure_ascii=False),
        }
        for r in resultados_etapas
    ]
    df_tabla_etapas = pd.DataFrame(filas_tabla_etapas)

    df_hpo = pd.DataFrame(
        [
            {
                "modelo": h["modelo"],
                "configuracion": json.dumps(h["configuracion"], ensure_ascii=False),
                "random_state": h["random_state"],
                "cv_roc_auc": h["cv_train_mean"]["roc_auc"],
                "cv_f1": h["cv_train_mean"]["f1"],
                "cv_acc": h["cv_train_mean"]["accuracy"],
                "val_roc_auc": h["val_metrics_050"]["roc_auc"],
                "val_f1": h["val_metrics_050"]["f1"],
                "val_acc": h["val_metrics_050"]["accuracy"],
                "tiempo_cv_seg": h["tiempo_cv_seg"],
                "tiempo_fit_seg": h["tiempo_fit_train_seg"],
            }
            for h in hpo_registros
        ]
    )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figuras = generar_graficas_fase4(
        df_tabla_etapas,
        test_eval_umbral["confusion_matrix"],
        errores_test,
        artifacts_dir / "figuras",
    )

    resumen = {
        "random_state": RANDOM_STATE,
        "cv_folds": N_FOLDS_CV,
        "features_por_etapa": {
            "etapa1_y_2_base": len(features_base),
            "etapa3_seleccion_base": len(features_stage3_sel),
            "etapa4_fe_y_seleccion": len(features_stage4_fe),
        },
        "baseline": base_reg,
        "baseline_test": base_test_metrics,
        "tabla_4_etapas": filas_tabla_etapas,
        "busqueda_hiperparametros": hpo_registros,
        "campeon": {
            "modelo": camp_reg["modelo"],
            "configuracion": camp_reg["configuracion"],
            "ajuste_umbral_val": {k: v for k, v in umbral_info.items() if k != "curva_umbrales_val"},
            "test_eval_default_050": test_eval_default,
            "test_eval_umbral_val": test_eval_umbral,
        },
        "analisis_errores_test": {
            k: v for k, v in errores_test.items() if k != "tabla_segmentos"
        },
        "figuras": figuras,
    }

    df_tabla_etapas.to_csv(artifacts_dir / "tabla_4_etapas_3_modelos.csv", index=False, encoding="utf-8")
    df_hpo.to_csv(artifacts_dir / "busqueda_hiperparametros.csv", index=False, encoding="utf-8")
    errores_test["tabla_segmentos"].to_csv(artifacts_dir / "errores_por_mapa_estrategia.csv", index=False, encoding="utf-8")
    with (artifacts_dir / "resumen_experimentos_fase4.json").open("w", encoding="utf-8") as fh:
        json.dump(resumen, fh, ensure_ascii=False, indent=2)
    (artifacts_dir / "reporte_fase4_evaluacion.md").write_text(generar_reporte_markdown(resumen), encoding="utf-8")

    # Impresión estructurada en consola
    print("=" * 90)
    print("GHOSTPREDICT — FASE 4: 4 ETAPAS × 3 MODELOS, AJUSTE Y EVALUACIÓN FINAL")
    print("=" * 90)
    print(f"Baseline Dummy(most_frequent) -> VAL Acc={base_reg['val_metrics_050']['accuracy']:.4f} F1={base_reg['val_metrics_050']['f1']:.4f} AUC={base_reg['val_metrics_050']['roc_auc']:.4f} | TEST Acc={base_test_metrics['accuracy']:.4f}")
    print("-" * 90)
    print(df_tabla_etapas[["etapa", "modelo", "n_features", "cv_f1", "cv_roc_auc", "val_f1", "val_roc_auc", "tiempo_fit_seg"]].to_string(index=False))
    print("-" * 90)
    print(f"Campeón: {camp_reg['modelo']} {camp_reg['configuracion']}")
    print(f"Umbral val default (0.50): {umbral_info['metricas_val_default']}")
    print(f"Umbral val óptimo ({umbral_opt:.2f}): {umbral_info['metricas_val_optimo']}")
    print(f"TEST final (umbral 0.50): {test_eval_default}")
    print(f"TEST final (umbral {umbral_opt:.2f}): {test_eval_umbral}")
    print(f"Errores test por mapa: {errores_test['por_mapa']}")
    print(f"Errores test por estrategia: {errores_test['por_estrategia']}")
    print("=" * 90)
    return resumen


if __name__ == "__main__":
    ejecutar_fase4()
