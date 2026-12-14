"""Aplicación interactiva de 5 vistas para GhostPredict (OLC2, diciembre 2026).

Vistas incluidas:
    1. Datos (auditoría de fuentes, limpieza antes/después, particiones)
    2. Exploración (EDA sobre train, Manhattan vs BFS, importancias y gráficas)
    3. Entrenamiento (selección de modelo, hiperparámetros, CV agrupada en vivo)
    4. Evaluación (3 modelos x 4 etapas, HPO, matriz de confusión, export CSV y PDF)
    5. Predicción (tablero interactivo 15x13, validación estricta e inferencia sin reentrenar)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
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
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inferencia_ghostpredict import cargar_artefacto_modelo, predecir_estado

DATA_DIR = ROOT_DIR / "data/procesado"
F1_DIR = ROOT_DIR / "artifacts/fase1"
F2_DIR = ROOT_DIR / "artifacts/fase2"
F3_DIR = ROOT_DIR / "artifacts/fase3"
F4_DIR = ROOT_DIR / "artifacts/fase4"
MAZE_PATH = ROOT_DIR / "Proyecto1/GhostPredict_Estudiantes/maze_layouts.json"
MODEL_PATH = ROOT_DIR / "artifacts/modelo/modelo_ghostpredict.joblib"

FANTASMAS = ("blinky", "pinky", "inky", "clyde")
COLORES_FANTASMAS = {
    "blinky": "#ef4444",
    "pinky": "#ec4899",
    "inky": "#06b6d4",
    "clyde": "#f97316",
}


st.set_page_config(
    page_title="GhostPredict · OLC2",
    page_icon="👻",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def cargar_json(ruta: str) -> dict[str, Any]:
    with Path(ruta).open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data
def cargar_csv(ruta: str, nrows: int | None = None) -> pd.DataFrame:
    return pd.read_csv(ruta, encoding="utf-8", low_memory=False, nrows=nrows)


@st.cache_resource
def obtener_modelo_persistido() -> dict[str, Any]:
    return cargar_artefacto_modelo(MODEL_PATH)


def construir_pdf_evaluacion(resumen_f4: dict[str, Any], df_etapas: pd.DataFrame) -> bytes:
    """Genera un reporte PDF descargable en memoria usando Matplotlib PdfPages."""
    buffer = io.BytesIO()
    camp = resumen_f4["campeon"]
    t_opt = camp["test_eval_umbral_val"]
    u_val = camp["ajuste_umbral_val"]
    cm = t_opt["confusion_matrix"]

    with PdfPages(buffer) as pdf:
        # Página 1: Resumen ejecutivo y matriz de confusión
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle("GhostPredict — Reporte de Evaluación del Modelo", fontsize=15, fontweight="bold", y=0.96)

        ax_txt = fig.add_axes([0.06, 0.50, 0.88, 0.40])
        ax_txt.axis("off")
        texto = (
            f"Modelo campeón: {camp['modelo']} | Hiperparámetros: {camp['configuracion']}\n"
            f"Validación cruzada: StratifiedGroupKFold ({resumen_f4['cv_folds']} folds por partida_id) | Semilla: {resumen_f4['random_state']}\n\n"
            f"Baseline Dummy (most_frequent) en Test: Accuracy={resumen_f4['baseline_test']['accuracy']:.4f}, "
            f"F1={resumen_f4['baseline_test']['f1']:.4f}, ROC-AUC={resumen_f4['baseline_test']['roc_auc']:.4f}\n\n"
            f"Comparación de umbral en Validación (val):\n"
            f"  - Umbral por defecto (0.50): Acc={u_val['metricas_val_default']['accuracy']:.4f}, Prec={u_val['metricas_val_default']['precision']:.4f}, "
            f"Rec={u_val['metricas_val_default']['recall']:.4f}, F1={u_val['metricas_val_default']['f1']:.4f}, AUC={u_val['metricas_val_default']['roc_auc']:.4f}\n"
            f"  - Umbral ajustado ({u_val['umbral_optimo_val']:.2f}):     Acc={u_val['metricas_val_optimo']['accuracy']:.4f}, Prec={u_val['metricas_val_optimo']['precision']:.4f}, "
            f"Rec={u_val['metricas_val_optimo']['recall']:.4f}, F1={u_val['metricas_val_optimo']['f1']:.4f}, AUC={u_val['metricas_val_optimo']['roc_auc']:.4f}\n\n"
            f"Evaluación final congelada en Test (umbral {u_val['umbral_optimo_val']:.2f}):\n"
            f"  Accuracy={t_opt['accuracy']:.4f} | Precision={t_opt['precision']:.4f} | Recall={t_opt['recall']:.4f} | "
            f"F1={t_opt['f1']:.4f} | ROC-AUC={t_opt['roc_auc']:.4f}\n"
            f"  Matriz de confusión Test: TN={cm['tn']:,}, FP={cm['fp']:,}, FN={cm['fn']:,}, TP={cm['tp']:,}"
        )
        ax_txt.text(0.0, 0.95, texto, va="top", ha="left", fontsize=10, family="monospace")

        ax_cm = fig.add_axes([0.10, 0.08, 0.35, 0.36])
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax_cm.imshow(mat, cmap="Blues")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred 0", "Pred 1"])
        ax_cm.set_yticklabels(["Real 0", "Real 1"])
        ax_cm.set_title("Matriz de Confusión (Test)")
        tags = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                ax_cm.text(j, i, f"{tags[i][j]}\n{mat[i, j]:,}", ha="center", va="center", color="white" if mat[i, j] > mat.max() * 0.5 else "black", fontweight="bold")

        ax_err = fig.add_axes([0.54, 0.10, 0.40, 0.34])
        df_est = pd.DataFrame(resumen_f4["analisis_errores_test"]["por_estrategia"])
        ax_err.bar(df_est["estrategia"], df_est["tasa_error"] * 100, color="#6366f1")
        ax_err.set_title("Tasa de error en Test por estrategia (%)")
        ax_err.set_ylabel("% Error")
        for idx, row in enumerate(df_est.itertuples()):
            ax_err.text(idx, row.tasa_error * 100 + 0.4, f"{row.tasa_error*100:.1f}%", ha="center", fontsize=8.5)

        pdf.savefig(fig)
        plt.close(fig)

        # Página 2: Tabla consolidada 3 modelos x 4 etapas
        fig2, ax2 = plt.subplots(figsize=(11, 8.5))
        ax2.axis("off")
        fig2.suptitle("Resultados Consolidados: 3 Modelos × 4 Etapas Experimentales", fontsize=14, fontweight="bold", y=0.95)
        cols_pdf = ["etapa", "modelo", "n_features", "cv_f1", "cv_roc_auc", "val_acc", "val_prec", "val_rec", "val_f1", "val_roc_auc"]
        df_show = df_etapas[cols_pdf].copy()
        tabla = ax2.table(
            cellText=df_show.values,
            colLabels=["Etapa", "Modelo", "Feats", "CV F1", "CV AUC", "Val Acc", "Val Prec", "Val Rec", "Val F1", "Val AUC"],
            loc="center",
            cellLoc="center",
        )
        tabla.auto_set_font_size(False)
        tabla.set_fontsize(8.5)
        tabla.scale(1.0, 1.6)
        pdf.savefig(fig2)
        plt.close(fig2)

    return buffer.getvalue()


def dibujar_tablero_maze(
    mapa_dict: dict[str, Any],
    px: int,
    py: int,
    fantasmas_pos: dict[str, tuple[int, int, str]],
) -> plt.Figure:
    """Renderiza el laberinto 15x13 con Pac-Man, fantasmas y píldoras."""
    filas = mapa_dict["filas"]
    alto = int(mapa_dict["alto"])
    ancho = int(mapa_dict["ancho"])

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    ax.set_facecolor("#0f172a")

    for y, row in enumerate(filas):
        for x, ch in enumerate(row):
            if ch == "#":
                rect = patches.Rectangle((x, y), 1, 1, facecolor="#1e3a8a", edgecolor="#172554", linewidth=0.8)
            else:
                rect = patches.Rectangle((x, y), 1, 1, facecolor="#0f172a", edgecolor="#1e293b", linewidth=0.4)
            ax.add_patch(rect)

    for px_p, py_p in mapa_dict.get("pildoras", []):
        ax.scatter(px_p + 0.5, py_p + 0.5, s=90, color="#fde68a", edgecolors="#f59e0b", zorder=3)

    # Agrupar entidades por celda para aplicar ligero desplazamiento si comparten coordenada
    ocupantes: dict[tuple[int, int], list[tuple[str, str]]] = {}
    ocupantes.setdefault((px, py), []).append(("pac", "P"))
    for g, (gx, gy, est) in fantasmas_pos.items():
        ocupantes.setdefault((gx, gy), []).append((g, est))

    offsets = [(0.0, 0.0), (-0.18, -0.18), (0.18, -0.18), (-0.18, 0.18), (0.18, 0.18)]

    for (cx, cy), lista in ocupantes.items():
        if not (0 <= cx < ancho and 0 <= cy < alto):
            continue
        for idx, (ent, info) in enumerate(lista):
            dx, dy = offsets[min(idx, len(offsets) - 1)] if len(lista) > 1 else (0.0, 0.0)
            tx, ty = cx + 0.5 + dx, cy + 0.5 + dy
            if ent == "pac":
                ax.scatter(tx, ty, s=260, color="#facc15", edgecolors="#fef08a", linewidth=1.5, zorder=5)
                ax.text(tx, ty, "P", ha="center", va="center", color="#0f172a", fontweight="bold", fontsize=9, zorder=6)
            else:
                color = "#2563eb" if info == "vulnerable" else COLORES_FANTASMAS[ent]
                edge = "#bfdbfe" if info == "vulnerable" else "#ffffff"
                ax.scatter(tx, ty, s=220, marker="^", color=color, edgecolors=edge, linewidth=1.2, zorder=5)
                ax.text(tx, ty + 0.03, ent[0].upper(), ha="center", va="center", color="white", fontweight="bold", fontsize=7.5, zorder=6)

    ax.set_xlim(0, ancho)
    ax.set_ylim(alto, 0)
    ax.set_xticks(range(ancho))
    ax.set_yticks(range(alto))
    ax.set_xticklabels([str(i) for i in range(ancho)], fontsize=8)
    ax.set_yticklabels([str(i) for i in range(alto)], fontsize=8)
    ax.set_xlabel("x (columna 0..14)")
    ax.set_ylabel("y (fila 0..12)")
    ax.set_title(f"Tablero {mapa_dict['mapa_id']} (15×13) · Origen (0,0) arriba-izquierda", fontsize=11)
    fig.tight_layout()
    return fig


def vista_datos() -> None:
    st.header("1. Datos: Auditoría de Fuentes, Limpieza y Particiones")
    res_f1 = cargar_json(str(F1_DIR / "resumen_auditoria_fase1.json"))
    res_f2 = cargar_json(str(F2_DIR / "resumen_limpieza_fase2.json"))
    part = cargar_json(str(F2_DIR / "particiones_partida_id.json"))

    traz = res_f1["trazabilidad"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Partidas únicas", f"{res_f1['integridad_referencial']['partidas_unicas']['games']:,}")
    c2.metric("Estados integrados", f"{traz['estados_conservados']:,}")
    c3.metric("Columnas limpias", f"{res_f2['columnas']}")
    c4.metric("Fugas temporales", f"{res_f1['auditoria_eventos']['fugas_temporales_detectadas']}")

    st.subheader("Auditoría de fuentes originales (Fase 1)")
    filas_f1 = []
    for nombre, aud in res_f1["auditoria_tablas"].items():
        nulos_tot = sum(aud["nulos_post_dedup"].values())
        filas_f1.append(
            {
                "Fuente": nombre,
                "Clave lógica": " + ".join(aud["clave_logica"]),
                "Filas bruto": aud["filas_iniciales"],
                "Duplicados exactos": aud["filas_duplicadas_exactas"],
                "Filas post-dedup": aud["filas_post_dedup_exacta"],
                "Columnas": aud["columnas"],
                "Clave única": aud["clave_unica_post_dedup"],
                "Nulos post-dedup": nulos_tot,
            }
        )
    st.dataframe(pd.DataFrame(filas_f1), use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Laberintos (`maze_layouts.json`)")
        st.dataframe(pd.DataFrame(res_f1["auditoria_mapas"]["detalle_mapas"]), use_container_width=True, hide_index=True)
    with col_b:
        st.subheader("Particiones agrupadas por `partida_id` (70/15/15)")
        filas_p = []
        for k, v in part["resumen"].items():
            filas_p.append(
                {
                    "Conjunto": k,
                    "Partidas": v["partidas"],
                    "Filas": v["filas"],
                    "% Filas": f"{v['proporcion_filas']*100:.2f}%",
                    "pierde_vida=1": f"{v['tasa_pierde_vida']*100:.2f}%",
                }
            )
        st.dataframe(pd.DataFrame(filas_p), use_container_width=True, hide_index=True)

    st.subheader("Resumen de limpieza ANTES / DESPUÉS (Fase 2)")
    df_limp = pd.DataFrame(res_f2["detalle_columnas"])
    fuentes = ["Todas"] + sorted(df_limp["fuente"].unique().tolist())
    sel_fuente = st.selectbox("Filtrar por fuente", fuentes)
    if sel_fuente != "Todas":
        df_limp = df_limp[df_limp["fuente"] == sel_fuente]
    st.dataframe(df_limp, use_container_width=True, hide_index=True)

    with st.expander("Vista previa de `train.csv` limpio (primeras 50 filas)"):
        st.dataframe(cargar_csv(str(DATA_DIR / "train.csv"), nrows=50), use_container_width=True)


def vista_exploracion() -> None:
    st.header("2. Exploración (EDA exclusivo sobre `train`)")
    eda = cargar_json(str(F2_DIR / "resumen_eda_train.json"))
    res_f3 = cargar_json(str(F3_DIR / "resumen_fase3.json"))
    df_imp = cargar_csv(str(F3_DIR / "importancia_features_train.csv"))
    train_fe = cargar_csv(str(DATA_DIR / "train_fe.csv"))

    t = eda["target"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Filas en `train`", f"{eda['forma_train']['filas']:,}")
    c2.metric("Clase 0 (Sobrevive)", f"{t['conteos']['0']:,} ({t['porcentajes']['0']}%)")
    c3.metric("Clase 1 (Pierde vida)", f"{t['conteos']['1']:,} ({t['porcentajes']['1']}%)")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Gráficas EDA", "Estadísticas y Correlaciones", "Manhattan vs BFS", "Explorador Interactivo"]
    )

    with tab1:
        imgs = [
            ("Distribución de `pierde_vida` y evolución por turno", F2_DIR / "figuras/01_distribucion_pierde_vida.png"),
            ("Tasa de riesgo por mapa y estrategia", F2_DIR / "figuras/02_riesgo_por_mapa_y_estrategia.png"),
            ("Distribuciones según `pierde_vida`", F2_DIR / "figuras/03_distribucion_variables_clave.png"),
            ("Matriz de correlaciones en `train`", F2_DIR / "figuras/04_correlaciones_numericas.png"),
            ("Boxplots de variables clave", F2_DIR / "figuras/05_boxplots_variables_clave.png"),
        ]
        for titulo, ruta in imgs:
            if ruta.is_file():
                st.subheader(titulo)
                st.image(str(ruta), use_container_width=True)

    with tab2:
        st.subheader("Estadísticas descriptivas numéricas (`train`)")
        df_desc = pd.DataFrame(eda["descriptivas_numericas"]).T.reset_index().rename(columns={"index": "variable"})
        st.dataframe(df_desc, use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Riesgo por `mapa_id`")
            st.dataframe(pd.DataFrame(eda["por_mapa"]), use_container_width=True, hide_index=True)
        with col2:
            st.subheader("Riesgo por `estrategia`")
            st.dataframe(pd.DataFrame(eda["por_estrategia"]), use_container_width=True, hide_index=True)

        st.subheader("Top 25 características por importancia en `train` (Fase 3)")
        st.dataframe(df_imp.head(25), use_container_width=True, hide_index=True)

    with tab3:
        st.subheader("Comparación experimental: Distancia Manhattan vs. BFS (`train`)")
        st.dataframe(pd.DataFrame(res_f3["manhattan_vs_bfs"]["tabla_comparativa"]), use_container_width=True, hide_index=True)
        st.json(res_f3["manhattan_vs_bfs"]["validacion_bfs_vs_dist_min_registrada"])

    with tab4:
        st.subheader("Comparar distribución en `train_fe` por clase")
        num_opts = [
            "dist_bfs_min_normal",
            "dist_bfs_min_todos",
            "dist_manhattan_min_todos",
            "fantasmas_normales_cercanos_6",
            "fantasmas_normales_cercanos_4",
            "tiempo_poder",
            "comida_restante",
            "turno",
            "prob_mov_fantasma",
            "agresividad",
        ]
        var_sel = st.selectbox("Variable numérica", num_opts)
        fig, ax = plt.subplots(figsize=(8, 4))
        s0 = train_fe.loc[train_fe["pierde_vida"] == 0, var_sel].dropna().astype(float)
        s1 = train_fe.loc[train_fe["pierde_vida"] == 1, var_sel].dropna().astype(float)
        ax.hist([s0, s1], bins=20, density=True, label=["pierde_vida=0", "pierde_vida=1"], color=["#2b7bba", "#d95f02"], alpha=0.75)
        ax.set_title(f"Densidad de {var_sel} en train_fe")
        ax.legend()
        st.pyplot(fig)
        plt.close(fig)


def vista_entrenamiento() -> None:
    st.header("3. Entrenamiento Interactivo (Validación Agrupada por `partida_id`)")
    st.caption("Ejecuta entrenamiento real con `StratifiedGroupKFold` sobre `train` y evalúa en `val` sin tocar `test`.")

    res_f3 = cargar_json(str(F3_DIR / "resumen_fase3.json"))
    train_fe = cargar_csv(str(DATA_DIR / "train_fe.csv"))
    val_fe = cargar_csv(str(DATA_DIR / "val_fe.csv"))

    c1, c2, c3 = st.columns(3)
    modelo_sel = c1.selectbox("Modelo", ["RandomForestClassifier", "DecisionTreeClassifier", "LogisticRegression"])
    n_folds = c2.selectbox("Folds agrupados (`StratifiedGroupKFold`)", [3, 5], index=0)
    umbral_eval = c3.slider("Umbral de decisión en `val`", min_value=0.20, max_value=0.80, value=0.37, step=0.01)

    with st.expander("Configurar hiperparámetros", expanded=True):
        if modelo_sel == "LogisticRegression":
            col_a, col_b = st.columns(2)
            c_val = col_a.select_slider("Regularización C", options=[0.05, 0.1, 0.25, 1.0, 2.0, 5.0], value=0.25)
            cw_val = col_b.selectbox("class_weight", [None, "balanced"], index=1)
        elif modelo_sel == "DecisionTreeClassifier":
            col_a, col_b, col_c = st.columns(3)
            md = col_a.slider("max_depth", 4, 20, 10)
            msl = col_b.slider("min_samples_leaf", 5, 50, 20)
            mln = col_c.slider("max_leaf_nodes", 32, 1024, 256, step=32)
        else:
            col_a, col_b, col_c, col_d = st.columns(4)
            n_est = col_a.slider("n_estimators", 50, 250, 120, step=10)
            md = col_b.slider("max_depth", 6, 22, 16)
            mln = col_c.slider("max_leaf_nodes", 128, 1500, 512, step=64)
            msl = col_d.slider("min_samples_leaf", 2, 25, 8)

    if st.button("Ejecutar entrenamiento agrupado", type="primary"):
        features = res_f3["seleccion"]["features_seleccionadas"]
        cat_cols = [c for c in features if pd.api.types.is_string_dtype(train_fe[c]) or train_fe[c].dtype == object]
        num_cols = [c for c in features if c not in cat_cols]

        def _make_pipe() -> Pipeline:
            num_steps: list[tuple[str, Any]] = [("imp", SimpleImputer(strategy="median"))]
            if modelo_sel == "LogisticRegression":
                num_steps.append(("scaler", StandardScaler()))
            prep = ColumnTransformer(
                [
                    ("num", Pipeline(num_steps), num_cols),
                    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", max_categories=35, sparse_output=False))]), cat_cols),
                ],
                remainder="drop",
            )
            if modelo_sel == "LogisticRegression":
                clf = LogisticRegression(C=c_val, class_weight=cw_val, max_iter=1000, random_state=42)
            elif modelo_sel == "DecisionTreeClassifier":
                clf = DecisionTreeClassifier(max_depth=md, min_samples_leaf=msl, max_leaf_nodes=mln, random_state=42)
            else:
                clf = RandomForestClassifier(n_estimators=n_est, max_depth=md, max_leaf_nodes=mln, min_samples_leaf=msl, n_jobs=-1, random_state=42)
            return Pipeline([("prep", prep), ("clf", clf)])

        X_tr = train_fe[features]
        y_tr = train_fe["pierde_vida"].to_numpy(dtype=np.int64)
        groups = train_fe["partida_id"].to_numpy()
        X_va = val_fe[features]
        y_va = val_fe["pierde_vida"].to_numpy(dtype=np.int64)

        cv = StratifiedGroupKFold(n_splits=n_folds)
        barra = st.progress(0, text="Iniciando validación cruzada agrupada...")
        t0 = time.perf_counter()
        fold_res = []
        for idx, (tr_i, va_i) in enumerate(cv.split(X_tr, y_tr, groups=groups), start=1):
            pipe = _make_pipe()
            pipe.fit(X_tr.iloc[tr_i], y_tr[tr_i])
            probs = pipe.predict_proba(X_tr.iloc[va_i])[:, 1]
            preds = (probs >= umbral_eval).astype(np.int64)
            fold_res.append(
                {
                    "fold": idx,
                    "accuracy": accuracy_score(y_tr[va_i], preds),
                    "precision": precision_score(y_tr[va_i], preds, zero_division=0),
                    "recall": recall_score(y_tr[va_i], preds, zero_division=0),
                    "f1": f1_score(y_tr[va_i], preds, zero_division=0),
                    "roc_auc": roc_auc_score(y_tr[va_i], probs),
                }
            )
            barra.progress(idx / (n_folds + 1), text=f"Fold {idx}/{n_folds} completado")

        pipe_full = _make_pipe()
        pipe_full.fit(X_tr, y_tr)
        val_probs = pipe_full.predict_proba(X_va)[:, 1]
        val_preds = (val_probs >= umbral_eval).astype(np.int64)
        dur = time.perf_counter() - t0
        barra.progress(1.0, text=f"Entrenamiento completado en {dur:.2f} s")

        df_folds = pd.DataFrame(fold_res).round(4)
        st.subheader("Resultados por fold en `train`")
        st.dataframe(df_folds, use_container_width=True, hide_index=True)

        st.subheader(f"Evaluación en `val` (umbral = {umbral_eval:.2f})")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Accuracy", f"{accuracy_score(y_va, val_preds):.4f}")
        m2.metric("Precision", f"{precision_score(y_va, val_preds, zero_division=0):.4f}")
        m3.metric("Recall", f"{recall_score(y_va, val_preds, zero_division=0):.4f}")
        m4.metric("F1-Score", f"{f1_score(y_va, val_preds, zero_division=0):.4f}")
        m5.metric("ROC-AUC", f"{roc_auc_score(y_va, val_probs):.4f}")

        cm = confusion_matrix(y_va, val_preds, labels=[0, 1])
        st.write(pd.DataFrame(cm, index=["Real 0", "Real 1"], columns=["Pred 0", "Pred 1"]))


def vista_evaluacion() -> None:
    st.header("4. Evaluación Completa, Comparativa y Exportación")
    res_f4 = cargar_json(str(F4_DIR / "resumen_experimentos_fase4.json"))
    df_etapas = cargar_csv(str(F4_DIR / "tabla_4_etapas_3_modelos.csv"))
    df_hpo = cargar_csv(str(F4_DIR / "busqueda_hiperparametros.csv"))
    df_seg = cargar_csv(str(F4_DIR / "errores_por_mapa_estrategia.csv"))

    camp = res_f4["campeon"]
    t_opt = camp["test_eval_umbral_val"]
    u_opt = camp["ajuste_umbral_val"]["umbral_optimo_val"]
    cm = t_opt["confusion_matrix"]

    st.subheader(f"Modelo Campeón Persistido: `{camp['modelo']}` (umbral en `val` = `{u_opt:.2f}`)")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test Accuracy", f"{t_opt['accuracy']:.4f}")
    c2.metric("Test Precision", f"{t_opt['precision']:.4f}")
    c3.metric("Test Recall", f"{t_opt['recall']:.4f}")
    c4.metric("Test F1", f"{t_opt['f1']:.4f}")
    c5.metric("Test ROC-AUC", f"{t_opt['roc_auc']:.4f}")

    col_exp1, col_exp2 = st.columns(2)
    with col_exp1:
        csv_bytes = df_etapas.to_csv(index=False, encoding="utf-8").encode("utf-8")
        st.download_button(
            label="Exportar tabla 4 etapas × 3 modelos (CSV)",
            data=csv_bytes,
            file_name="ghostpredict_evaluacion_4_etapas.csv",
            mime="text/csv",
        )
    with col_exp2:
        pdf_bytes = construir_pdf_evaluacion(res_f4, df_etapas)
        st.download_button(
            label="Exportar reporte completo de evaluación (PDF)",
            data=pdf_bytes,
            file_name="ghostpredict_reporte_evaluacion.pdf",
            mime="application/pdf",
        )

    st.subheader("Comparativa consolidada: 3 modelos × 4 etapas")
    st.dataframe(df_etapas, use_container_width=True, hide_index=True)

    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.image(str(F4_DIR / "figuras/01_comparacion_4_etapas.png"), use_container_width=True)
    with col_img2:
        st.image(str(F4_DIR / "figuras/02_matriz_confusion_y_errores.png"), use_container_width=True)

    with st.expander("Búsqueda de hiperparámetros (Etapa 4) y desglose de errores"):
        st.markdown("**Configuraciones evaluadas (`StratifiedGroupKFold` en `train`):**")
        st.dataframe(df_hpo, use_container_width=True, hide_index=True)
        st.markdown(f"**Matriz de confusión en `test` (umbral {u_opt:.2f}):** `TN={cm['tn']:,}`, `FP={cm['fp']:,}`, `FN={cm['fn']:,}`, `TP={cm['tp']:,}`")
        st.dataframe(df_seg, use_container_width=True, hide_index=True)


def _inicializar_estado_prediccion(val_sample: pd.Series) -> dict[str, Any]:
    return {
        "mapa_id": str(val_sample["mapa_id"]),
        "turno": int(val_sample["turno"]),
        "estrategia": str(val_sample["estrategia"]),
        "prob_mov_fantasma": float(val_sample["prob_mov_fantasma"]) if pd.notna(val_sample["prob_mov_fantasma"]) else 0.70,
        "agresividad": float(val_sample["agresividad"]) if pd.notna(val_sample["agresividad"]) else 0.75,
        "vidas": int(val_sample["vidas"]) if pd.notna(val_sample["vidas"]) else 3,
        "puntuacion": int(val_sample["puntuacion"]) if pd.notna(val_sample["puntuacion"]) else 0,
        "comida_restante": int(val_sample["comida_restante"]) if pd.notna(val_sample["comida_restante"]) else 60,
        "pildoras_restantes": int(val_sample["pildoras_restantes"]) if pd.notna(val_sample["pildoras_restantes"]) else 4,
        "tiempo_poder": int(val_sample["tiempo_poder"]),
        "poder_activo": int(val_sample["poder_activo"]),
        "dist_comida": int(val_sample["dist_comida"]) if pd.notna(val_sample["dist_comida"]) else 1,
        "dist_pildora": int(val_sample["dist_pildora"]) if pd.notna(val_sample["dist_pildora"]) else 4,
        "pacman_x": int(val_sample["pacman_x"]) if pd.notna(val_sample["pacman_x"]) else 1,
        "pacman_y": int(val_sample["pacman_y"]) if pd.notna(val_sample["pacman_y"]) else 1,
        "direccion": str(val_sample["direccion"]),
        **{
            f"ghost_x_{g}": int(val_sample[f"ghost_x_{g}"]) if pd.notna(val_sample[f"ghost_x_{g}"]) else 7
            for g in FANTASMAS
        },
        **{
            f"ghost_y_{g}": int(val_sample[f"ghost_y_{g}"]) if pd.notna(val_sample[f"ghost_y_{g}"]) else 7
            for g in FANTASMAS
        },
        **{f"direccion_fantasma_{g}": str(val_sample[f"direccion_fantasma_{g}"]) for g in FANTASMAS},
        **{f"estado_fantasma_{g}": str(val_sample[f"estado_fantasma_{g}"]) for g in FANTASMAS},
    }


def vista_prediccion() -> None:
    st.header("5. Predicción Interactiva en Tablero `15×13`")
    artefacto = obtener_modelo_persistido()
    maze_json = cargar_json(str(MAZE_PATH))
    mapas_dict = {m["mapa_id"]: m for m in maze_json["mapas"]}
    val_df = cargar_csv(str(DATA_DIR / "val.csv"), nrows=500)

    if "pred_state" not in st.session_state:
        fila_ini = val_df.dropna(subset=["pacman_x", "pacman_y", "ghost_x_blinky", "ghost_y_blinky"]).iloc[0]
        st.session_state["pred_state"] = _inicializar_estado_prediccion(fila_ini)

    b1, b2, b3 = st.columns(3)
    if b1.button("Cargar estado válido de ejemplo (`val`)"):
        validos = val_df.dropna(subset=["pacman_x", "pacman_y", "vidas", "comida_restante", "pildoras_restantes", "dist_comida", "prob_mov_fantasma", "agresividad", "ghost_x_blinky", "ghost_y_blinky", "ghost_x_pinky", "ghost_y_pinky", "ghost_x_inky", "ghost_y_inky", "ghost_x_clyde", "ghost_y_clyde"])
        st.session_state["pred_state"] = _inicializar_estado_prediccion(validos.sample(1).iloc[0])
    if b2.button("Escenario de alto riesgo (fantasma cerca)"):
        st.session_state["pred_state"].update(
            {
                "mapa_id": "M01",
                "turno": 45,
                "pacman_x": 3,
                "pacman_y": 3,
                "ghost_x_blinky": 4,
                "ghost_y_blinky": 3,
                "estado_fantasma_blinky": "normal",
                "ghost_x_pinky": 3,
                "ghost_y_pinky": 5,
                "estado_fantasma_pinky": "normal",
                "ghost_x_inky": 1,
                "ghost_y_inky": 11,
                "estado_fantasma_inky": "normal",
                "ghost_x_clyde": 7,
                "ghost_y_clyde": 7,
                "estado_fantasma_clyde": "normal",
                "tiempo_poder": 0,
                "poder_activo": 0,
            }
        )
    if b3.button("Simular estado inválido (prueba pared `#`)"):
        st.session_state["pred_state"].update({"pacman_x": 0, "pacman_y": 0})

    st_data = st.session_state["pred_state"]

    col_izq, col_der = st.columns([1.15, 1.0])

    with col_izq:
        st.subheader("Configuración del tablero y estado en `t`")
        c_m1, c_m2, c_m3, c_m4 = st.columns(4)
        st_data["mapa_id"] = c_m1.selectbox("Mapa", sorted(mapas_dict.keys()), index=sorted(mapas_dict.keys()).index(st_data["mapa_id"]))
        st_data["turno"] = int(c_m2.number_input("Turno (0..179)", min_value=-5, max_value=200, value=int(st_data["turno"])))
        estrategias = ["aleatorio", "recolector", "evasivo", "hibrido"]
        st_data["estrategia"] = c_m3.selectbox("Estrategia", estrategias, index=estrategias.index(st_data["estrategia"]))
        st_data["vidas"] = int(c_m4.number_input("Vidas (1..3)", min_value=-5, max_value=5, value=int(st_data["vidas"])))

        c_p1, c_p2, c_p3, c_p4 = st.columns(4)
        st_data["prob_mov_fantasma"] = float(c_p1.number_input("prob_mov_fantasma", min_value=0.0, max_value=2.0, value=float(st_data["prob_mov_fantasma"]), step=0.05))
        st_data["agresividad"] = float(c_p2.number_input("agresividad", min_value=0.0, max_value=2.0, value=float(st_data["agresividad"]), step=0.05))
        st_data["puntuacion"] = int(c_p3.number_input("Puntuación", min_value=-10, max_value=10000, value=int(st_data["puntuacion"]), step=10))
        st_data["comida_restante"] = int(c_p4.number_input("Comida restante", min_value=-5, max_value=90, value=int(st_data["comida_restante"])))

        c_r1, c_r2, c_r3, c_r4, c_r5 = st.columns(5)
        st_data["pildoras_restantes"] = int(c_r1.number_input("Píldoras (0..4)", min_value=0, max_value=4, value=int(st_data["pildoras_restantes"])))
        st_data["dist_pildora"] = int(c_r2.number_input("dist_pildora (-1=no)", min_value=-5, max_value=50, value=int(st_data["dist_pildora"])))
        st_data["dist_comida"] = int(c_r3.number_input("dist_comida (-1=no)", min_value=-5, max_value=50, value=int(st_data["dist_comida"])))
        st_data["tiempo_poder"] = int(c_r4.number_input("tiempo_poder (0..13)", min_value=0, max_value=13, value=int(st_data["tiempo_poder"])))
        st_data["poder_activo"] = int(c_r5.selectbox("poder_activo", [0, 1], index=int(st_data["poder_activo"])))

        st.markdown("**Pac-Man (`x`: 0..14, `y`: 0..12)**")
        cp1, cp2, cp3 = st.columns(3)
        st_data["pacman_x"] = int(cp1.number_input("pacman_x", min_value=-2, max_value=20, value=int(st_data["pacman_x"])))
        st_data["pacman_y"] = int(cp2.number_input("pacman_y", min_value=-2, max_value=20, value=int(st_data["pacman_y"])))
        dirs = ["N", "S", "O", "E"]
        st_data["direccion"] = cp3.selectbox("direccion Pac-Man", dirs, index=dirs.index(st_data["direccion"]))

        st.markdown("**Fantasmas (pueden compartir coordenadas `(x, y)`)**")
        for g in FANTASMAS:
            cg1, cg2, cg3, cg4 = st.columns(4)
            st_data[f"ghost_x_{g}"] = int(cg1.number_input(f"{g.capitalize()} x", min_value=-2, max_value=20, value=int(st_data[f"ghost_x_{g}"])))
            st_data[f"ghost_y_{g}"] = int(cg2.number_input(f"{g.capitalize()} y", min_value=-2, max_value=20, value=int(st_data[f"ghost_y_{g}"])))
            st_data[f"direccion_fantasma_{g}"] = cg3.selectbox(f"{g.capitalize()} dir", dirs, index=dirs.index(st_data[f"direccion_fantasma_{g}"]))
            ests = ["normal", "vulnerable"]
            st_data[f"estado_fantasma_{g}"] = cg4.selectbox(f"{g.capitalize()} estado", ests, index=ests.index(st_data[f"estado_fantasma_{g}"]))

    with col_der:
        fantasmas_pos = {
            g: (st_data[f"ghost_x_{g}"], st_data[f"ghost_y_{g}"], st_data[f"estado_fantasma_{g}"])
            for g in FANTASMAS
        }
        fig_tab = dibujar_tablero_maze(mapas_dict[st_data["mapa_id"]], st_data["pacman_x"], st_data["pacman_y"], fantasmas_pos)
        st.pyplot(fig_tab)
        plt.close(fig_tab)

        st.subheader("Resultado de inferencia (modelo persistido)")
        resultado = predecir_estado(st_data, artefacto=artefacto)
        if not resultado["valido"]:
            st.error("Estado inválido — no se generó predicción. Corrige los siguientes errores:")
            for err in resultado["errores"]:
                st.markdown(f"- {err}")
        else:
            r1, r2 = st.columns(2)
            r1.metric("Clase predicha", f"{resultado['clase_predicha']} — {'RIESGO' if resultado['clase_predicha'] == 1 else 'SEGURO'}")
            r2.metric("Probabilidad pierde_vida = 1", f"{resultado['probabilidad_pierde_vida']*100:.2f}%")

            r3, r4 = st.columns(2)
            r3.metric("Umbral utilizado (val)", f"{resultado['umbral_utilizado']:.2f}")
            r4.metric("Modelo activo", resultado["modelo_activo"])

            st.caption(f"Interpretación: {resultado['etiqueta_predicha']}")
            st.json(resultado["resumen_espacial"])
            st.warning(resultado["advertencia_probabilistica"])


def main() -> None:
    st.sidebar.title("👻 GhostPredict")
    st.sidebar.caption("OLC2 · Diciembre 2026")
    vista = st.sidebar.radio(
        "Navegación (5 vistas)",
        [
            "1. Datos",
            "2. Exploración",
            "3. Entrenamiento",
            "4. Evaluación",
            "5. Predicción",
        ],
    )

    try:
        art = obtener_modelo_persistido()
        st.sidebar.success(
            f"Modelo activo: {art['modelo_nombre']}\n"
            f"Umbral: {art['umbral_decision']:.2f} | Features: {len(art['columnas_entrada_modelo'])}"
        )
    except Exception as exc:
        st.sidebar.error(f"Modelo no cargado: {exc}")

    if vista == "1. Datos":
        vista_datos()
    elif vista == "2. Exploración":
        vista_exploracion()
    elif vista == "3. Entrenamiento":
        vista_entrenamiento()
    elif vista == "4. Evaluación":
        vista_evaluacion()
    else:
        vista_prediccion()


if __name__ == "__main__":
    main()
