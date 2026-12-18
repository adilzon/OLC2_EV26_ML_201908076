# Reporte de Fase 4 — Entrenamiento, Ajuste y Evaluación Final (`GhostPredict`)

> **Prevención de fuga:** Todos los experimentos, búsqueda de hiperparámetros (`StratifiedGroupKFold`, 3 folds por `partida_id`) y ajuste de umbral se realizaron exclusivamente sobre `train` y `val`. El conjunto `test` se evaluó una única vez al final sin reajustes.

## 1. Baseline (`DummyClassifier` estrategia `most_frequent`)

- **CV `train` (`N_FOLDS_CV=3`):** Accuracy=0.6744, Precision=0.0000, Recall=0.0000, F1=0.0000, ROC-AUC=0.5000
- **Validación (`val`):** Accuracy=0.6725, F1=0.0000, ROC-AUC=0.5000
- **Test (`test`, referencia):** Accuracy=0.6931, F1=0.0000, ROC-AUC=0.5000

## 2. Tabla consolidada: 3 modelos × 4 etapas experimentales

| Etapa | Modelo | Features | CV Acc | CV Prec | CV Rec | CV F1 | CV ROC-AUC | Val Acc | Val Prec | Val Rec | Val F1 | Val ROC-AUC | Tiempo fit (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Preproc. básico | `LogisticRegression` | 48 | 0.8204 | 0.7401 | 0.6910 | 0.7147 | 0.8922 | 0.8212 | 0.7578 | 0.6673 | 0.7096 | 0.8942 | 5.09 |
| 1. Preproc. básico | `DecisionTree` | 48 | 0.8035 | 0.7122 | 0.6657 | 0.6881 | 0.8681 | 0.8153 | 0.7394 | 0.6732 | 0.7048 | 0.8816 | 2.60 |
| 1. Preproc. básico | `RandomForest` | 48 | 0.8196 | 0.7661 | 0.6420 | 0.6986 | 0.8894 | 0.8192 | 0.7709 | 0.6373 | 0.6978 | 0.8907 | 5.70 |
| 2. Limpieza ampliada | `LogisticRegression` | 48 | 0.8227 | 0.7451 | 0.6921 | 0.7176 | 0.8943 | 0.8227 | 0.7617 | 0.6676 | 0.7115 | 0.8970 | 1.24 |
| 2. Limpieza ampliada | `DecisionTree` | 48 | 0.8072 | 0.7126 | 0.6840 | 0.6980 | 0.8762 | 0.8159 | 0.7382 | 0.6784 | 0.7071 | 0.8884 | 1.59 |
| 2. Limpieza ampliada | `RandomForest` | 48 | 0.8275 | 0.7601 | 0.6869 | 0.7216 | 0.8978 | 0.8296 | 0.7730 | 0.6792 | 0.7231 | 0.9004 | 3.85 |
| 3. Selección features | `LogisticRegression` | 28 | 0.8205 | 0.7416 | 0.6887 | 0.7141 | 0.8926 | 0.8216 | 0.7608 | 0.6641 | 0.7092 | 0.8961 | 0.87 |
| 3. Selección features | `DecisionTree` | 28 | 0.8079 | 0.7131 | 0.6862 | 0.6993 | 0.8762 | 0.8185 | 0.7367 | 0.6939 | 0.7147 | 0.8903 | 0.91 |
| 3. Selección features | `RandomForest` | 28 | 0.8305 | 0.7618 | 0.6975 | 0.7282 | 0.9011 | 0.8317 | 0.7718 | 0.6902 | 0.7287 | 0.9048 | 3.11 |
| 4. Ing. features + ajuste | `LogisticRegression` | 51 | 0.8075 | 0.6626 | 0.8335 | 0.7383 | 0.8968 | 0.8160 | 0.6826 | 0.8193 | 0.7447 | 0.8987 | 1.51 |
| 4. Ing. features + ajuste | `DecisionTree` | 51 | 0.8041 | 0.7317 | 0.6293 | 0.6766 | 0.8765 | 0.8125 | 0.7492 | 0.6428 | 0.6919 | 0.8866 | 1.45 |
| 4. Ing. features + ajuste | `RandomForest` | 51 | 0.8333 | 0.7633 | 0.7074 | 0.7342 | 0.9040 | 0.8381 | 0.7786 | 0.7066 | 0.7408 | 0.9095 | 10.15 |

## 3. Búsqueda de hiperparámetros en Etapa 4 (`StratifiedGroupKFold` sobre `train`)

| Modelo | Configuración | CV ROC-AUC | CV F1 | Val ROC-AUC | Val F1 | Tiempo CV (s) | Tiempo fit (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `LogisticRegression` | `{'C': 0.1, 'class_weight': None, 'max_iter': 1000}` | 0.8968 | 0.7235 | 0.8989 | 0.7165 | 3.21 | 1.39 |
| `LogisticRegression` | `{'C': 1.0, 'class_weight': None, 'max_iter': 1000}` | 0.8968 | 0.7239 | 0.8989 | 0.7167 | 4.35 | 1.60 |
| `LogisticRegression` | `{'C': 0.25, 'class_weight': 'balanced', 'max_iter': 1000}` | 0.8968 | 0.7383 | 0.8987 | 0.7447 | 3.62 | 1.51 |
| `LogisticRegression` | `{'C': 2.0, 'class_weight': 'balanced', 'max_iter': 1000}` | 0.8968 | 0.7381 | 0.8987 | 0.7447 | 3.94 | 1.50 |
| `DecisionTree` | `{'max_depth': 8, 'min_samples_leaf': 20, 'max_leaf_nodes': 128}` | 0.8765 | 0.6766 | 0.8866 | 0.6919 | 3.44 | 1.45 |
| `DecisionTree` | `{'max_depth': 10, 'min_samples_leaf': 20, 'max_leaf_nodes': 256}` | 0.8755 | 0.6941 | 0.8899 | 0.7153 | 3.66 | 1.55 |
| `DecisionTree` | `{'max_depth': 12, 'min_samples_leaf': 15, 'max_leaf_nodes': 384}` | 0.8733 | 0.6920 | 0.8897 | 0.7136 | 3.76 | 1.64 |
| `DecisionTree` | `{'max_depth': 14, 'min_samples_leaf': 30, 'max_leaf_nodes': 512}` | 0.8748 | 0.6926 | 0.8915 | 0.7062 | 3.96 | 1.73 |
| `RandomForest` | `{'n_estimators': 100, 'max_depth': 12, 'max_leaf_nodes': 256, 'min_samples_leaf': 10}` | 0.8965 | 0.7189 | 0.8980 | 0.7218 | 8.29 | 4.02 |
| `RandomForest` | `{'n_estimators': 150, 'max_depth': 14, 'max_leaf_nodes': 512, 'min_samples_leaf': 10}` | 0.9005 | 0.7264 | 0.9039 | 0.7327 | 13.44 | 6.71 |
| `RandomForest` | `{'n_estimators': 200, 'max_depth': 16, 'max_leaf_nodes': 1024, 'min_samples_leaf': 8}` | 0.9031 | 0.7310 | 0.9080 | 0.7382 | 18.90 | 9.08 |
| `RandomForest` | `{'n_estimators': 200, 'max_depth': 18, 'max_leaf_nodes': 1500, 'min_samples_leaf': 5}` | 0.9040 | 0.7342 | 0.9095 | 0.7408 | 20.23 | 10.15 |

## 4. Modelo campeón, ajuste de umbral en `val` y evaluación final en `test`

- **Modelo campeón seleccionado en `train`/`val`:** `RandomForest` con configuración `{'n_estimators': 200, 'max_depth': 18, 'max_leaf_nodes': 1500, 'min_samples_leaf': 5}` (`random_state=42`)
- **Comparación de umbral en `val`:**
  - Umbral por defecto (`0.50`): Accuracy=0.8381, Precision=0.7786, Recall=0.7066, F1=0.7408, ROC-AUC=0.9095
  - Umbral ajustado en `val` (**`0.37`**): Accuracy=0.8248, Precision=0.6997, Recall=0.8146, F1=0.7528, ROC-AUC=0.9095

### Evaluación final congelada en `test` (sin reajustar)

- **Con umbral `0.50`:** Accuracy=0.8356, Precision=0.7471, Recall=0.7018, F1=0.7237, ROC-AUC=0.9025, CM={'tn': 13534, 'fp': 1591, 'fn': 1997, 'tp': 4700}
- **Con umbral ajustado (`0.37`):** Accuracy=0.8146, Precision=0.6607, Recall=0.8141, F1=0.7294, ROC-AUC=0.9025
- **Matriz de confusión final en `test`:** `TN=12,325`, `FP=2,800`, `FN=1,245`, `TP=5,452` (distribución real: `0`=15,125, `1`=6,697)

## 5. Análisis de errores en `test` (`FP` vs `FN`, por `mapa_id` y `estrategia`)

- **Totales:** 4,045 errores de 21,822 estados (`18.54%`), desglosados en `2,800` Falsos Positivos y `1,245` Falsos Negativos.
- **Perfil promedio en errores:** FP={'dist_bfs_min_normal': 3.943, 'tiempo_poder': 0.016, 'prob': 0.549} vs FN={'dist_bfs_min_normal': 7.155, 'tiempo_poder': 0.499, 'prob': 0.222}.

| mapa_id | Estados | Tasa real `pierde_vida` | Tasa error | FP | FN |
|---|---:|---:|---:|---:|---:|
| `M01` | 3,850 | 30.05% | 16.81% | 464 | 183 |
| `M02` | 5,352 | 28.21% | 13.23% | 484 | 224 |
| `M03` | 4,268 | 28.44% | 20.99% | 664 | 232 |
| `M04` | 3,639 | 38.42% | 21.41% | 514 | 265 |
| `M05` | 4,713 | 30.09% | 21.54% | 674 | 341 |

| estrategia | Estados | Tasa real `pierde_vida` | Tasa error | FP | FN |
|---|---:|---:|---:|---:|---:|
| `aleatorio` | 4,311 | 33.73% | 17.21% | 453 | 289 |
| `evasivo` | 6,438 | 28.89% | 15.52% | 757 | 242 |
| `hibrido` | 6,202 | 25.48% | 17.59% | 753 | 338 |
| `recolector` | 4,871 | 37.01% | 24.90% | 837 | 376 |

## 6. Limitaciones técnicas

1. **Estocasticidad intrínseca del simulador:** El movimiento de los fantasmas (`prob_mov_fantasma` y `agresividad`) y estrategias como `aleatorio` introducen incertidumbre irreducible a horizonte de 10 turnos, explicando gran parte de los falsos negativos/positivos en distancias medias.
2. **Modelos tabulares sin memoria secuencial explícita:** Aunque se incorporaron acumulados históricos de eventos hasta `t`, los clasificadores evalúan el instante `t` de forma estática sin capturar secuencias completas de trayectorias recientes `(t-k .. t)`.
3. **Imputación univariada mediana/moda:** Los valores `NA` inyectados en coordenadas de personajes (~1%) se imputan con la mediana global de `train`, lo que puede suavizar casos extremos donde faltan coordenadas simultáneamente.
4. **Representatividad del dominio:** Los resultados reflejan exclusivamente las reglas y políticas sintéticas del simulador GhostPredict (15×13 sin túneles, 4 fantasmas) y no son extrapolables al videojuego comercial ni a jugadores humanos.

## 7. Figuras generadas

- `artifacts/fase4/figuras/01_comparacion_4_etapas.png`
- `artifacts/fase4/figuras/02_matriz_confusion_y_errores.png`
