# GhostPredict — Predicción de riesgo en un entorno inspirado en Pac-Man (`Proyecto1`)

**Curso:** Organización de Lenguajes y Compiladores 2 (OLC2) — Proyecto 1  
**Facultad de Ingeniería · Escuela de Ingeniería en Ciencias y Sistemas · USAC**  
**Periodo:** Escuela de Vacaciones, diciembre 2026

---

## 1. Descripción Ejecutiva

**GhostPredict** es una solución de ciencia de datos y aprendizaje automático supervisado para predecir, a partir del estado observable en el turno `t`, si Pac-Man perderá al menos una vida dentro de los próximos diez turnos `(t, t+10]` sobre un simulador 2D discreto (`15×13`, origen `(0,0)` en esquina superior izquierda, movimientos ortogonales sin túneles de borde).

- **Unidad de predicción:** clave compuesta `(partida_id, turno)` (`t ∈ [0, 179]`).
- **Variable objetivo (`pierde_vida`):** `1` si ocurre al menos una pérdida de vida en `(t, t+10]`; `0` en caso contrario.
- **Solución implementada:** pipeline modular libre de fuga temporal con partición agrupada por `partida_id` (`70/15/15`), ingeniería espacial de caminos mínimos por **BFS** vs. distancia Manhattan sobre los cinco mapas (`M01`–`M05`), selección cuantitativa en `train` (`75 → 51` variables), y clasificador campeón **`RandomForestClassifier`** con umbral calibrado en validación (`0.37`).
- **Restricciones cumplidas:** ejecución **100% local en CPU** sin GPU, sin APIs externas ni servicios de pago, sin herramientas prohibidas de AutoML o EDA automático, y sin modificar los archivos originales de entrada.

---

## 2. Requisitos del Sistema y Dependencias

- **Sistema operativo:** Windows, Linux o macOS.
- **Python:** versión `3.10` o superior (probado y ejecutado con `Python 3.15.3`).
- **Dependencias principales** fijadas en [requirements.txt](requirements.txt):
  - `pandas==3.1.2`
  - `numpy==2.5.5`
  - `scikit-learn==1.10.0`
  - `joblib==1.6.0`
  - `matplotlib==3.11.2`
  - `streamlit==1.68.0`
  - `nbformat==5.11.1`, `nbconvert==7.18.0`, `ipykernel==7.4.0` (para la bitácora `.ipynb`)

---

## 3. Instalación y Configuración del Entorno (desde `Proyecto1/`)

### 3.1 Windows (PowerShell)

```powershell
git clone <URL_DEL_REPOSITORIO>
cd OLC2_EV26_ML_201908076\Proyecto1

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

### 3.2 Linux / macOS (Bash)

```bash
git clone <URL_DEL_REPOSITORIO>
cd OLC2_EV26_ML_201908076/Proyecto1

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Estructura de `Proyecto1/`

```text
Proyecto1/
├── README.md                                  # Documentación principal del proyecto
├── requirements.txt                           # Versiones exactas de dependencias
├── GhostPredict_Bitacora_Experimental.ipynb   # Bitácora técnica reproducible ejecutada (Run All)
├── src/                                       # Scripts modulares reproducibles por fase
│   ├── fase1_integracion.py                   # Fase 1: carga UTF-8, auditoría, pivoteo 4→1 y eventos <= t
│   ├── fase2_limpieza_eda.py                  # Fase 2: limpieza de dominios, split por partida_id y EDA
│   ├── fase3_features_seleccion.py            # Fase 3: BFS vs Manhattan, 34 features nuevas y selección
│   ├── fase4_entrenamiento_evaluacion.py      # Fase 4: 4 etapas × 3 modelos, HPO, umbral en val y test
│   ├── persistencia_modelo.py                 # Fase 5: serialización del Pipeline campeón (.joblib + JSON)
│   ├── inferencia_ghostpredict.py             # Módulo reutilizable de validación estricta e inferencia
│   └── generar_pdf_estatico.py                # Genera el reporte PDF estático de evaluación (Fase 4)
├── app/
│   └── app_ghostpredict.py                    # Aplicación web interactiva Streamlit (5 vistas)
├── tests/
│   └── test_validacion_inferencia.py          # Pruebas automatizadas de validación, geometría e inferencia
├── data/
│   └── procesado/                             # Datasets intermedios generados (no modifica datos crudos)
│       ├── ghostpredict_fase1_integrado.csv
│       ├── ghostpredict_fase2_limpio.csv
│       ├── train.csv / val.csv / test.csv
│       └── train_fe.csv / val_fe.csv / test_fe.csv
├── artifacts/                                 # Reportes, auditorías, gráficas y modelo serializado
│   ├── fase1/                                 # reporte_fase1.md, resumen_auditoria_fase1.json
│   ├── fase2/                                 # reportes, particiones_partida_id.json y figuras/*.png
│   ├── fase3/                                 # reporte_fase3_features.md, importancia_features_train.csv
│   ├── fase4/                                 # tabla_4_etapas_3_modelos.csv, HPO, errores, figuras/*.png y reporte PDF
│   └── modelo/                                # modelo_ghostpredict.joblib y metadatos_modelo.json
├── docs/
│   ├── Manual_Tecnico.md                      # Justificación técnica, código real y resultados
│   ├── Manual_Usuario.md                      # Guía de uso de las 5 vistas y casos de prueba
│   └── capturas/                              # Capturas reales de la interfaz (01 a 06)
└── GhostPredict_Estudiantes/                  # Fuentes originales intactas (solo lectura)
    ├── games.csv, pacman_states.csv, ghost_states.csv
    ├── game_events.csv, game_metadata.csv, maze_layouts.json
    └── DICCIONARIO.md, LEEME.md
```

---

## 5. Guía de Ejecución Paso a Paso (desde `Proyecto1/`)

Ejecuta todos los comandos situado dentro de `Proyecto1/` usando el entorno `.venv`:

### 5.1 Pipeline completo de Ciencia de Datos (Fases 1 a 5)

```powershell
# 1. Fase 1: Carga, auditoría referencial e integración sin fuga temporal
.venv\Scripts\python.exe src\fase1_integracion.py

# 2. Fase 2: Limpieza, validación contra maze_layouts.json, split 70/15/15 y EDA en train
.venv\Scripts\python.exe src\fase2_limpieza_eda.py

# 3. Fase 3: Ingeniería espacial (Manhattan vs. BFS) y selección cuantitativa en train
.venv\Scripts\python.exe src\fase3_features_seleccion.py

# 4. Fase 4: Entrenamiento (4 etapas × 3 modelos), HPO, ajuste de umbral y evaluación en test
.venv\Scripts\python.exe src\fase4_entrenamiento_evaluacion.py

# 5. Fase 5: Persistencia del modelo campeón y metadatos
.venv\Scripts\python.exe src\persistencia_modelo.py
```

### 5.2 Inferencia directa por código / CLI (sin reentrenar)

```powershell
.venv\Scripts\python.exe -c "import json; from src.inferencia_ghostpredict import predecir_estado; estado = {'mapa_id':'M01','turno':45,'pacman_x':3,'pacman_y':3,'direccion':'E','estrategia':'recolector','prob_mov_fantasma':0.70,'agresividad':0.75,'vidas':3,'puntuacion':180,'comida_restante':66,'pildoras_restantes':4,'tiempo_poder':0,'poder_activo':0,'dist_comida':1,'dist_pildora':2,'ghost_x_blinky':4,'ghost_y_blinky':3,'direccion_fantasma_blinky':'O','estado_fantasma_blinky':'normal','ghost_x_pinky':4,'ghost_y_pinky':3,'direccion_fantasma_pinky':'S','estado_fantasma_pinky':'normal','ghost_x_inky':1,'ghost_y_inky':11,'direccion_fantasma_inky':'N','estado_fantasma_inky':'normal','ghost_x_clyde':7,'ghost_y_clyde':7,'direccion_fantasma_clyde':'O','estado_fantasma_clyde':'normal'}; print(json.dumps(predecir_estado(estado), ensure_ascii=False, indent=2))"
```

### 5.3 Aplicación interactiva de 5 vistas (Streamlit)

```powershell
.venv\Scripts\streamlit.exe run app\app_ghostpredict.py
```

Abre en tu navegador la URL local `http://localhost:8501`.

### 5.4 Pruebas automatizadas de validación e inferencia

```powershell
.venv\Scripts\python.exe tests\test_validacion_inferencia.py
```

### 5.5 Generación del reporte PDF estático de evaluación (desde `Proyecto1/`)

```powershell
python src/generar_pdf_estatico.py
```

Genera el archivo [artifacts/fase4/reporte_evaluacion_ghostpredict.pdf](artifacts/fase4/reporte_evaluacion_ghostpredict.pdf) a partir de los artefactos de Fase 4, reutilizando `construir_pdf_evaluacion` de la Vista `4. Evaluación`.

---

## 6. Resultados del Modelo Campeón y Documentación

El modelo seleccionado en validación cruzada agrupada (`StratifiedGroupKFold`, `train`) y calibrado en `val` es **`RandomForestClassifier`** (`n_estimators=200`, `max_depth=18`, `max_leaf_nodes=1500`, `min_samples_leaf=5`, `random_state=42`) sobre `51` variables seleccionadas con umbral **`0.37`**:

| Conjunto / Referencia | Umbral | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Baseline `DummyClassifier (most_frequent)` (`val`) | 0.50 | 0.6725 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Baseline `DummyClassifier (most_frequent)` (`test`) | 0.50 | 0.6931 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Campeón `RandomForestClassifier` (`val`) | 0.50 | 0.8381 | 0.7786 | 0.7066 | 0.7408 | 0.9095 |
| **Campeón `RandomForestClassifier` (`val`)** | **0.37** | **0.8248** | **0.6997** | **0.8146** | **0.7528** | **0.9095** |
| Campeón `RandomForestClassifier` (`test` congelado) | 0.50 | 0.8356 | 0.7471 | 0.7018 | 0.7237 | 0.9025 |
| **Campeón `RandomForestClassifier` (`test` congelado)** | **0.37** | **0.8146** | **0.6607** | **0.8141** | **0.7294** | **0.9025** |

Matriz de confusión final en `test` (`21,822` estados, umbral `0.37`): `TN = 12,325`, `FP = 2,800`, `FN = 1,245`, `TP = 5,452`.

### Enlaces directos a documentación y reportes

- **Manual Técnico:** [docs/Manual_Tecnico.md](docs/Manual_Tecnico.md)
- **Manual de Usuario:** [docs/Manual_Usuario.md](docs/Manual_Usuario.md)
- **Bitácora Experimental (Notebook ejecutado):** [GhostPredict_Bitacora_Experimental.ipynb](GhostPredict_Bitacora_Experimental.ipynb)
- **Reportes por fase:** [Fase 1](artifacts/fase1/reporte_fase1.md) · [Fase 2 Limpieza](artifacts/fase2/reporte_limpieza_fase2.md) · [Fase 2 EDA](artifacts/fase2/reporte_eda_train.md) · [Fase 3 Features](artifacts/fase3/reporte_fase3_features.md) · [Fase 4 Evaluación](artifacts/fase4/reporte_fase4_evaluacion.md)
- **Tablas CSV y PDF de resultados:** [Tabla 4 etapas × 3 modelos](artifacts/fase4/tabla_4_etapas_3_modelos.csv) · [Búsqueda HPO](artifacts/fase4/busqueda_hiperparametros.csv) · [Errores por mapa y estrategia](artifacts/fase4/errores_por_mapa_estrategia.csv) · [Reporte PDF de evaluación](artifacts/fase4/reporte_evaluacion_ghostpredict.pdf) *(también exportable en vivo desde la Vista `4. Evaluación` de la app).*
- **Diccionario y guía de datos:** [DICCIONARIO.md](GhostPredict_Estudiantes/DICCIONARIO.md) · [LEEME.md](GhostPredict_Estudiantes/LEEME.md)

> **Integridad de datos:** Los archivos originales en [GhostPredict_Estudiantes](GhostPredict_Estudiantes) permanecen intactos sin modificaciones. Todas las estadísticas, imputadores, escaladores, selectores de variables y umbrales se ajustaron exclusivamente sin fuga de `test` y no se incluyen datos privados externos de evaluación.
