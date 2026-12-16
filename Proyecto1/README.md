# GhostPredict — (`Proyecto1`)

**Proyecto:** GhostPredict — Predicción de riesgo en un entorno inspirado en Pac-Man  
**Curso:** Organización de Lenguajes y Compiladores 2 (OLC2) — Proyecto 1  
**Facultad de Ingeniería · Escuela de Ingeniería en Ciencias y Sistemas · USAC**  
**Periodo:** Escuela de Vacaciones, diciembre 2026

---

## 1. Descripción Ejecutiva

**GhostPredict** aborda la predicción binaria de la etiqueta `pierde_vida` sobre trazas sintéticas de un simulador 2D inspirado en Pac-Man (`15×13`, origen `(0,0)` arriba-izquierda, movimientos ortogonales sin túneles): dado el estado observable `(partida_id, turno)` en `t`, estima si Pac-Man perderá al menos una vida en los próximos diez turnos `(t, t+10]`.

- **Modelo campeón:** `RandomForestClassifier` entrenado sobre `51` variables seleccionadas en `train` (incluyendo distancias de camino mínimo **BFS** sobre los cinco laberintos `M01`–`M05` y conteos diferenciados para fantasmas en estado `normal`), con umbral calibrado en validación **`0.37`**.
- **Ejecución:** **100% local en CPU**, sin GPU, sin APIs externas ni herramientas AutoML/EDA automático.

---

## 2. Requisitos y Configuración del Entorno

- **Python:** `3.10+` (verificado con `Python 3.15.3`).
- **Dependencias principales** en [../requirements.txt](../requirements.txt): `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.10.0`, `joblib==1.6.0`, `matplotlib==3.11.2`, `streamlit==1.68.0`.

Desde la raíz del repositorio (`..`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(En Linux/macOS: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`).*

---

## 3. Contenido de `Proyecto1/` y Módulos Asociados

```text
Proyecto1/
├── README.md                                  # Guía de entrega en Proyecto1
├── GhostPredict_Bitacora_Experimental.ipynb   # Bitácora técnica ejecutable (Run All completo)
├── docs/
│   ├── Manual_Tecnico.md                      # Justificación técnica, métricas y código fuente
│   ├── Manual_Usuario.md                      # Manual de las 5 vistas y casos de prueba guiados
│   └── capturas/                              # Capturas de la aplicación Streamlit (01 a 06)
└── GhostPredict_Estudiantes/                  # Datos originales intactos (solo lectura)
    ├── games.csv, pacman_states.csv, ghost_states.csv
    ├── game_events.csv, game_metadata.csv, maze_layouts.json
    └── DICCIONARIO.md, LEEME.md
```

Módulos y artefactos generados en la raíz del proyecto:
- Scripts del pipeline: [fase1_integracion.py](../src/fase1_integracion.py), [fase2_limpieza_eda.py](../src/fase2_limpieza_eda.py), [fase3_features_seleccion.py](../src/fase3_features_seleccion.py), [fase4_entrenamiento_evaluacion.py](../src/fase4_entrenamiento_evaluacion.py), [persistencia_modelo.py](../src/persistencia_modelo.py), [inferencia_ghostpredict.py](../src/inferencia_ghostpredict.py).
- Interfaz interactiva: [app_ghostpredict.py](../app/app_ghostpredict.py).
- Modelo persistido: [modelo_ghostpredict.joblib](../artifacts/modelo/modelo_ghostpredict.joblib) y [metadatos_modelo.json](../artifacts/modelo/metadatos_modelo.json).

---

## 4. Reproducción Paso a Paso (desde la raíz del repositorio)

```powershell
.venv\Scripts\python.exe src\fase1_integracion.py
.venv\Scripts\python.exe src\fase2_limpieza_eda.py
.venv\Scripts\python.exe src\fase3_features_seleccion.py
.venv\Scripts\python.exe src\fase4_entrenamiento_evaluacion.py
.venv\Scripts\python.exe src\persistencia_modelo.py
.venv\Scripts\streamlit.exe run app\app_ghostpredict.py
```

---

## 5. Resultados y Documentación de Entrega

- **Validación (`val`, umbral `0.37`):** `Accuracy = 0.8248`, `Precision = 0.6997`, `Recall = 0.8146`, **`F1 = 0.7528`**, **`ROC-AUC = 0.9095`**.
- **Test congelado (`test`, umbral `0.37`):** `Accuracy = 0.8146`, `Precision = 0.6607`, `Recall = 0.8141`, **`F1 = 0.7294`**, **`ROC-AUC = 0.9025`** (`TN=12,325`, `FP=2,800`, `FN=1,245`, `TP=5,452`).

### Enlaces directos
- [Manual Técnico](docs/Manual_Tecnico.md)
- [Manual de Usuario](docs/Manual_Usuario.md)
- [Bitácora Experimental (.ipynb)](GhostPredict_Bitacora_Experimental.ipynb)
- [Resultados 4 etapas × 3 modelos (CSV)](../artifacts/fase4/tabla_4_etapas_3_modelos.csv)
- [Reporte de Evaluación Final (Fase 4)](../artifacts/fase4/reporte_fase4_evaluacion.md)
- [Diccionario de Datos](GhostPredict_Estudiantes/DICCIONARIO.md) · [LEEME](GhostPredict_Estudiantes/LEEME.md)

> **Integridad:** Los archivos originales en [GhostPredict_Estudiantes](GhostPredict_Estudiantes) no han sido modificados ni se incluyen datos privados de evaluación.
