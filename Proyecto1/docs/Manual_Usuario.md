# GhostPredict — Manual de Usuario

**Sistema:** GhostPredict — Análisis e Inferencia de Riesgo en Entorno Simulado 2D  
**Curso:** Organización de Lenguajes y Compiladores 2 (OLC2) — Proyecto 1  
**Facultad de Ingeniería · Ingeniería en Ciencias y Sistemas · USAC**  
**Periodo:** Escuela de Vacaciones, diciembre 2026

---

## 1. Introducción al Sistema

### 1.1 Propósito de GhostPredict

**GhostPredict** es una aplicación web interactiva de ejecución local diseñada para analizar datos históricos de partidas simuladas en un entorno 2D inspirado en Pac-Man y estimar, a partir del estado observable en un turno `t`, la probabilidad de que Pac-Man pierda al menos una vida dentro de los próximos diez turnos `(t, t+10]`.

La herramienta integra todo el flujo de ciencia de datos: auditoría de fuentes, limpieza y particionamiento por partida, análisis exploratorio, entrenamiento en vivo con validación cruzada agrupada, evaluación comparativa con exportación de reportes y un simulador visual de predicción sobre tablero `15×13`.

### 1.2 Público objetivo

- Estudiantes, docentes y evaluadores del curso **OLC2 (FIUSAC)**.
- Usuarios técnicos interesados en inspeccionar métricas del modelo, explorar patrones espaciales (`Manhattan` vs. `BFS`) y probar escenarios manuales o reales de riesgo sobre los cinco laberintos (`M01`–`M05`).

### 1.3 Requisitos previos del sistema

- **Sistema operativo:** Windows, Linux o macOS.
- **Python:** versión `3.10` o superior (probado en `Python 3.15.3`).
- **Entorno virtual y dependencias:** entorno `.venv` con las librerías listadas en `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `joblib`, `matplotlib`, `streamlit`).
- **Hardware y conectividad:** ejecución **100% local en CPU** y navegador web; **no requiere GPU, conexión a internet ni APIs externas**.
- **Artefactos requeridos:** contar con el modelo persistido `artifacts/modelo/modelo_ghostpredict.joblib` y los datasets/resúmenes en `data/procesado/` y `artifacts/fase1..fase4/` (generados por los scripts `src/fase1_integracion.py` a `src/persistencia_modelo.py`).

### 1.4 Cómo iniciar la aplicación

1. Abre una terminal dentro de la carpeta **`Proyecto1/`** (`OLC2_EV26_ML_201908076\Proyecto1`).
2. Ejecuta el servidor local de Streamlit usando el intérprete del entorno virtual:

```powershell
.venv\Scripts\streamlit.exe run app\app_ghostpredict.py
```

3. Se abrirá automáticamente tu navegador predeterminado (o ingresa manualmente a `http://localhost:8501`).
4. Para detener la aplicación, presiona `Ctrl + C` en la terminal.

---

## 2. Descripción General de la Interfaz y Navegación

Al cargar la aplicación verás dos zonas principales:

1. **Barra lateral izquierda (`👻 GhostPredict` — `OLC2 · Diciembre 2026`):**
   - Selector radial **`Navegación (5 vistas)`** para cambiar en cualquier momento entre:
     1. **`1. Datos`**
     2. **`2. Exploración`**
     3. **`3. Entrenamiento`**
     4. **`4. Evaluación`**
     5. **`5. Predicción`**
   - **Indicador de estado del modelo persistido:** un recuadro verde confirma el modelo cargado en caché (`Modelo activo: RandomForestClassifier | Umbral: 0.37 | Features: 51`), o un mensaje rojo si el archivo `.joblib` aún no existe.
2. **Área principal de trabajo:** muestra el contenido, tablas interactivas, gráficos y controles propios de la vista seleccionada.

### 2.1 Tabla resumen de botones y controles interactivos

| Vista | Control / Botón exacto en pantalla | Tipo | Acción y resultado que produce |
|---|---|---|---|
| Barra lateral | `Navegación (5 vistas)` | Radio | Cambia entre `1. Datos`, `2. Exploración`, `3. Entrenamiento`, `4. Evaluación` y `5. Predicción`. |
| `1. Datos` | `Filtrar por fuente` | Desplegable | Filtra la tabla de limpieza ANTES/DESPUÉS por fuente (`Todas`, `pacman_states`, `games`, `game_metadata`, `ghost_states (...)`). |
| `1. Datos` | `Vista previa de train.csv limpio (primeras 50 filas)` | Panel desplegable | Despliega una muestra tabular de las primeras 50 filas de `data/procesado/train.csv`. |
| `2. Exploración` | `Gráficas EDA` / `Estadísticas y Correlaciones` / `Manhattan vs BFS` / `Explorador Interactivo` | Pestañas | Alterna entre figuras PNG del EDA, descriptivas/importancias, tabla Manhattan vs. BFS y el graficador interactivo. |
| `2. Exploración` | `Variable numérica` | Desplegable | En `Explorador Interactivo`, grafica en vivo el histograma de densidad en `train_fe.csv` comparando `pierde_vida=0` vs. `1`. |
| `3. Entrenamiento` | `Modelo` | Desplegable | Selecciona el clasificador a entrenar: `RandomForestClassifier`, `DecisionTreeClassifier` o `LogisticRegression`. |
| `3. Entrenamiento` | `Folds agrupados (StratifiedGroupKFold)` | Desplegable | Elige `3` o `5` folds agrupados por `partida_id` para validación cruzada sobre `train_fe.csv`. |
| `3. Entrenamiento` | `Umbral de decisión en val` | Deslizador (`0.20`–`0.80`) | Define el punto de corte (`0.37` por defecto) usado para binarizar probabilidades y calcular métricas en folds y `val`. |
| `3. Entrenamiento` | `Configurar hiperparámetros` | Panel desplegable | Muestra controles dinámicos: `Regularización C` y `class_weight` (LR); `max_depth`, `min_samples_leaf`, `max_leaf_nodes` (DT); `n_estimators`, `max_depth`, `max_leaf_nodes`, `min_samples_leaf` (RF). |
| `3. Entrenamiento` | `Ejecutar entrenamiento agrupado` | Botón primario | Lanza el entrenamiento real con barra de progreso por fold, entrena en todo `train` y muestra métricas y matriz de confusión en `val`. |
| `4. Evaluación` | `Exportar tabla 4 etapas × 3 modelos (CSV)` | Botón descarga | Descarga el archivo `ghostpredict_evaluacion_4_etapas.csv` con la tabla comparativa completa. |
| `4. Evaluación` | `Exportar reporte completo de evaluación (PDF)` | Botón descarga | Genera en memoria y descarga `ghostpredict_reporte_evaluacion.pdf` (2 páginas con métricas, matriz de confusión, gráfico de error y tabla de etapas). |
| `4. Evaluación` | `Búsqueda de hiperparámetros (Etapa 4) y desglose de errores` | Panel desplegable | Despliega la tabla de configuraciones HPO evaluadas, matriz de confusión final en `test` y errores por `mapa_id` y `estrategia`. |
| `5. Predicción` | `Cargar estado válido de ejemplo (val)` | Botón | Rellena todos los campos del tablero con un registro real válido muestreado de `val.csv`. |
| `5. Predicción` | `Escenario de alto riesgo (fantasma cerca)` | Botón | Configura `M01` con `Blinky` en `(4,3)` y `Pinky` en `(3,5)` cerca de Pac-Man `(3,3)` y `tiempo_poder=0`. |
| `5. Predicción` | `Simular estado inválido (prueba pared #)` | Botón | Asigna `pacman_x=0`, `pacman_y=0` (pared `#`) para verificar el bloqueo de validación sin predicción. |
| `5. Predicción` | Controles de estado en `t`: `Mapa`, `Turno (0..179)`, `Estrategia`, `Vidas (1..3)`, `prob_mov_fantasma`, `agresividad`, `Puntuación`, `Comida restante`, `Píldoras (0..4)`, `dist_pildora (-1=no)`, `dist_comida (-1=no)`, `tiempo_poder (0..13)`, `poder_activo` | Selectores / numéricos | Configuran los parámetros observables del juego y estado actual de Pac-Man. |
| `5. Predicción` | `pacman_x`, `pacman_y`, `direccion Pac-Man` y por fantasma (`Blinky`, `Pinky`, `Inky`, `Clyde`): `<Fantasma> x`, `<Fantasma> y`, `<Fantasma> dir`, `<Fantasma> estado` | Numéricos / selectores | Ubican entidades en el tablero `15×13`, actualizan el gráfico y disparan la validación e inferencia con `modelo_ghostpredict.joblib`. |

---

## 3. Guía Paso a Paso por Vista

### 3.1 Vista `1. Datos`

Permite verificar la integridad de las seis fuentes originales (`games.csv`, `pacman_states.csv`, `ghost_states.csv`, `game_events.csv`, `game_metadata.csv` y `maze_layouts.json`), los resultados de limpieza y las particiones sin modificar los archivos fuente.

**Pasos de uso:**
1. En la barra lateral, selecciona **`1. Datos`**.
2. Revisa los cuatro indicadores superiores: **`Partidas únicas`** (`1,530`), **`Estados integrados`** (`138,234`), **`Columnas limpias`** (`65`) y **`Fugas temporales`** (`0`).
3. Consulta la tabla **`Auditoría de fuentes originales (Fase 1)`** para revisar filas brutas, duplicados exactos eliminados, clave lógica y nulos.
4. Revisa las tablas **`Laberintos (maze_layouts.json)`** (`M01`–`M05`, `15×13`) y **`Particiones agrupadas por partida_id (70/15/15)`** (`train`, `val` y `test` con partidas completamente disjuntas).
5. En **`Resumen de limpieza ANTES / DESPUÉS (Fase 2)`**, usa el menú desplegable **`Filtrar por fuente`** (`Todas`, `pacman_states`, `games`, `game_metadata`, `ghost_states (...)`) para inspeccionar qué columnas cambiaron de tipo, qué formatos se normalizaron y cuántos valores corruptos pasaron a `NA`.
6. Opcionalmente, abre el desplegable **`Vista previa de train.csv limpio (primeras 50 filas)`** para inspeccionar registros reales.

![Captura de la Vista 1 — Datos](capturas/01_vista_datos.png)
*Qué debe mostrar la captura:* barra lateral con `1. Datos` activo, los 4 indicadores superiores (`1,530`, `138,234`, `65`, `0`), la tabla de auditoría de fuentes y la tabla de particiones `70/15/15` o limpieza filtrable.

---

### 3.2 Vista `2. Exploración`

Presenta el Análisis Exploratorio de Datos (EDA) calculado **exclusivamente sobre el conjunto de entrenamiento (`train`)**, evitando cualquier contaminación con `val` o `test`.

**Pasos de uso:**
1. Selecciona **`2. Exploración`** en la barra lateral.
2. Verifica el resumen superior de `train` (`95,912` filas): **`Clase 0 (Sobrevive)`** (`67.44%`) y **`Clase 1 (Pierde vida)`** (`32.56%`).
3. Navega entre las cuatro pestañas disponibles:
   - **`Gráficas EDA`**: visualiza la distribución de `pierde_vida` por turno, riesgo por mapa y estrategia, histogramas comparativos, matriz de correlaciones y boxplots.
   - **`Estadísticas y Correlaciones`**: consulta la tabla de estadísticas descriptivas (`count`, `mean`, `std`, `min`, percentiles, `max`, `skew`), las tablas **`Riesgo por mapa_id`** (`M01`–`M05`) y **`Riesgo por estrategia`** (`aleatorio`, `recolector`, `evasivo`, `hibrido`), y el **`Top 25 características por importancia en train (Fase 3)`**.
   - **`Manhattan vs BFS`**: analiza la tabla comparativa entre ambas métricas de distancia para los cuatro fantasmas y la validación contra `dist_min_registrada` del simulador (`95.62%` de coincidencia exacta).
   - **`Explorador Interactivo`**: elige cualquier variable clave en el selector **`Variable numérica`** (por ejemplo `dist_bfs_min_normal`, `fantasmas_normales_cercanos_6`, `tiempo_poder`) para graficar en vivo su densidad comparada entre `pierde_vida=0` y `pierde_vida=1`.

![Captura de la Vista 2 — Exploración](capturas/02_vista_exploracion.png)
*Qué debe mostrar la captura:* pestañas de `2. Exploración`, conteos de clase en `train` (`67.44%` vs `32.56%`) y al menos una gráfica o tabla comparativa Manhattan vs. BFS visible.

---

### 3.3 Vista `3. Entrenamiento`

Permite entrenar en vivo uno de los tres algoritmos supervisados sobre `train_fe.csv` utilizando validación cruzada agrupada por `partida_id` (`StratifiedGroupKFold`) y evaluarlo sobre `val_fe.csv` (sin tocar `test`).

**Pasos de uso:**
1. Selecciona **`3. Entrenamiento`** en la barra lateral.
2. Configura los controles superiores:
   - **`Modelo`**: elige entre `RandomForestClassifier`, `DecisionTreeClassifier` o `LogisticRegression`.
   - **`Folds agrupados (StratifiedGroupKFold)`**: selecciona `3` o `5` folds por partida completa.
   - **`Umbral de decisión en val`**: desliza entre `0.20` y `0.80` (por defecto `0.37`).
3. Despliega **`Configurar hiperparámetros`** y ajusta los parámetros del modelo elegido:
   - *LogisticRegression:* **`Regularización C`** (`0.05` a `5.0`) y **`class_weight`** (`None` o `balanced`).
   - *DecisionTreeClassifier:* **`max_depth`**, **`min_samples_leaf`** y **`max_leaf_nodes`**.
   - *RandomForestClassifier:* **`n_estimators`**, **`max_depth`**, **`max_leaf_nodes`** y **`min_samples_leaf`**.
4. Haz clic en el botón **`Ejecutar entrenamiento agrupado`**.
5. Observa la barra de progreso por cada fold; al finalizar se mostrarán:
   - La tabla **`Resultados por fold en train`** (`accuracy`, `precision`, `recall`, `f1`, `roc_auc`).
   - Las cinco métricas resumen en **`Evaluación en val`** junto con la matriz de confusión (`Real 0/1` vs `Pred 0/1`).

![Captura de la Vista 3 — Entrenamiento](capturas/03_vista_entrenamiento.png)
*Qué debe mostrar la captura:* selección de modelo e hiperparámetros, barra de progreso completada tras pulsar `Ejecutar entrenamiento agrupado`, tabla de resultados por fold y métricas en `val`.

---

### 3.4 Vista `4. Evaluación`

Concentra los resultados experimentales oficiales de la Fase 4 y permite exportar los reportes consolidados.

**Pasos de uso:**
1. Selecciona **`4. Evaluación`** en la barra lateral.
2. Consulta en la parte superior las métricas congeladas en `test` del **`Modelo Campeón Persistido: RandomForest (umbral en val = 0.37)`**: **`Test Accuracy`** (`0.8146`), **`Test Precision`** (`0.6607`), **`Test Recall`** (`0.8141`), **`Test F1`** (`0.7294`) y **`Test ROC-AUC`** (`0.9025`).
3. Revisa la tabla **`Comparativa consolidada: 3 modelos × 4 etapas`** y las dos gráficas comparativas (`01_comparacion_4_etapas.png` y `02_matriz_confusion_y_errores.png`).
4. Abre el desplegable **`Búsqueda de hiperparámetros (Etapa 4) y desglose de errores`** para inspeccionar todas las configuraciones evaluadas, la matriz de confusión en `test` (`TN=12,325`, `FP=2,800`, `FN=1,245`, `TP=5,452`) y el detalle de errores por mapa y estrategia.
5. Para descargar los reportes a tu computadora:
   - Haz clic en **`Exportar tabla 4 etapas × 3 modelos (CSV)`** para guardar `ghostpredict_evaluacion_4_etapas.csv`.
   - Haz clic en **`Exportar reporte completo de evaluación (PDF)`** para descargar `ghostpredict_reporte_evaluacion.pdf` (documento de 2 páginas con resumen, matriz de confusión, gráfico de errores por estrategia y tabla comparativa).

![Captura de la Vista 4 — Evaluación](capturas/04_vista_evaluacion.png)
*Qué debe mostrar la captura:* métricas del campeón en `test` (`Accuracy 0.8146`, `F1 0.7294`, `ROC-AUC 0.9025`), botones de descarga CSV y PDF, tabla `3 modelos × 4 etapas` y gráficas de comparación/matriz de confusión.

---

### 3.5 Vista `5. Predicción` (Tablero Interactivo `15×13`)

Esta vista carga directamente el artefacto `modelo_ghostpredict.joblib` **sin reentrenar** y permite evaluar escenarios reales o personalizados sobre el tablero.

**Flujo paso a paso:**
1. Selecciona **`5. Predicción`** en la barra lateral.
2. *(Opcional — carga rápida)* Utiliza los botones superiores:
   - **`Cargar estado válido de ejemplo (val)`**: rellena el formulario con una observación real aleatoria de validación.
   - **`Escenario de alto riesgo (fantasma cerca)`**: posiciona a `Blinky` y `Pinky` cerca de Pac-Man en `M01` con `tiempo_poder = 0`.
   - **`Simular estado inválido (prueba pared #)`**: coloca a Pac-Man en `(0, 0)` sobre una pared `#` para comprobar el bloqueo de validación.
3. **Configurar el mapa y variables globales del estado `t`:**
   - Selecciona **`Mapa`** (`M01`–`M05`), **`Turno (0..179)`**, **`Estrategia`** (`aleatorio`, `recolector`, `evasivo`, `hibrido`) y **`Vidas (1..3)`**.
   - Ajusta **`prob_mov_fantasma`**, **`agresividad`**, **`Puntuación`** y **`Comida restante`**.
   - Define **`Píldoras (0..4)`**, **`dist_pildora (-1=no)`**, **`dist_comida (-1=no)`**, **`tiempo_poder (0..13)`** y **`poder_activo`** (`0` o `1`).
4. **Ubicar a Pac-Man y los 4 fantasmas en el tablero `15×13`:**
   - El origen `(0, 0)` está en la esquina superior izquierda (`x` columna `0..14`, `y` fila `0..12`). Las celdas azul oscuro son paredes (`#`) y las oscuras con cuadrícula son transitables (`.`).
   - Configura **`pacman_x`**, **`pacman_y`** y **`direccion Pac-Man`** (`N`, `S`, `O`, `E`).
   - Para cada fantasma (**`Blinky`**, **`Pinky`**, **`Inky`**, **`Clyde`**), define **`x`**, **`y`**, **`dir`** (`N`, `S`, `O`, `E`) y **`estado`** (`normal` o `vulnerable`).
   - *Nota importante:* **dos o más fantasmas sí pueden compartir la misma coordenada `(x, y)`**; en el tablero visual sus marcadores triangulares se desplazan ligeramente dentro de la misma celda para seguir siendo legibles.
5. **Visualizar la predicción:**
   - Si el estado es **válido**, la columna derecha actualiza el tablero y muestra **`Clase predicha`**, **`Probabilidad pierde_vida = 1`**, **`Umbral utilizado (val)`**, **`Modelo activo`**, el JSON de características espaciales calculadas (`dist_bfs_min_normal`, `dist_bfs_min_todos`, `dist_manhattan_min_todos`, etc.) y la advertencia probabilística.
   - Si el estado es **inválido**, aparece un cuadro rojo (**`Estado inválido — no se generó predicción. Corrige los siguientes errores:`**) enumerando cada regla incumplida, sin emitir predicción.

#### Casos de prueba guiados para el evaluador (verificación en < 2 minutos)

##### Prueba A — Escenario seguro (inmunidad activa)
1. En `5. Predicción`, configura los siguientes valores exactos:
   - **Globales:** `Mapa = M01`, `Turno (0..179) = 45`, `Estrategia = hibrido`, `Vidas (1..3) = 3`, `prob_mov_fantasma = 0.70`, `agresividad = 0.75`, `Puntuación = 230`, `Comida restante = 62`, `Píldoras (0..4) = 3`, `dist_pildora (-1=no) = 6`, `dist_comida (-1=no) = 1`, `tiempo_poder (0..13) = 8`, `poder_activo = 1`.
   - **Pac-Man:** `pacman_x = 3`, `pacman_y = 3`, `direccion Pac-Man = E`.
   - **Fantasmas (todos `vulnerable`):** `Blinky (11, 9, N)`, `Pinky (13, 3, O)`, `Inky (1, 11, N)`, `Clyde (7, 7, O)`.
2. **Resultado esperado en pantalla:**
   - Tablero `M01` con los 4 fantasmas en azul (estado `vulnerable`).
   - `Clase predicha`: **`0 — SEGURO`**.
   - `Probabilidad pierde_vida = 1`: **`3.01%`** (`0.0301 < 0.37`).
   - `resumen_espacial`: `"dist_bfs_min_normal": null` (no hay fantasmas normales), `"dist_bfs_min_todos": 10.0`, `"dist_manhattan_min_todos": 8.0`, `"fantasmas_normales_cercanos_4": 0`.

##### Prueba B — Escenario crítico de alto riesgo (con fantasmas compartiendo celda)
1. Haz clic en **`Escenario de alto riesgo (fantasma cerca)`** (o configura manualmente):
   - **Globales:** `Mapa = M01`, `Turno (0..179) = 45`, `Estrategia = recolector`, `Vidas (1..3) = 3`, `prob_mov_fantasma = 0.70`, `agresividad = 0.75`, `Puntuación = 180`, `Comida restante = 66`, `Píldoras (0..4) = 4`, `dist_pildora (-1=no) = 2`, `dist_comida (-1=no) = 1`, `tiempo_poder (0..13) = 0`, `poder_activo = 0`.
   - **Pac-Man:** `pacman_x = 3`, `pacman_y = 3`, `direccion Pac-Man = E`.
   - **Fantasmas (todos `normal`, compartiendo celda `(4, 3)`):** `Blinky (4, 3, O)`, `Pinky (4, 3, S)`, `Inky (1, 11, N)`, `Clyde (7, 7, O)`.
2. **Resultado esperado en pantalla:**
   - El tablero valida y renderiza a `Blinky` (`B`) y `Pinky` (`P`) compartiendo la casilla `(4, 3)` junto a Pac-Man `(3, 3)`.
   - `Clase predicha`: **`1 — RIESGO`**.
   - `Probabilidad pierde_vida = 1`: **`61.66%`** (`0.6166 >= 0.37`), con `Umbral utilizado (val) = 0.37` y `Modelo activo = RandomForestClassifier`.
   - `resumen_espacial`: `"dist_bfs_min_normal": 1.0`, `"dist_bfs_min_todos": 1.0`, `"dist_manhattan_min_todos": 1.0`, `"fantasmas_normales_cercanos_4": 2`, `"fantasmas_normales_cercanos_6": 2`, más el aviso probabilístico en recuadro amarillo.

##### Prueba C — Validación y recuperación ante estado inválido
1. Partiendo de la Prueba B, haz clic en **`Simular estado inválido (prueba pared #)`** (establece `pacman_x = 0`, `pacman_y = 0`).
2. **Resultado esperado en pantalla:**
   - No se muestra ninguna tarjeta de `Clase predicha` ni probabilidad.
   - Aparece el cuadro rojo: **`Estado inválido — no se generó predicción. Corrige los siguientes errores:`** con el mensaje `- Pac-Man en (0, 0) cae sobre una pared '#' del mapa M01.`.
   - *(Opcional)* Si además cambias `prob_mov_fantasma = 1.50` o `poder_activo = 1` con `tiempo_poder = 0`, el sistema acumula y lista todos los errores simultáneamente.
3. **Pasos para recuperar una predicción válida:**
   - Cambia `pacman_x` a `3` y `pacman_y` a `3` (celda transitable `.` en `M01`), asegurando `prob_mov_fantasma` en `[0.0, 1.0]` y `poder_activo = 0` si `tiempo_poder = 0`.
   - Al actualizarse el formulario, el mensaje rojo desaparece y el panel vuelve a emitir la predicción válida inmediatamente.

![Captura de la Vista 5 — Predicción válida](capturas/05_vista_prediccion_valida.png)
*Qué debe mostrar la captura:* tablero `15×13` con Pac-Man y los 4 fantasmas en celdas transitables, tarjetas de `Clase predicha`, `Probabilidad pierde_vida = 1`, `Umbral utilizado (val) = 0.37`, `resumen_espacial` y advertencia probabilística.

![Captura de la Vista 5 — Rechazo por estado inválido](capturas/06_vista_prediccion_error.png)
*Qué debe mostrar la captura:* tablero con Pac-Man fuera de celda válida (ej. `(0, 0)` sobre pared `#`) y el cuadro rojo `Estado inválido — no se generó predicción. Corrige los siguientes errores:` sin resultados de inferencia.

---

## 4. Interpretación del Resultado, Probabilidad y Umbral de Decisión

### 4.1 Significado de la clase predicha y del umbral (`0.37`)

El clasificador `RandomForestClassifier` estima una probabilidad continua `p = P(pierde_vida = 1 | estado en t)` y la compara contra el umbral calibrado en validación **`0.37`**:

- **`Clase predicha = 1` (`1 — RIESGO`)**: ocurre cuando `p >= 0.37`. Indica que el estado presenta patrones de proximidad, vulnerabilidad o entorno compatibles con una alta probabilidad de perder al menos una vida dentro de los próximos `10` turnos `(t, t+10]`.
- **`Clase predicha = 0` (`0 — SEGURO`)**: ocurre cuando `p < 0.37`. Indica riesgo estimado bajo de pérdida de vida en la ventana `(t, t+10]`.

**¿Por qué se utiliza `0.37` en lugar de `0.50`?**  
Como el evento positivo (`pierde_vida = 1`) representa el `32.56%` de los estados en `train`, reducir el umbral de `0.50` a `0.37` (optimizado exclusivamente sobre `val`) incrementa la capacidad de detectar episodios reales de peligro (`Recall` en `test` sube de `0.7018` a `0.8141` y `F1` de `0.7237` a `0.7294`).

### 4.2 Interpretación del resumen espacial (`resumen_espacial`)

- **`dist_bfs_min_normal`**: cantidad mínima real de pasos ortogonales por pasillos transitables `.` desde Pac-Man hasta el fantasma **en estado `normal`** más cercano (si todos los fantasmas están `vulnerable`, su valor es `null`). Es el predictor individual más influyente del modelo.
- **`dist_bfs_min_todos` vs. `dist_manhattan_min_todos`**: permite observar cuánta distancia adicional imponen los muros entre el camino real (BFS) y la distancia en línea recta (Manhattan).
- **`fantasmas_normales_cercanos_4` / `_6`**: número de fantasmas peligrosos (`normal`) a distancia BFS `<= 4` o `<= 6` pasos.
- **`vecinos_transitables_mapa`**: salidas disponibles (`1` a `4`) en la celda actual de Pac-Man (`1` equivale a un callejón sin salida).

### 4.3 Advertencia obligatoria sobre naturaleza probabilística

> **Aviso:** La probabilidad estimada representa únicamente el **riesgo estadístico** aprendido sobre trazas del simulador **GhostPredict** bajo reglas estocásticas (`prob_mov_fantasma` y `agresividad`). **Un valor alto o bajo no garantiza el resultado futuro**: Pac-Man puede evadir un escenario riesgoso o perder una vida de forma imprevista tras un cambio de dirección dentro de los siguientes 10 turnos.

---

## 5. Solución de Problemas Frecuentes y Mensajes de Error

### 5.1 Problemas de entorno y arranque

| Síntoma / Error | Causa probable | Solución paso a paso |
|---|---|---|
| `No se encontró el modelo persistido en: .../modelo_ghostpredict.joblib` | Aún no se ha ejecutado la persistencia del modelo tras entrenar la Fase 4. | Ejecuta `.venv\Scripts\python.exe src\persistencia_modelo.py` desde `Proyecto1/` y recarga la app. |
| `streamlit.exe` no se reconoce o falla `ModuleNotFoundError` | Se ejecutó fuera de `Proyecto1/` o sin usar el entorno virtual `.venv`. | Sitúate en `OLC2_EV26_ML_201908076\Proyecto1` y ejecuta `.venv\Scripts\streamlit.exe run app\app_ghostpredict.py`. |
| Puerto `8501` ocupado al iniciar | Otra instancia de Streamlit sigue abierta. | Cierra la terminal anterior o inicia en otro puerto con `--server.port 8502`. |
| Los datos en Vistas 1–4 no aparecen | Faltan archivos intermedios en `data/procesado/` o `artifacts/`. | Ejecuta en orden `src\fase1_integracion.py`, `src\fase2_limpieza_eda.py`, `src\fase3_features_seleccion.py` y `src\fase4_entrenamiento_evaluacion.py`. |

### 5.2 Mensajes de error de validación en Vista `5. Predicción`

Cuando algún parámetro incumple el dominio o las reglas de coherencia, el sistema muestra **`Estado inválido — no se generó predicción. Corrige los siguientes errores:`** con alguno de los mensajes exactos de `src/inferencia_ghostpredict.py`:

| Mensaje de error mostrado en pantalla | Causa | Cómo corregirlo |
|---|---|---|
| `Pac-Man en (x, y) cae sobre una pared '#' del mapa M0X.` *(o nombre de un fantasma)* | Las coordenadas `(x, y)` corresponden a un muro del laberinto seleccionado (por ejemplo `(0, 0)`). | Mueve al personaje a una celda oscura transitable (`.`) visible en el tablero. |
| `Pac-Man en (x, y) está fuera del tablero 15×13 (x: 0..14, y: 0..12).` | Se ingresó una coordenada negativa o mayor a `x=14` / `y=12`. | Ajusta `x` dentro de `[0, 14]` y `y` dentro de `[0, 12]`. |
| `'turno'=... está fuera del rango permitido [0, 179].` | El turno es `< 0` o `>= 180`. | Ingresa un entero entre `0` y `179`. |
| `'vidas'=... está fuera del rango permitido [1, 3].` | Las vidas son `<= 0` o `> 3` (un estado vivo observable tiene `1` a `3` vidas). | Ajusta `Vidas (1..3)` a `1`, `2` o `3`. |
| `'prob_mov_fantasma'=... está fuera del rango válido de probabilidad [0.0, 1.0].` | Se ingresó un valor mayor a `1.0` (ej. `1.5`) o menor a `0.0`. | Usa un valor entre `0.0` y `1.0` (en el simulador: `0.50`, `0.70`, `0.90`). |
| `Incoherencia: 'tiempo_poder'=X exige 'poder_activo'=Y, pero se recibió Z.` | `tiempo_poder > 0` con `poder_activo = 0`, o `tiempo_poder = 0` con `poder_activo = 1`. | Sincroniza ambos campos: si `tiempo_poder > 0` pon `poder_activo = 1`; si es `0`, pon `0`. |
| `Incoherencia: 'tiempo_poder'=0, pero los fantasmas [...] figuran como 'vulnerable'.` | Un fantasma tiene estado `vulnerable` cuando no quedan turnos de poder. | Cambia `estado` de esos fantasmas a `normal` o asigna `tiempo_poder > 0` (con `poder_activo = 1`). |
| `Incoherencia: 'pildoras_restantes'=0 requiere 'dist_pildora'=-1 (recibido ...).` | No quedan píldoras (`0`), pero la distancia no es `-1`. | Cambia `dist_pildora (-1=no)` a `-1` cuando `Píldoras` sea `0` (o viceversa, pon `dist_pildora >= 0` si hay píldoras `> 0`). |
| `Incoherencia: 'comida_restante'=0 requiere 'dist_comida'=-1 (recibido ...).` | No queda comida (`0`), pero `dist_comida` no es `-1`. | Cambia `dist_comida (-1=no)` a `-1` cuando `Comida restante` sea `0` (o `>= 0` cuando quede comida). |
