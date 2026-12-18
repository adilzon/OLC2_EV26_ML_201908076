# GhostPredict — Manual Técnico

**Proyecto:** GhostPredict — Predicción de riesgo en un entorno inspirado en Pac-Man  
**Curso:** Organización de Lenguajes y Compiladores 2 (OLC2) — Proyecto 1  
**Unidad Académica:** Escuela de Ingeniería en Ciencias y Sistemas, Facultad de Ingeniería, Universidad de San Carlos de Guatemala (FIUSAC)  
**Periodo:** Escuela de Vacaciones, diciembre 2026  
**Versión del artefacto:** `1.0.0` (semilla maestra `random_state = 42`)

---

## 1. Información General y Arquitectura del Sistema

### 1.1 Planteamiento del problema y unidad de predicción

**GhostPredict** formula la predicción de riesgo sobre trazas sintéticas de un simulador 2D inspirado en Pac-Man como un problema de **clasificación binaria supervisada**:

- **Unidad de predicción:** cada estado único identificado por la clave lógica compuesta `(partida_id, turno)`, observado inmediatamente antes de ejecutar la transición correspondiente al turno `t` (`t ∈ [0, 179]`).
- **Variable objetivo (`pierde_vida`):** etiqueta binaria retrospectiva definida sobre la ventana futura de diez transiciones `(t, t+10]`:
  - `1`: ocurre al menos una pérdida de vida en las transiciones que finalizan en los turnos `t+1` a `t+10` inclusive.
  - `0`: no ocurre ninguna pérdida de vida en dicho horizonte (las ventanas negativas truncadas cerca del cierre de la partida fueron excluidas en el origen por el simulador).
- **Alcance del dominio:** el entorno consta de cinco laberintos conexos (`M01`–`M05`) de dimensiones `15×13` (`ancho=15` columnas `x ∈ [0,14]`, `alto=13` filas `y ∈ [0,12]`), origen `(0,0)` en la esquina superior izquierda, movimientos exclusivamente ortogonales (`N`, `S`, `O`, `E`), sin túneles de borde y con cuatro fantasmas (`Blinky`, `Pinky`, `Inky`, `Clyde`). Las predicciones reflejan exclusivamente la dinámica probabilística del simulador y no son extrapolables al videojuego comercial ni a jugadores humanos.

### 1.2 Arquitectura general del pipeline

El proyecto separa estrictamente las responsabilidades por fase para garantizar reproducibilidad y prevenir cualquier fuga de información (*data leakage*):

```text
GhostPredict_Estudiantes/ (solo lectura: 5 CSV + maze_layouts.json)
        │
        ▼
[Fase 1] src/fase1_integracion.py
        ├─► data/procesado/ghostpredict_fase1_integrado.csv (138,234 × 65)
        └─► artifacts/fase1/{reporte_fase1.md, resumen_auditoria_fase1.json}
        │
        ▼
[Fase 2] src/fase2_limpieza_eda.py
        ├─► data/procesado/{ghostpredict_fase2_limpio.csv, train.csv, val.csv, test.csv}
        └─► artifacts/fase2/{particiones_partida_id.json, reporte_limpieza_fase2.md, reporte_eda_train.md, figuras/*.png}
        │
        ▼
[Fase 3] src/fase3_features_seleccion.py
        ├─► data/procesado/{train_fe.csv, val_fe.csv, test_fe.csv} (98 columnas)
        └─► artifacts/fase3/{reporte_fase3_features.md, resumen_fase3.json, importancia_features_train.csv}
        │
        ▼
[Fase 4] src/fase4_entrenamiento_evaluacion.py (+ src/generar_pdf_estatico.py)
        └─► artifacts/fase4/{reporte_fase4_evaluacion.md, resumen_experimentos_fase4.json, *.csv, figuras/*.png, reporte_evaluacion_ghostpredict.pdf}
        │
        ▼
[Fase 5] src/persistencia_modelo.py + src/inferencia_ghostpredict.py + app/app_ghostpredict.py
        └─► artifacts/modelo/{modelo_ghostpredict.joblib, metadatos_modelo.json}
```

El entorno se ejecuta 100% en CPU local (`Python 3.15`, `pandas 3.1.2`, `numpy 2.5.5`, `scikit-learn 1.10.0`, `joblib 1.6.0`, `matplotlib 3.11.2`, `streamlit 1.68.0`), sin GPU, sin APIs externas, sin modelos preentrenados y sin librerías prohibidas de AutoML ni EDA automático.

---

## 2. Integración de Fuentes y Trazabilidad (Fase 1)

### 2.1 Fuentes de datos, claves lógicas y deduplicación exacta

Los archivos de entrada llegan sin ordenamiento garantizado y con duplicados exactos (~3% por tabla), formatos mixtos y valores faltantes. En `src/fase1_integracion.py`, **la deduplicación se ejecutó antes de cualquier unión relacional** y se limitó estrictamente a filas idénticas (`df.drop_duplicates(keep="first")`), postergando la limpieza de dominios y nulos para la Fase 2.

**Justificación técnica:** Unir tablas con filas duplicadas amplifica multiplicativamente las filas en los cruces `N:1` o `1:1` y distorsiona tanto el conteo de eventos acumulados como el peso estadístico de los estados en entrenamiento. Al eliminar únicamente duplicados exactos primero, se demostró que todas las claves lógicas quedan `100%` únicas (`0` conflictos de clave post-deduplicación).

| Fuente | Clave lógica | Filas bruto | Duplicados exactos | Filas post-dedup | Cols | Conflictos clave post-dedup | Nulos post-dedup |
|---|---|---:|---:|---:|---:|---:|---|
| `games.csv` | `partida_id` | 1,575 | 45 | 1,530 | 11 | 0 | `agresividad`: 38 |
| `pacman_states.csv` | `partida_id + turno` | 142,381 | 4,147 | 138,234 | 18 | 0 | `pacman_y`: 1,658; `pildoras_restantes`: 3,455; `dist_comida`: 4,838; `fantasmas_cercanos`: 2,764 |
| `ghost_states.csv` | `partida_id + turno + fantasma` | 569,524 | 16,588 | 552,936 | 7 | 0 | `ghost_x`: 6,635 |
| `game_events.csv` | `partida_id + evento_id` | 40,393 | 1,176 | 39,217 | 6 | 0 | Ninguno |
| `game_metadata.csv` | `partida_id` | 1,575 | 45 | 1,530 | 8 | 0 | `resolucion`: 61 |

En `maze_layouts.json` se verificó la presencia de los 5 mapas (`M01`–`M05`), todos con dimensiones `15×13` válidas (`M01`: 92 celdas transitables, `M02` y `M03`: 90, `M04` y `M05`: 91, cada uno con `4` píldoras). La auditoría referencial confirmó `1,530` partidas únicas en las 5 tablas CSV con **`0` huérfanos** en todos los cruces por `partida_id` y `(partida_id, turno)`, y `0` discrepancias entre `games.mapa_id`, `pacman_states.mapa_id` y `maze_layouts.json`.

### 2.2 Pivoteo de `ghost_states.csv` (`4 → 1`) y prevención del producto cartesiano

Cada estado `(partida_id, turno)` posee exactamente **4 filas** en `ghost_states.csv` (`552,936 / 4 = 138,234`, distribución `{4: 138,234}`). Tras normalizar `fantasma` mediante `strip().lower()` al conjunto canónico `{"Blinky", "Pinky", "Inky", "Clyde"}` (`0` registros no mapeados), se aplicó `pivot(index=["partida_id", "turno"], columns="fantasma_norm", values=["ghost_x", "ghost_y", "direccion_fantasma", "estado_fantasma"])`.

**Justificación técnica:** Unir `pacman_states` o `game_events` directamente con `ghost_states` sin pivotar habría generado al menos un factor `×4` (o un producto cartesiano `4 × k_eventos` por estado), multiplicando la unidad de predicción y violando la independencia de fila por `(partida_id, turno)`.

### 2.3 Agregación temporal de eventos sin fuga futura (`turno_evento <= t`)

`game_events.csv` contiene `39,217` eventos únicos distribuídos en `37,747` pares `(partida_id, turno_evento)`, incluyendo **`1,729` eventos ocurridos en turnos posteriores al último estado etiquetado** de su partida. Además, `392` registros presentaban el sufijo `' pts'` en `valor` (ej. `'10 pts'`), los cuales se parsearon localmente en memoria solo para acumular puntos de `comida`, `poder` y `fantasma_comido` (excluyendo `muerte` cuyo `valor` representa vidas restantes, y `victoria`).

Para alinear el historial de eventos sin fuga temporal se implementó `agregar_eventos_sin_fuga` en `src/fase1_integracion.py` (líneas 397–475):

```python
    acum_vals = acum.groupby("partida_id", sort=False)[cols_suma].cumsum()
    acum_vals = acum_vals.rename(columns=mapa_acum)
    acum_para_asof = pd.concat(
        [acum[["partida_id", "turno_evento"]].rename(columns={"turno_evento": "ev_ultimo_turno_evento"}), acum_vals],
        axis=1,
    )
    acum_para_asof["turno_evento_clave"] = acum["turno_evento"]

    # Alineación temporal estricta: solo eventos con turno_evento <= turno (direction='backward').
    alineado = pd.merge_asof(
        estados_ord,
        acum_ord,
        left_on="turno",
        right_on="turno_evento_clave",
        by="partida_id",
        direction="backward",
        allow_exact_matches=True,
    ).drop(columns=["turno_evento_clave"])
```

**Justificación técnica:** `pd.merge_asof(..., direction="backward", allow_exact_matches=True)` garantiza en tiempo $O(N \log N)$ que para cualquier estado `(partida_id, t)` se recupere exactamente el acumulado hasta el último `turno_evento <= t`. En `t = 0` todos los acumulados quedan en `0`, los `1,729` eventos posteriores al último estado nunca se filtran hacia atrás y la verificación explícita confirmó **`0` fugas temporales** (`ev_ultimo_turno_evento > turno`).

### 2.4 Trazabilidad final de integración (`left join` validado)

Partiendo de `pacman_states` deduplicado (`138,234` filas), se integró `games` (`many_to_one` sobre `partida_id`, omitiendo `mapa_id` duplicado tras validar `0` discrepancias), `game_metadata` (`many_to_one`), `fantasmas_pivot` (`one_to_one` sobre `(partida_id, turno)`) y `eventos_agg` (`one_to_one`). El resultado en `data/procesado/ghostpredict_fase1_integrado.csv` conserva **`138,234` filas × `65` columnas**, con `0` estados descartados y `0` uniones sin correspondencia.

---

## 3. Limpieza, Validación de Dominios y Prevención de Fuga (Fase 2)

### 3.1 Justificación de reglas de limpieza y tratamiento de valores especiales

En `src/fase2_limpieza_eda.py` se distinguieron deliberadamente las mediciones válidas del simulador de los valores corruptos inyectados:

1. **Conservación del centinela válido `-1`:** según `DICCIONARIO.md`, `dist_comida = -1` y `dist_pildora = -1` significan ausencia restante de comida o píldoras (`499` registros con `dist_pildora = -1` y `0` inconsistencias frente a `pildoras_restantes == 0`). Convertirlo a `NaN` habría destruido información real del estado del tablero.
2. **Coincidencia de coordenadas entre fantasmas:** se verificaron y conservaron `9,010` pares de fantasmas compartiendo la misma celda `(x, y)` en un mismo turno, ya que el simulador no restringe ocupación exclusiva por casilla.
3. **Normalización sintáctica y corrección tipográfica:** se eliminaron espacios y discrepancias de capitalización en `direccion` (`5,529`), `estrategia` (`5,546`), `tema_visual` (`3,899`) y `direccion_fantasma_*` (`4,783`–`4,881` por fantasma); se corrigieron errores tipográficos en `estado_fantasma_*` (`'nomral'` → `'normal'`, `'vulnreable'` → `'vulnerable'`, `4,786`–`4,918` registros por fantasma); se removieron sufijos textuales en `tiempo_poder` (`2,764` `' turnos'`), `dist_pildora` (`1,658` `' bloques'`) y `dist_min_registrada` (`2,073` `' bloques'`); y se mapeó `poder_activo` (`'No'`/`'Sí'` → `0`/`1`, `5,529` registros).
4. **Conversión de valores corruptos / fuera de dominio a `NA` (sin imputar antes del split):** para evitar introducir fuga estadística entre particiones, ningún valor nulo fue imputado en Fase 2. Los valores imposibles pasaron a `NA` en tipos enteros/flotantes coherentes (`Int64`/`float64`) para ser imputados exclusivamente con estadísticos de `train` dentro del `Pipeline`:

| Columna | Fuente | Dtype antes → después | Nulos antes → después | Formato/cat. corregidos | Inválidos → NA | Regla aplicada |
|---|---|---|---:|---:|---:|---|
| `direccion` | `pacman_states` | `str` → `string` | 0 → 0 | 5,529 | 0 | Trim + mayúsculas; dominio `{N, S, O, E}` |
| `pacman_x` | `pacman_states` | `int64` → `Int64` | 0 → 1,244 | 0 | 1,244 | Entero en `[0, 14]` y celda `.`; `999 → NA` |
| `vidas` | `pacman_states` | `int64` → `Int64` | 0 → 1,658 | 0 | 1,658 | Entero en `[1, 3]`; `-5 → NA` |
| `puntuacion` | `pacman_states` | `int64` → `Int64` | 0 → 1,244 | 0 | 1,244 | Entero en `[0, 10000]`; centinela `99999999 → NA` |
| `comida_restante` | `pacman_states` | `int64` → `Int64` | 0 → 1,658 | 0 | 1,658 | Entero en `[0, comida_inicial(mapa_id)]`; `-15 → NA` |
| `tiempo_poder` | `pacman_states` | `str` → `Int64` | 0 → 0 | 2,764 | 0 | Eliminar `'turnos'`, entero en `[0, 13]` |
| `dist_pildora` | `pacman_states` | `str` → `Int64` | 0 → 0 | 1,658 | 0 | Eliminar `'bloques'`, entero `>= -1` |
| `movimientos_validos` | `pacman_states` | `int64` → `Int64` | 0 → 1,658 | 0 | 1,658 | Entero en `[1, 4]`; valor `8 → NA` |
| `dist_min_registrada` | `pacman_states` | `str` → `Int64` | 0 → 0 | 2,073 | 0 | Eliminar `'bloques'`, entero `>= 0` |
| `poder_activo` | `pacman_states` | `str` → `Int64` | 0 → 0 | 5,529 | 0 | Mapeo `{'0','No'}→0` y `{'1','Sí'}→1` |
| `estrategia` | `games` | `str` → `string` | 0 → 0 | 5,546 | 0 | Trim + minúsculas; 4 estrategias válidas |
| `prob_mov_fantasma` | `games` | `float64` → `float64` | 0 → 2,845 | 0 | 2,845 | Dominio `{0.50, 0.70, 0.90}`; valor `1.5 → NA` |
| `puntuacion_final` | `games` | `int64` → `Int64` | 0 → 1,377 | 0 | 1,377 | Entero en `[0, 10000]`; `99999999 → NA` |
| `tema_visual` | `game_metadata` | `str` → `string` | 0 → 0 | 3,899 | 0 | Trim + minúsculas; `{azul, clasico, neon}` |
| `volumen` | `game_metadata` | `int64` → `Int64` | 0 → 2,893 | 0 | 2,893 | Entero en `[0, 100]`; `180 → NA` |
| `ghost_y_{blinky,pinky,inky,clyde}` | `ghost_states` | `int64` → `Int64` | 0 → 1,225..1,269 | 0 | 1,225..1,269 | Entero en `[0, 12]` y celda `.`; `-3 → NA` |
| `direccion_fantasma_*` | `ghost_states` | `str` → `string` | 0 → 0 | 4,783..4,881 | 0 | Trim + mayúsculas; `{N, S, O, E}` |
| `estado_fantasma_*` | `ghost_states` | `str` → `string` | 0 → 0 | 4,786..4,918 | 0 | Corrección `'nomral'` / `'vulnreable'` |

En total, las filas se mantuvieron en `138,234` (`0` descartes) y los nulos pasaron de `29,354` (incluidos `1,530` `NA` estructurales de `ev_ultimo_turno_evento` en `t=0`) a `48,907` (`19,553` valores corruptos pasados a `NA`). Se verificaron **`0` coordenadas válidas en rango sobre paredes `#`** de `maze_layouts.json` y **`0` inconsistencias** en las reglas de coherencia `poder_activo == (tiempo_poder > 0)` y `pildoras_restantes == 0 ⇔ dist_pildora == -1`.

### 3.2 Particionamiento agrupado por `partida_id` y controles anti-fuga

Estados consecutivos `(partida_id, t)` y `(partida_id, t+1)` comparten mapa, estrategia, configuración de fantasmas y casi toda la geometría del tablero. Un `train_test_split` aleatorio por fila filtraría información casi idéntica de una misma partida entre entrenamiento y evaluación, inflando artificialmente el desempeño.

Por ello se implementó `dividir_por_partida` en `src/fase2_limpieza_eda.py` (líneas 422–447) usando `GroupShuffleSplit` en dos etapas (`test_size=0.30` y luego `0.50` sobre el resto) con `random_state = 42`:

```python
    splitter_1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    idx_train, idx_temp = next(splitter_1.split(df, df["pierde_vida"], groups=df["partida_id"]))
    train_df = df.iloc[idx_train].copy().reset_index(drop=True)
    temp_df = df.iloc[idx_temp].copy().reset_index(drop=True)

    splitter_2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    idx_val, idx_test = next(splitter_2.split(temp_df, temp_df["pierde_vida"], groups=temp_df["partida_id"]))
    val_df = temp_df.iloc[idx_val].copy().reset_index(drop=True)
    test_df = temp_df.iloc[idx_test].copy().reset_index(drop=True)

    assert ids_train.isdisjoint(ids_val), "Fuga de partidas entre train y val."
    assert ids_train.isdisjoint(ids_test), "Fuga de partidas entre train y test."
    assert ids_val.isdisjoint(ids_test), "Fuga de partidas entre val y test."
```

| Conjunto | Partidas (`partida_id`) | Filas | Proporción filas | `pierde_vida = 1` | `pierde_vida = 0` | Tasa `pierde_vida` |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 1,071 | 95,912 | 69.38% | 31,229 | 64,683 | 32.56% |
| `val` | 229 | 20,500 | 14.83% | 6,714 | 13,786 | 32.75% |
| `test` | 230 | 21,822 | 15.79% | 6,697 | 15,125 | 30.69% |

---

## 4. Análisis Exploratorio de Datos (EDA exclusivo sobre `train`)

Todo el análisis exploratorio se ejecutó **exclusivamente sobre `train`** (`95,912` filas, `1,071` partidas, `0` duplicados), evitando que `val` o `test` influyan en las hipótesis de modelado.

### 4.1 Distribución del objetivo y dinámica temporal

La variable `pierde_vida` presenta un desbalance moderado de aproximadamente `2:1`: **`64,683` estados (`67.44%`) en clase `0`** frente a **`31,229` estados (`32.56%`) en clase `1`**. Como muestra la Figura 1, la probabilidad empírica de perder vida parte cerca de `0%` en `t = 0` (los fantasmas inician en sus esquinas alejados de Pac-Man), asciende rápidamente hasta estabilizarse alrededor de `35%–42%` entre los turnos `20` y `100`, y muestra un repunte al cierre de las partidas largas (`t >= 170`, donde sobreviven pocos registros de partidas límite).

![Distribución de pierde_vida y tasa por turno en Train](../artifacts/fase2/figuras/01_distribucion_pierde_vida.png)

### 4.2 Riesgo por mapa y estrategia

| `mapa_id` | Partidas (`train`) | Filas (`train`) | Tasa `pierde_vida` | `estrategia` | Partidas (`train`) | Filas (`train`) | Tasa `pierde_vida` |
|---|---:|---:|---:|---|---:|---:|---:|
| `M01` | 212 | 18,503 | 33.93% | `recolector` | 267 | 20,125 | 38.73% |
| `M02` | 209 | 20,071 | 30.84% | `aleatorio` | 273 | 21,779 | 37.40% |
| `M03` | 214 | 20,566 | 29.79% | `evasivo` | 276 | 27,118 | 29.72% |
| `M04` | 216 | 15,642 | **40.29%** | `hibrido` | 255 | 26,890 | **26.89%** |
| `M05` | 220 | 21,130 | 29.98% | | | | |

La topología del mapa y la política de movimiento interactúan fuertemente: `M04` registra la tasa más alta de pérdida de vida (`40.29%`) y partidas más cortas (`15,642` filas en `216` partidas), mientras `hibrido` logra la menor mortalidad (`26.89%`) al equilibrar recolección y evasión.

![Tasa de riesgo por mapa y estrategia en Train](../artifacts/fase2/figuras/02_riesgo_por_mapa_y_estrategia.png)

### 4.3 Distribuciones condicionales, correlaciones y colinealidades

Las distribuciones y boxplots por clase confirman que los episodios con `pierde_vida = 1` se concentran en distancias BFS bajas al fantasma más cercano y presencia simultánea de múltiples fantasmas a distancia `<= 4`, mientras `tiempo_poder > 0` desplaza la distribución hacia supervivencia (`clase 0`).

![Distribuciones de variables clave según pierde_vida](../artifacts/fase2/figuras/03_distribucion_variables_clave.png)

![Boxplots comparativos según pierde_vida](../artifacts/fase2/figuras/05_boxplots_variables_clave.png)

El análisis de correlación lineal de Pearson en `train` reveló:
1. **Señales principales sobre `pierde_vida`:** `dist_min_registrada` (`-0.4645`), `fantasmas_cercanos` (`+0.4230`), `poder_activo` (`-0.2179`), `tiempo_poder` (`-0.2163`), `prob_mov_fantasma` (`+0.1308`), `dist_comida` (`+0.1008`) y `agresividad` (`+0.0940`).
2. **Colinealidades estructurales (`|r| >= 0.70`, `19` pares):** redundancias perfectas/casi perfectas entre variables de estado y acumulados de eventos (`vidas` vs. `ev_acum_muerte` `r = -1.0000`; `puntuacion` vs. `ev_acum_puntos` `r = +1.0000`; `pildoras_restantes` vs. `ev_acum_poder` `r = -1.0000`; `comida_restante` vs. `ev_acum_comida` `r = -0.9985`), además de `tiempo_poder` vs. `poder_activo` (`r = +0.8685`).

![Matriz de correlaciones en Train](../artifacts/fase2/figuras/04_correlaciones_numericas.png)

---

## 5. Ingeniería y Selección de Características (Fase 3)

### 5.1 Formulación geométrica: Distancia Manhattan vs. Camino Mínimo BFS

En un laberinto discreto `15×13` con paredes `#` y sin túneles de borde, la distancia Manhattan $d_{\text{Man}} = |x_p - x_g| + |y_p - y_g|$ ignora los obstáculos y actúa únicamente como cota inferior ($d_{\text{Man}} \le d_{\text{BFS}}$). En `src/fase3_features_seleccion.py` (`precomputar_geometria_mapas`, líneas 83–133), se precalcularon las matrices exactas de **camino mínimo ortogonal por BFS** entre todos los pares de celdas transitables `.` de cada mapa (`90`–`92` celdas por mapa; todos verificados como `100%` conexos):

```python
        for src_id, (sx, sy) in enumerate(celdas):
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
```

La función determinista `construir_features` (reutilizada sin cambios en `train`, `val`, `test` e inferencia) consulta `bfs_matrix` en tiempo vectorizado. Cuando Pac-Man o un fantasma carece de coordenadas válidas (`NA`), tanto `dist_manhattan_*` como `dist_bfs_*` toman `NaN` para evitar centinelas artificiales que sesguen correlaciones e imputación.

| Entidad | Válidos (`train`) | `NaN` | Manhattan media | BFS media | Brecha media (BFS − Man) | Brecha máx. | % subestimada por Manhattan | Corr. Manhattan | Corr. BFS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blinky` | 91,896 | 4,016 | 13.100 | 16.474 | +3.374 | 24 | 68.45% | -0.2929 | **-0.3126** |
| `pinky` | 91,935 | 3,977 | 8.807 | 14.172 | +5.365 | 24 | 66.74% | -0.2193 | **-0.2217** |
| `inky` | 91,876 | 4,036 | 6.711 | 7.910 | +1.200 | 22 | 32.06% | -0.4189 | **-0.4337** |
| `clyde` | 91,958 | 3,954 | 7.480 | 9.232 | +1.752 | 24 | 43.43% | -0.3225 | **-0.3283** |
| `min_todos` | 93,880 | 2,032 | 5.213 | 6.534 | +1.321 | 20 | 38.99% | -0.4444 | **-0.4628** |

**Validación contra el simulador:** `dist_bfs_min_todos` coincide exactamente en el **95.62%** de las observaciones válidas con `dist_min_registrada` (las `4,116` discrepancias corresponden al ruido de medición alterada inyectado deliberadamente en los datos crudos).

### 5.2 Nuevas variables creadas y separación de amenaza real

`dist_min_registrada` no distingue si el fantasma más cercano es `normal` o `vulnerable`. Para capturar la dinámica real del juego se construyeron **34 variables derivadas** en `construir_features` (`src/fase3_features_seleccion.py`, líneas 254–330):

1. **Espaciales por fantasma (12):** `dist_manhattan_{g}`, `dist_bfs_{g}` y `brecha_pared_{g} = dist_bfs_{g} - dist_manhattan_{g}`.
2. **Amenaza diferenciada por vulnerabilidad (10):** `dist_bfs_min_normal`, `dist_bfs_min_vulnerable`, `num_fantasmas_normales`, `fantasmas_normales_cercanos_4`, `fantasmas_normales_cercanos_6`, `dist_bfs_min_todos`, `dist_manhattan_min_todos`, `dist_bfs_media_todos`, `brecha_pared_min_todos`, `dif_bfs_vs_registrada`.
3. **Topología de celda en el mapa (4):** `vecinos_transitables_mapa`, `en_callejon_sin_salida`, `en_corredor`, `en_interseccion`.
4. **Recursos, manejo limpio de `-1` e historia hasta `t` (8):** `prop_comida_restante`, `sin_comida`, `sin_pildoras`, `dist_comida_pos`, `dist_pildora_pos` (reemplazando `-1` por `NaN` junto a su indicador binario), `turnos_desde_ultimo_evento`, `tasa_comida_por_turno`, `tasa_muertes_por_turno`.

- **Política para estados sin fantasmas normales o vulnerables:** el caso sin fantasmas vulnerables es el habitual (`poder_activo = 0`, `tiempo_poder = 0` y ningún `estado_fantasma_*` en `'vulnerable'`), mientras que el caso sin fantasmas normales ocurre cuando todos los fantasmas están `'vulnerable'` (`num_fantasmas_normales = 0`). En ambos casos, las distancias al grupo vacío (`dist_bfs_min_vulnerable` o `dist_bfs_min_normal`) quedan como `NaN` sin emitir `RuntimeWarning` y se imputan dentro del `Pipeline` con la mediana calculada solo en `train`; `num_fantasmas_normales`, `estado_fantasma_*`, `poder_activo` y `tiempo_poder` conservan la señal de estado y composición del grupo.

### 5.3 Exclusiones anti-fuga y selección cuantitativa en `train`

- **Excluidas obligatorias (19):** fuga futura (`turnos_finales`, `puntuacion_final`, `vidas_finales`, `resultado_final`), identificadores (`partida_id`, `codigo_sesion`, `semilla_simulacion`), metadatos sintéticos sin efecto causal (`tema_visual`, `volumen`, `resolucion`, `control`, `ruido_aleatorio`, `idioma`), varianza cero (`vidas_iniciales`, `ev_acum_victoria`, `ev_turno_victoria`) y representaciones crudas reemplazadas (`dist_comida`, `dist_pildora`, `ev_ultimo_turno_evento`).
- **Poda por colinealidad `|r| >= 0.99` (4):** `ev_acum_muerte`, `ev_acum_puntos`, `ev_acum_poder`, `ev_acum_comida`.
- **Selección en `train` (`75 → 51` variables):** combinando `RandomForest` importance (`>= 0.005`) y `mutual_info_classif` (`>= 0.015`) ajustados únicamente en `train`, emergieron como líderes **`dist_bfs_min_normal`** (`RF=0.0869`, `MI=0.1536`) y **`fantasmas_normales_cercanos_6`** (`RF=0.0807`, `MI=0.1354`), descartando `24` variables de baja utilidad (como direcciones instantáneas de fantasmas y conteos binarios puntuales de un solo turno).

| Modelo y configuración | N.º features | CV Train ROC-AUC | CV Train PR-AUC | CV Train F1 | Val ROC-AUC | Val PR-AUC | Val F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `DecisionTree` (Todas las válidas) | 79 | 0.8752 | 0.7588 | 0.6959 | 0.8907 | 0.7937 | 0.7176 |
| `DecisionTree` (Con selección) | 51 | 0.8748 | 0.7556 | 0.6941 | 0.8905 | 0.7904 | 0.7146 |
| `RandomForest` (Todas las válidas) | 79 | 0.9041 | 0.8230 | 0.7298 | 0.9083 | 0.8350 | 0.7338 |
| **`RandomForest` (Con selección)** | **51** | **0.9044** | **0.8230** | **0.7315** | **0.9101** | **0.8374** | **0.7371** |

---

## 6. Entrenamiento, Experimentación en 4 Etapas y Evaluación (Fase 4)

### 6.1 Diseño experimental, `Pipeline` anti-fuga y clasificadores evaluados

En `src/fase4_entrenamiento_evaluacion.py` todas las transformaciones dependientes de estadísticos se encapsularon dentro de un `Pipeline` + `ColumnTransformer` (líneas 83–115), ajustándose **exclusivamente dentro de cada fold de `StratifiedGroupKFold(n_splits=3)`** sobre `train` (agrupado por `partida_id`, `random_state=42`):

- **Numéricas:** `SimpleImputer(strategy="median")` + `StandardScaler()` (activado obligatoriamente en `LogisticRegression` para asegurar convergencia y regularización isotrópica).
- **Categóricas:** `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", max_categories=35, sparse_output=False)`.

Se contrastaron cuatro etapas incrementales frente al baseline `DummyClassifier(strategy="most_frequent")` (`Val Acc=0.6725, F1=0.0000, ROC-AUC=0.5000`; `Test Acc=0.6931, F1=0.0000, ROC-AUC=0.5000`):

1. **Etapa 1 (Preprocesamiento básico válido):** dataset de Fase 1 (`48` columnas base sin limpieza de dominio/typos).
2. **Etapa 2 (Limpieza ampliada):** dataset limpio de Fase 2 (`48` columnas base saneadas).
3. **Etapa 3 (Selección de características):** selección base ajustada solo en `train` (`28` columnas base depuradas).
4. **Etapa 4 (Ingeniería de características + HPO):** `51` variables seleccionadas de Fase 3 + búsqueda de hiperparámetros (`4` configuraciones por familia).

| Etapa | Modelo | Feats | CV Acc | CV Prec | CV Rec | CV F1 | CV ROC-AUC | Val Acc | Val Prec | Val Rec | Val F1 | Val ROC-AUC | Fit (s) |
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
| **4. Ing. features + ajuste** | **`RandomForest`** | **51** | **0.8333** | **0.7633** | **0.7074** | **0.7342** | **0.9040** | **0.8381** | **0.7786** | **0.7066** | **0.7408** | **0.9095** | **10.15** |

![Evolución de los 3 modelos en las 4 etapas](../artifacts/fase4/figuras/01_comparacion_4_etapas.png)

### 6.2 Búsqueda de hiperparámetros, selección del campeón y ajuste de umbral en `val`

| Modelo | Configuración (`random_state = 42`) | CV ROC-AUC | CV F1 | Val ROC-AUC | Val F1 | Tiempo CV (s) | Fit (s) |
|---|---|---:|---:|---:|---:|---:|---:|
| `LogisticRegression` | `C=0.1, class_weight=None` | 0.8968 | 0.7235 | 0.8989 | 0.7165 | 3.21 | 1.39 |
| `LogisticRegression` | `C=1.0, class_weight=None` | 0.8968 | 0.7239 | 0.8989 | 0.7167 | 4.35 | 1.60 |
| `LogisticRegression` | `C=0.25, class_weight="balanced"` | 0.8968 | 0.7383 | 0.8987 | 0.7447 | 3.62 | 1.51 |
| `LogisticRegression` | `C=2.0, class_weight="balanced"` | 0.8968 | 0.7381 | 0.8987 | 0.7447 | 3.94 | 1.50 |
| `DecisionTree` | `max_depth=8, min_samples_leaf=20, max_leaf_nodes=128` | 0.8765 | 0.6766 | 0.8866 | 0.6919 | 3.44 | 1.45 |
| `DecisionTree` | `max_depth=10, min_samples_leaf=20, max_leaf_nodes=256` | 0.8755 | 0.6941 | 0.8899 | 0.7153 | 3.66 | 1.55 |
| `DecisionTree` | `max_depth=12, min_samples_leaf=15, max_leaf_nodes=384` | 0.8733 | 0.6920 | 0.8897 | 0.7136 | 3.76 | 1.64 |
| `DecisionTree` | `max_depth=14, min_samples_leaf=30, max_leaf_nodes=512` | 0.8748 | 0.6926 | 0.8915 | 0.7062 | 3.96 | 1.73 |
| `RandomForest` | `n_estimators=100, max_depth=12, max_leaf_nodes=256, min_samples_leaf=10` | 0.8965 | 0.7189 | 0.8980 | 0.7218 | 8.29 | 4.02 |
| `RandomForest` | `n_estimators=150, max_depth=14, max_leaf_nodes=512, min_samples_leaf=10` | 0.9005 | 0.7264 | 0.9039 | 0.7327 | 13.44 | 6.71 |
| `RandomForest` | `n_estimators=200, max_depth=16, max_leaf_nodes=1024, min_samples_leaf=8` | 0.9031 | 0.7310 | 0.9080 | 0.7382 | 18.90 | 9.08 |
| **`RandomForest`** | **`n_estimators=200, max_depth=18, max_leaf_nodes=1500, min_samples_leaf=5`** | **0.9040** | **0.7342** | **0.9095** | **0.7408** | **20.23** | **10.15** |

Se seleccionó **`RandomForestClassifier`** (`n_estimators=200, max_depth=18, max_leaf_nodes=1500, min_samples_leaf=5`) por obtener el mayor poder discriminativo (`ROC-AUC` de `0.9040` en CV y `0.9095` en `val`, superando tanto al árbol único como al modelo lineal en interacciones no lineales entre distancia BFS, estrategia y tiempo de poder).

Sobre las probabilidades de `val`, el barrido de umbrales (`0.20`–`0.80`) maximizó `F1` en **`0.37`**:

| Conjunto / Umbral | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Matriz de confusión (`TN / FP / FN / TP`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `val` (umbral `0.50` defecto) | 0.8381 | 0.7786 | 0.7066 | 0.7408 | 0.9095 | 0.8375 | `12,437 / 1,349 / 1,970 / 4,744` |
| `val` (umbral `0.37` calibrado) | 0.8248 | 0.6997 | **0.8146** | **0.7528** | 0.9095 | 0.8375 | `11,439 / 2,347 / 1,245 / 5,469` |
| `test` congelado (umbral `0.50`) | 0.8356 | 0.7471 | 0.7018 | 0.7237 | 0.9025 | 0.8151 | `13,534 / 1,591 / 1,997 / 4,700` |
| **`test` congelado (umbral `0.37`)** | **0.8146** | **0.6607** | **0.8141** | **0.7294** | **0.9025** | **0.8151** | **`12,325 / 2,800 / 1,245 / 5,452`** |

El reporte consolidado en PDF (métricas del modelo final, umbral en `val`, matriz de confusión, tasa de error por estrategia y tabla de 3 modelos × 4 etapas) puede exportarse en vivo desde la Vista `4. Evaluación` o generarse de forma estática en [artifacts/fase4/reporte_evaluacion_ghostpredict.pdf](../artifacts/fase4/reporte_evaluacion_ghostpredict.pdf) mediante `src/generar_pdf_estatico.py`.

### 6.3 Análisis de errores en `test` y limitaciones técnicas

Con el umbral `0.37`, el modelo registra `4,045` errores sobre `21,822` estados de `test` (`18.54%`): **`2,800` Falsos Positivos (`FP`)** y **`1,245` Falsos Negativos (`FN`)**.
- **Falsos Positivos (`dist_bfs_min_normal = 3.943`, `tiempo_poder = 0.016`, `prob = 0.549`):** corresponden a situaciones de cercanía real sin poder activo donde Pac-Man logra evadir o sobrevivir los 10 turnos por estocasticidad del movimiento fantasma.
- **Falsos Negativos (`dist_bfs_min_normal = 7.155`, `tiempo_poder = 0.499`, `prob = 0.222`):** corresponden a estados inicialmente seguros o con poder remanente en los que Pac-Man se acerca a un fantasma o expira su inmunidad dentro de la ventana `(t, t+10]`.

| `mapa_id` (`test`) | Estados | Tasa real `pierde_vida` | Tasa error | FP | FN | `estrategia` (`test`) | Estados | Tasa real `pierde_vida` | Tasa error | FP | FN |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `M01` | 3,850 | 30.05% | 16.81% | 464 | 183 | `aleatorio` | 4,311 | 33.73% | 17.21% | 453 | 289 |
| `M02` | 5,352 | 28.21% | **13.23%** | 484 | 224 | `evasivo` | 6,438 | 28.89% | **15.52%** | 757 | 242 |
| `M03` | 4,268 | 28.44% | 20.99% | 664 | 232 | `hibrido` | 6,202 | 25.48% | 17.59% | 753 | 338 |
| `M04` | 3,639 | 38.42% | 21.41% | 514 | 265 | `recolector` | 4,871 | 37.01% | **24.90%** | 837 | 376 |
| `M05` | 4,713 | 30.09% | 21.54% | 674 | 341 | | | | | | |

![Matriz de confusión en Test y tasas de error por mapa y estrategia](../artifacts/fase4/figuras/02_matriz_confusion_y_errores.png)

**Limitaciones técnicas documentadas:**
1. Estocasticidad intrínseca del simulador (`prob_mov_fantasma` y `agresividad`) sobre un horizonte de 10 turnos.
2. Evaluación estática en el instante `t` sin memoria secuencial explícita de trayectorias previas `(t-k .. t)`.
3. Imputación univariada mediana/moda para ~1% de coordenadas faltantes en el dataset.
4. Validez restringida exclusivamente al entorno sintético de GhostPredict (`15×13` sin túneles).

---

## 7. Persistencia, Validación en Inferencia y Reproducibilidad (Fase 5)

### 7.1 Estructura del artefacto persistido

`src/persistencia_modelo.py` entrena una sola vez el `Pipeline` campeón sobre `train_fe.csv` y persiste `artifacts/modelo/modelo_ghostpredict.joblib` (`14.22 MB`) junto con `artifacts/modelo/metadatos_modelo.json`, almacenando:
- `"pipeline"`: `ColumnTransformer` ajustado en `train_fe` + `RandomForestClassifier`.
- `"umbral_decision"`: `0.37` (calibrado en `val`).
- `"columnas_entrada_modelo"`: orden exacto de las `51` columnas seleccionadas (`45` numéricas y `6` categóricas).
- `"campos_estado_crudos_requeridos"`: los `32` campos observables de entrada en `t`.
- `"geometria_mapas"`: matrices BFS precomputadas de los 5 laberintos.

### 7.2 Flujo determinista y validación en tiempo real (`src/inferencia_ghostpredict.py`)

El módulo `src/inferencia_ghostpredict.py` carga el `.joblib` en caché (`@lru_cache`) sin reentrenar y ejecuta `validar_estado_entrada` antes de llamar a `construir_features`:

```python
    es_valido, errores, estado_norm = validar_estado_entrada(estado, geometria)
    if not es_valido:
        return {
            "valido": False,
            "errores": errores,
            "clase_predicha": None,
            "probabilidad_pierde_vida": None,
            "umbral_utilizado": float(artefacto["umbral_decision"]),
            "modelo_activo": str(artefacto["modelo_nombre"]),
        }

    df_raw = pd.DataFrame([estado_norm])
    df_fe = construir_features(df_raw, geometria)
    prob = float(artefacto["pipeline"].predict_proba(df_fe[artefacto["columnas_entrada_modelo"]])[0, 1])
    clase = int(prob >= float(artefacto["umbral_decision"]))
```

Se validan campos requeridos, rangos (`turno ∈ [0,179]`, `vidas ∈ [1,3]`, `tiempo_poder ∈ [0,13]`, probabilidades en `[0,1]`), transitabilidad en `.` vs pared `#` (permitiendo fantasmas compartiendo coordenadas) y coherencia cruzada (`tiempo_poder` vs `poder_activo` y fantasmas `vulnerable`, `pildoras_restantes == 0` vs `dist_pildora == -1`).

**Ejemplo verificado — estado válido (con `Blinky` y `Pinky` compartiendo celda `(4, 3)` en `M01`):**
```json
{
  "valido": true,
  "errores": [],
  "clase_predicha": 1,
  "etiqueta_predicha": "Pierde al menos una vida en (t, t+10]",
  "probabilidad_pierde_vida": 0.6166,
  "umbral_utilizado": 0.37,
  "modelo_activo": "RandomForestClassifier",
  "resumen_espacial": {
    "dist_bfs_min_normal": 1.0,
    "dist_bfs_min_todos": 1.0,
    "dist_manhattan_min_todos": 1.0,
    "fantasmas_normales_cercanos_4": 2,
    "fantasmas_normales_cercanos_6": 2,
    "vecinos_transitables_mapa": 4
  },
  "advertencia_probabilistica": "La probabilidad estimada representa el riesgo estadístico en (t, t+10] bajo las reglas estocásticas del simulador GhostPredict; no garantiza el resultado futuro."
}
```

**Ejemplo verificado — rechazo ante estado inválido (Pac-Man en pared `(0, 0)`, `prob_mov_fantasma = 1.5` e incoherencia de poder):**
```json
{
  "valido": false,
  "errores": [
    "'prob_mov_fantasma'=1.5 está fuera del rango válido de probabilidad [0.0, 1.0].",
    "Pac-Man en (0, 0) cae sobre una pared '#' del mapa M01.",
    "Incoherencia: 'tiempo_poder'=0 exige 'poder_activo'=0, pero se recibió 1.",
    "Incoherencia: 'tiempo_poder'=0, pero los fantasmas ['Blinky'] figuran como 'vulnerable'."
  ],
  "clase_predicha": null,
  "probabilidad_pierde_vida": null,
  "umbral_utilizado": 0.37,
  "modelo_activo": "RandomForestClassifier"
}
```

### 7.3 Comandos de reproducción completa

```powershell
# 1. Fase 1: Carga, auditoría e integración
.venv\Scripts\python.exe src\fase1_integracion.py

# 2. Fase 2: Limpieza, partición agrupada por partida_id y EDA sobre train
.venv\Scripts\python.exe src\fase2_limpieza_eda.py

# 3. Fase 3: Ingeniería espacial (Manhattan vs BFS) y selección de características
.venv\Scripts\python.exe src\fase3_features_seleccion.py

# 4. Fase 4: Experimentación 4 etapas × 3 modelos, ajuste de umbral y evaluación en test
.venv\Scripts\python.exe src\fase4_entrenamiento_evaluacion.py

# 5. Fase 5: Persistencia del modelo, reporte PDF estático de evaluación y arranque de la interfaz de 5 vistas
.venv\Scripts\python.exe src\persistencia_modelo.py
.venv\Scripts\python.exe src\generar_pdf_estatico.py
.venv\Scripts\streamlit.exe run app\app_ghostpredict.py
```
