# Reporte de Fase 3 — Ingeniería y Selección de Características (`GhostPredict`)

> **Regla anti-fuga:** Toda selección, imputación, codificación y ajuste se realizó **exclusivamente en `train`** (CV `StratifiedGroupKFold` por `partida_id`) con evaluación auxiliar en `val`. El conjunto `test` no fue utilizado en ninguna decisión.

## 1. Comparación cuantitativa: Distancia Manhattan vs. BFS (en `train`)

| Entidad | Válidos | NaN | Manhattan media | BFS media | Brecha media (BFS − Man) | Brecha máx. | % subestimada por Manhattan | Corr. Manhattan | Corr. BFS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `blinky` | 91,896 | 4,016 | 13.100 | 16.474 | +3.374 | 24 | 68.45% | -0.2929 | -0.3126 |
| `pinky` | 91,935 | 3,977 | 8.807 | 14.172 | +5.365 | 24 | 66.74% | -0.2193 | -0.2217 |
| `inky` | 91,876 | 4,036 | 6.711 | 7.910 | +1.200 | 22 | 32.06% | -0.4189 | -0.4337 |
| `clyde` | 91,958 | 3,954 | 7.480 | 9.232 | +1.752 | 24 | 43.43% | -0.3225 | -0.3283 |
| `min_todos` | 93,880 | 2,032 | 5.213 | 6.534 | +1.321 | 20 | 38.99% | -0.4444 | -0.4628 |

- **Validación contra `dist_min_registrada` del simulador:** coincidencia exacta en **95.62%** (4,116 discrepancias corresponden al ruido de medición alterada del simulador; correlación con objetivo: `dist_bfs_min_todos` = `-0.4628` vs `dist_min_registrada` = `-0.4652`).
- **Manejo de coordenadas inválidas (`NA`):** cuando Pac-Man o un fantasma tiene coordenada faltante/fuera de celda `.`, ambas distancias (`Manhattan` y `BFS`) quedan como `NaN` para imputación mediana exclusiva en `train`.
- **Estados sin fantasmas de cierto tipo (`normal` / `vulnerable`):** el caso sin fantasmas vulnerables es el habitual (`poder_activo = 0`, `tiempo_poder = 0` y ningún `estado_fantasma_*` en `'vulnerable'`), mientras que el caso sin fantasmas normales ocurre cuando todos los fantasmas están `'vulnerable'` (`num_fantasmas_normales = 0`). En ambos escenarios, `dist_bfs_min_vulnerable` o `dist_bfs_min_normal` quedan como `NaN` (sin emitir `RuntimeWarning`) y se imputan con la mediana calculada solo con datos de `train`; las variables `num_fantasmas_normales`, `estado_fantasma_*`, `poder_activo` y `tiempo_poder` conservan la señal de que ese grupo está vacío.

## 2. Inventario de variables nuevas y exclusiones

- **Variables excluidas por fuga futura:** `['turnos_finales', 'puntuacion_final', 'vidas_finales', 'resultado_final']`
- **Variables excluidas por identificadores:** `['partida_id', 'codigo_sesion', 'semilla_simulacion']`
- **Variables excluidas por metadatos sintéticos sin efecto:** `['tema_visual', 'volumen', 'resolucion', 'control', 'ruido_aleatorio', 'idioma']`
- **Variables excluidas por reemplazo o varianza cero:** `['vidas_iniciales', 'ev_acum_victoria', 'ev_turno_victoria', 'dist_comida', 'dist_pildora', 'ev_ultimo_turno_evento']`
- **Variables podadas por colinealidad `|r| >= 0.99`:** `['ev_acum_muerte', 'ev_acum_puntos', 'ev_acum_poder', 'ev_acum_comida']`

### Top 20 características según importancia en `train` (Random Forest + Mutual Information)

| Feature | Tipo | RF Importance | Mutual Info | Seleccionada |
|---|---|---:|---:|:---:|
| `dist_bfs_min_normal` | numerica | 0.0869 | 0.1536 | Sí |
| `fantasmas_normales_cercanos_6` | numerica | 0.0807 | 0.1354 | Sí |
| `dist_manhattan_inky` | numerica | 0.0532 | 0.1008 | Sí |
| `dist_min_registrada` | numerica | 0.0511 | 0.1390 | Sí |
| `dist_bfs_inky` | numerica | 0.0493 | 0.1161 | Sí |
| `fantasmas_normales_cercanos_4` | numerica | 0.0483 | 0.1204 | Sí |
| `fantasmas_cercanos` | numerica | 0.0438 | 0.0904 | Sí |
| `estrategia` | categorica | 0.0332 | 0.0036 | Sí |
| `dist_bfs_min_todos` | numerica | 0.0319 | 0.1342 | Sí |
| `dist_bfs_media_todos` | numerica | 0.0282 | 0.0843 | Sí |
| `ghost_y_inky` | numerica | 0.0264 | 0.0868 | Sí |
| `dist_manhattan_min_todos` | numerica | 0.0232 | 0.1108 | Sí |
| `prob_mov_fantasma` | numerica | 0.0216 | 0.0110 | Sí |
| `dist_pildora_pos` | numerica | 0.0186 | 0.0051 | Sí |
| `tasa_comida_por_turno` | numerica | 0.0163 | 0.0134 | Sí |
| `tasa_muertes_por_turno` | numerica | 0.0157 | 0.0097 | Sí |
| `estado_fantasma_clyde` | categorica | 0.0155 | 0.0303 | Sí |
| `turno` | numerica | 0.0144 | 0.0304 | Sí |
| `dist_bfs_clyde` | numerica | 0.0142 | 0.0616 | Sí |
| `dist_bfs_blinky` | numerica | 0.0136 | 0.0582 | Sí |

- **Total seleccionadas:** 51 de 75 evaluadas (24 descartadas por baja utilidad).
- **Descartadas por baja utilidad:** `['pildoras_restantes', 'ev_turno_puntos', 'vidas', 'brecha_pared_blinky', 'ev_turno_total', 'direccion', 'ghost_x_inky', 'vecinos_transitables_mapa', 'movimientos_validos', 'direccion_fantasma_inky', 'direccion_fantasma_clyde', 'direccion_fantasma_pinky', 'direccion_fantasma_blinky', 'ev_turno_comida', 'ev_acum_fantasma_comido', 'en_callejon_sin_salida', 'en_interseccion', 'en_corredor', 'dif_bfs_vs_registrada', 'ev_turno_muerte', 'ev_turno_poder', 'ev_turno_fantasma_comido', 'sin_pildoras', 'sin_comida']`

## 3. Comparación experimental: Todas las variables válidas vs. Selección de características

| Modelo y configuración | N.º features | CV Train ROC-AUC | CV Train PR-AUC | CV Train F1 | Val ROC-AUC | Val PR-AUC | Val F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DecisionTree (Todas las válidas) | 79 | 0.8752 | 0.7588 | 0.6959 | 0.8907 | 0.7937 | 0.7176 |
| DecisionTree (Con selección) | 51 | 0.8748 | 0.7556 | 0.6941 | 0.8905 | 0.7904 | 0.7146 |
| RandomForest (Todas las válidas) | 79 | 0.9041 | 0.8230 | 0.7298 | 0.9083 | 0.8350 | 0.7338 |
| RandomForest (Con selección) | 51 | 0.9044 | 0.8230 | 0.7315 | 0.9101 | 0.8374 | 0.7371 |
