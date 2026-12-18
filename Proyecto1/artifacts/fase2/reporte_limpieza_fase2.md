# Reporte de Fase 2 — Limpieza, Validación y Partición (`GhostPredict`)

## 1. Resumen general de limpieza

- **Filas entrada (Fase 1):** 138,234
- **Filas salida (Fase 2 limpio):** 138,234 (sin descartar filas válidas)
- **Duplicados en clave `(partida_id, turno)`:** 0
- **Nulos totales ANTES:** 29,354 *(incluye 1,530 `NaN` estructurales de `ev_ultimo_turno_evento` en `t=0`)*
- **Nulos totales DESPUÉS:** 48,907 *(incremento debido únicamente a valores corruptos/fuera de dominio pasados a `NA` para imputación exclusiva en `train` en Fase 3)*
- **Paredes inválidas detectadas vs `maze_layouts.json`:** {'pacman': 0, 'fantasmas': {'blinky': 0, 'pinky': 0, 'inky': 0, 'clyde': 0}}
- **Verificación de coherencia cruzada:** {'inconsistencias_poder_activo_vs_tiempo_poder': 0, 'inconsistencias_pildoras_0_vs_dist_menos1': 0, 'inconsistencias_comida_0_vs_dist_menos1': 0, 'pares_fantasmas_compartiendo_celda_validos_conservados': 9010}

## 2. Tabla comparativa ANTES / DESPUÉS por columna tratada

| Columna | Fuente | Dtype antes → después | Nulos antes → después | Únicos antes → después | Formato/cat. corregidos | Inválidos → NA | Regla aplicada |
|---|---|---|---:|---:|---:|---:|---|
| `mapa_id` | `pacman_states` | `str` → `string` | 0 → 0 | 5 → 5 | 0 | 0 | Normalización a M01–M05 y verificación en maze_layouts.json |
| `direccion` | `pacman_states` | `str` → `string` | 0 → 0 | 8 → 4 | 5,529 | 0 | Trim + mayúsculas; dominio {N, S, O, E} |
| `pacman_x` | `pacman_states` | `int64` → `Int64` | 0 → 1,244 | 14 → 13 | 0 | 1,244 | Entero en [0, 14] y celda transitable (.) en mapa; 999 -> NA |
| `pacman_y` | `pacman_states` | `float64` → `Int64` | 1,658 → 1,658 | 11 → 11 | 0 | 0 | Entero en [0, 12] y celda transitable (.) en mapa |
| `vidas` | `pacman_states` | `int64` → `Int64` | 0 → 1,658 | 4 → 3 | 0 | 1,658 | Entero en [1, 3]; negativos como -5 -> NA |
| `puntuacion` | `pacman_states` | `int64` → `Int64` | 0 → 1,244 | 213 → 212 | 0 | 1,244 | Entero en [0, 10000]; centinela 99999999 -> NA |
| `comida_restante` | `pacman_states` | `int64` → `Int64` | 0 → 1,658 | 84 → 83 | 0 | 1,658 | Entero en [0, comida_inicial(mapa_id)]; -15 -> NA |
| `pildoras_restantes` | `pacman_states` | `float64` → `Int64` | 3,455 → 3,455 | 5 → 5 | 0 | 0 | Entero en [0, 4] |
| `tiempo_poder` | `pacman_states` | `str` → `Int64` | 0 → 0 | 28 → 14 | 2,764 | 0 | Eliminar sufijo 'turnos', entero en [0, 13] |
| `dist_comida` | `pacman_states` | `float64` → `Int64` | 4,838 → 4,838 | 26 → 26 | 0 | 0 | Entero >= -1 (-1 válido sin comida restante) |
| `dist_pildora` | `pacman_states` | `str` → `Int64` | 0 → 0 | 63 → 34 | 1,658 | 0 | Eliminar sufijo 'bloques', entero >= -1 (-1 válido sin píldoras) |
| `movimientos_validos` | `pacman_states` | `int64` → `Int64` | 0 → 1,658 | 5 → 4 | 0 | 1,658 | Entero en [1, 4]; valor 8 -> NA |
| `dist_min_registrada` | `pacman_states` | `str` → `Int64` | 0 → 0 | 43 → 23 | 2,073 | 0 | Eliminar sufijo 'bloques', entero >= 0 |
| `fantasmas_cercanos` | `pacman_states` | `float64` → `Int64` | 2,764 → 2,764 | 5 → 5 | 0 | 0 | Entero en [0, 4] |
| `poder_activo` | `pacman_states` | `str` → `Int64` | 0 → 0 | 4 → 2 | 5,529 | 0 | Mapeo {'0','No'}->0 y {'1','Sí'}->1 a Int64 |
| `estrategia` | `games` | `str` → `string` | 0 → 0 | 8 → 4 | 5,546 | 0 | Trim + minúsculas; dominio {aleatorio, recolector, evasivo, hibrido} |
| `resultado_final` | `games` | `str` → `string` | 0 → 0 | 3 → 3 | 0 | 0 | Trim + minúsculas; dominio {derrota, victoria, limite} |
| `prob_mov_fantasma` | `games` | `float64` → `float64` | 0 → 2,845 | 4 → 3 | 0 | 2,845 | Dominio {0.50, 0.70, 0.90}; valor 1.5 -> NA |
| `agresividad` | `games` | `float64` → `float64` | 3,122 → 3,122 | 3 → 3 | 0 | 0 | Dominio {0.55, 0.75, 0.95} |
| `puntuacion_final` | `games` | `int64` → `Int64` | 0 → 1,377 | 149 → 148 | 0 | 1,377 | Entero en [0, 10000]; centinela 99999999 -> NA |
| `tema_visual` | `game_metadata` | `str` → `string` | 0 → 0 | 6 → 3 | 3,899 | 0 | Trim + minúsculas; dominio {azul, clasico, neon} |
| `volumen` | `game_metadata` | `int64` → `Int64` | 0 → 2,893 | 102 → 101 | 0 | 2,893 | Entero en [0, 100]; valor 180 -> NA |
| `resolucion` | `game_metadata` | `str` → `string` | 5,352 → 5,352 | 3 → 3 | 0 | 0 | Trim + minúsculas; dominio {720p, 1080p, 1440p} |
| `control` | `game_metadata` | `str` → `string` | 0 → 0 | 2 → 2 | 0 | 0 | Trim + minúsculas; dominio {teclado, mando} |
| `idioma` | `game_metadata` | `str` → `string` | 0 → 0 | 3 → 3 | 0 | 0 | Trim + minúsculas; dominio {es, en, pt} |
| `ghost_x_blinky` | `ghost_states (blinky)` | `float64` → `Int64` | 1,703 → 1,703 | 13 → 13 | 0 | 0 | Entero en [0, 14] y celda transitable (.) |
| `ghost_y_blinky` | `ghost_states (blinky)` | `int64` → `Int64` | 0 → 1,233 | 12 → 11 | 0 | 1,233 | Entero en [0, 12] y celda transitable (.); -3 -> NA |
| `direccion_fantasma_blinky` | `ghost_states (blinky)` | `str` → `string` | 0 → 0 | 8 → 4 | 4,881 | 0 | Trim + mayúsculas; dominio {N, S, O, E} |
| `estado_fantasma_blinky` | `ghost_states (blinky)` | `str` → `string` | 0 → 0 | 6 → 2 | 4,918 | 0 | Trim + minúsculas + corrección ('nomral'->'normal', 'vulnreable'->'vulnerable') |
| `ghost_x_pinky` | `ghost_states (pinky)` | `float64` → `Int64` | 1,605 → 1,605 | 13 → 13 | 0 | 0 | Entero en [0, 14] y celda transitable (.) |
| `ghost_y_pinky` | `ghost_states (pinky)` | `int64` → `Int64` | 0 → 1,249 | 12 → 11 | 0 | 1,249 | Entero en [0, 12] y celda transitable (.); -3 -> NA |
| `direccion_fantasma_pinky` | `ghost_states (pinky)` | `str` → `string` | 0 → 0 | 8 → 4 | 4,861 | 0 | Trim + mayúsculas; dominio {N, S, O, E} |
| `estado_fantasma_pinky` | `ghost_states (pinky)` | `str` → `string` | 0 → 0 | 6 → 2 | 4,799 | 0 | Trim + minúsculas + corrección ('nomral'->'normal', 'vulnreable'->'vulnerable') |
| `ghost_x_inky` | `ghost_states (inky)` | `float64` → `Int64` | 1,697 → 1,697 | 13 → 13 | 0 | 0 | Entero en [0, 14] y celda transitable (.) |
| `ghost_y_inky` | `ghost_states (inky)` | `int64` → `Int64` | 0 → 1,269 | 12 → 11 | 0 | 1,269 | Entero en [0, 12] y celda transitable (.); -3 -> NA |
| `direccion_fantasma_inky` | `ghost_states (inky)` | `str` → `string` | 0 → 0 | 8 → 4 | 4,827 | 0 | Trim + mayúsculas; dominio {N, S, O, E} |
| `estado_fantasma_inky` | `ghost_states (inky)` | `str` → `string` | 0 → 0 | 6 → 2 | 4,849 | 0 | Trim + minúsculas + corrección ('nomral'->'normal', 'vulnreable'->'vulnerable') |
| `ghost_x_clyde` | `ghost_states (clyde)` | `float64` → `Int64` | 1,630 → 1,630 | 13 → 13 | 0 | 0 | Entero en [0, 14] y celda transitable (.) |
| `ghost_y_clyde` | `ghost_states (clyde)` | `int64` → `Int64` | 0 → 1,225 | 12 → 11 | 0 | 1,225 | Entero en [0, 12] y celda transitable (.); -3 -> NA |
| `direccion_fantasma_clyde` | `ghost_states (clyde)` | `str` → `string` | 0 → 0 | 8 → 4 | 4,783 | 0 | Trim + mayúsculas; dominio {N, S, O, E} |
| `estado_fantasma_clyde` | `ghost_states (clyde)` | `str` → `string` | 0 → 0 | 6 → 2 | 4,786 | 0 | Trim + minúsculas + corrección ('nomral'->'normal', 'vulnreable'->'vulnerable') |

## 3. Partición agrupada por `partida_id` (70 / 15 / 15)

- **Método:** GroupShuffleSplit (agrupado por partida_id) (`random_state=42`)
- **Partidas disjuntas verificadas (`assert`):** True

| Conjunto | Partidas | Filas | Proporción filas | `pierde_vida=1` | `pierde_vida=0` | Tasa `pierde_vida` |
|---|---:|---:|---:|---:|---:|---:|
| `train` | 1,071 | 95,912 | 69.38% | 31,229 | 64,683 | 32.56% |
| `val` | 229 | 20,500 | 14.83% | 6,714 | 13,786 | 32.75% |
| `test` | 230 | 21,822 | 15.79% | 6,697 | 15,125 | 30.69% |
