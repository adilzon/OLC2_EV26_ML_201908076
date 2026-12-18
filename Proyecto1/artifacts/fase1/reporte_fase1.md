# Reporte de Fase 1 — Carga, Auditoría e Integración (`GhostPredict`)

## 1. Resumen ejecutivo de trazabilidad

- **Estados iniciales en `pacman_states.csv` (bruto):** 142,381
- **Duplicados exactos eliminados en `pacman_states.csv`:** 4,147
- **Estados únicos conservados tras deduplicación:** 138,234
- **Estados descartados tras deduplicación:** 0
- **Forma final del DataFrame integrado:** 138,234 filas × 65 columnas
- **Unicidad de `(partida_id, turno)` en salida:** Sí

### Uniones sin correspondencia (`left join`)

- `pacman_vs_games`: 0
- `pacman_vs_game_metadata`: 0
- `pacman_vs_ghost_states_pivot`: 0
- `pacman_vs_game_events_agg`: 0

## 2. Auditoría por fuente

| Fuente | Clave lógica | Filas bruto | Duplicados exactos | Filas post-dedup | Columnas | Conflictos clave post-dedup |
|---|---|---:|---:|---:|---:|---:|
| `games` | `partida_id` | 1,575 | 45 | 1,530 | 11 | 0 |
| `pacman_states` | `partida_id + turno` | 142,381 | 4,147 | 138,234 | 18 | 0 |
| `ghost_states` | `partida_id + turno + fantasma` | 569,524 | 16,588 | 552,936 | 7 | 0 |
| `game_events` | `partida_id + evento_id` | 40,393 | 1,176 | 39,217 | 6 | 0 |
| `game_metadata` | `partida_id` | 1,575 | 45 | 1,530 | 8 | 0 |

### Nulos y tipos detectados por fuente (para limpieza en Fase 2)

#### `games`
- **Nulos post-dedup:** {'agresividad': 38}
- **Observaciones de formato/categorías (se preservan para Fase 2):** {'estrategia': ['61 valores con espacios iniciales/finales', 'variantes de mayúsculas/minúsculas o espacios']}
- **Tipos (`dtypes`):** `{'partida_id': 'int64', 'mapa_id': 'str', 'estrategia': 'str', 'prob_mov_fantasma': 'float64', 'agresividad': 'float64', 'vidas_iniciales': 'int64', 'turnos_finales': 'int64', 'puntuacion_final': 'int64', 'vidas_finales': 'int64', 'resultado_final': 'str', 'semilla_simulacion': 'int64'}`

#### `pacman_states`
- **Nulos post-dedup:** {'pacman_y': 1658, 'pildoras_restantes': 3455, 'dist_comida': 4838, 'fantasmas_cercanos': 2764}
- **Observaciones de formato/categorías (se preservan para Fase 2):** {'direccion': ['5529 valores con espacios iniciales/finales', 'variantes de mayúsculas/minúsculas o espacios']}
- **Tipos (`dtypes`):** `{'partida_id': 'int64', 'turno': 'int64', 'mapa_id': 'str', 'pacman_x': 'int64', 'pacman_y': 'float64', 'direccion': 'str', 'vidas': 'int64', 'puntuacion': 'int64', 'comida_restante': 'int64', 'pildoras_restantes': 'float64', 'tiempo_poder': 'str', 'dist_comida': 'float64', 'dist_pildora': 'str', 'movimientos_validos': 'int64', 'dist_min_registrada': 'str', 'fantasmas_cercanos': 'float64', 'poder_activo': 'str', 'pierde_vida': 'int64'}`

#### `ghost_states`
- **Nulos post-dedup:** {'ghost_x': 6635}
- **Observaciones de formato/categorías (se preservan para Fase 2):** {'direccion_fantasma': ['19352 valores con espacios iniciales/finales', 'variantes de mayúsculas/minúsculas o espacios'], 'estado_fantasma': ['variantes de mayúsculas/minúsculas o espacios']}
- **Tipos (`dtypes`):** `{'partida_id': 'int64', 'turno': 'int64', 'fantasma': 'str', 'ghost_x': 'float64', 'ghost_y': 'int64', 'direccion_fantasma': 'str', 'estado_fantasma': 'str'}`

#### `game_events`
- **Nulos post-dedup:** Ninguno
- **Observaciones de formato/categorías (se preservan para Fase 2):** {'actor': ['784 valores con espacios iniciales/finales', 'variantes de mayúsculas/minúsculas o espacios']}
- **Tipos (`dtypes`):** `{'partida_id': 'int64', 'turno_evento': 'int64', 'evento_id': 'int64', 'evento': 'str', 'actor': 'str', 'valor': 'str'}`

#### `game_metadata`
- **Nulos post-dedup:** {'resolucion': 61}
- **Observaciones de formato/categorías (se preservan para Fase 2):** {'tema_visual': ['45 valores con espacios iniciales/finales', 'variantes de mayúsculas/minúsculas o espacios']}
- **Tipos (`dtypes`):** `{'partida_id': 'int64', 'tema_visual': 'str', 'volumen': 'int64', 'resolucion': 'str', 'control': 'str', 'codigo_sesion': 'int64', 'ruido_aleatorio': 'float64', 'idioma': 'str'}`

## 3. Auditoría de `maze_layouts.json`

- **Versión:** 1 | **Cantidad de mapas:** 5 | **IDs:** M01, M02, M03, M04, M05
- **Claves únicas:** True | **Todos 15×13 válidos:** True

| mapa_id | Ancho×Alto | Celdas transitables | Píldoras | Fantasmas inicio |
|---|---|---:|---:|---|
| `M01` | 15×13 | 92 | 4 | Blinky, Clyde, Inky, Pinky |
| `M02` | 15×13 | 90 | 4 | Blinky, Clyde, Inky, Pinky |
| `M03` | 15×13 | 90 | 4 | Blinky, Clyde, Inky, Pinky |
| `M04` | 15×13 | 91 | 4 | Blinky, Clyde, Inky, Pinky |
| `M05` | 15×13 | 91 | 4 | Blinky, Clyde, Inky, Pinky |

## 4. Integridad referencial y cardinalidades

- **Partidas únicas por tabla:** {'games': 1530, 'pacman_states': 1530, 'ghost_states': 1530, 'game_events': 1530, 'game_metadata': 1530}
- **Huérfanos por `partida_id`:** {'pacman_sin_games': 0, 'games_sin_pacman': 0, 'metadata_sin_games': 0, 'games_sin_metadata': 0, 'ghosts_sin_pacman': 0, 'pacman_sin_ghosts': 0, 'events_sin_games': 0, 'games_sin_events': 0}
- **Estados `(partida_id, turno)`:** {'pacman_states_unicos': 138234, 'ghost_states_pares_unicos': 138234, 'ghosts_sin_estado_pacman': 0, 'estados_pacman_sin_ghosts': 0, 'fantasmas_por_estado_distribucion': {4: 138234}}
- **Integridad de `mapa_id`:** {'mapas_en_games_fuera_de_json': [], 'mapas_en_pacman_fuera_de_json': [], 'inconsistencias_mapa_pacman_vs_games': 0}

## 5. Pivoteo de `ghost_states` y agregación de `game_events`

- **Pivoteo de fantasmas:** {'filas_entrada_dedup': 552936, 'valores_fantasma_crudos': {'Blinky': 138234, 'Clyde': 138234, 'Inky': 138234, 'Pinky': 138234}, 'valores_fantasma_no_mapeados': 0, 'conflictos_clave_normalizada': 0, 'filas_salida_pivotada': 138234, 'columnas_generadas': ['ghost_x_blinky', 'ghost_y_blinky', 'direccion_fantasma_blinky', 'estado_fantasma_blinky', 'ghost_x_pinky', 'ghost_y_pinky', 'direccion_fantasma_pinky', 'estado_fantasma_pinky', 'ghost_x_inky', 'ghost_y_inky', 'direccion_fantasma_inky', 'estado_fantasma_inky', 'ghost_x_clyde', 'ghost_y_clyde', 'direccion_fantasma_clyde', 'estado_fantasma_clyde'], 'unicidad_clave_salida': True}
- **Agregación temporal de eventos (`turno_evento <= t`):** {'eventos_dedup': 39217, 'turnos_evento_distintos_partida': 37747, 'valores_con_sufijo_pts_parseados_localmente': 392, 'valores_no_parseables': 0, 'eventos_en_turnos_posteriores_al_ultimo_estado': 1729, 'fugas_temporales_detectadas': 0, 'estados_t0_con_acum_cero': True, 'columnas_agregadas': ['ev_ultimo_turno_evento', 'ev_acum_total', 'ev_acum_comida', 'ev_acum_poder', 'ev_acum_fantasma_comido', 'ev_acum_muerte', 'ev_acum_victoria', 'ev_acum_puntos', 'ev_turno_total', 'ev_turno_comida', 'ev_turno_poder', 'ev_turno_fantasma_comido', 'ev_turno_muerte', 'ev_turno_victoria', 'ev_turno_puntos']}
