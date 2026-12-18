# Reporte de EDA sobre Entrenamiento (`train`) — Fase 2 (`GhostPredict`)

> **Regla anti-fuga:** Este análisis exploratorio se realizó **exclusivamente sobre `train`**; `val` y `test` no se utilizaron para inspecciones ni decisiones.

## 1. Dimensiones, nulos y balance del objetivo (`pierde_vida`)

- **Dimensiones de `train`:** 95,912 filas × 65 columnas (1,071 partidas únicas)
- **Duplicados en `(partida_id, turno)`:** 0
- **Distribución de `pierde_vida`:** clase `0` = 64,683 (67.44%), clase `1` = 31,229 (32.56%). Desbalance moderado (~2:1), manejable con métricas como PR-AUC / F1 / ROC-AUC y pesos de clase ajustados solo en `train`.

### Nulos residuales en `train` (para imputación en Fase 3)

| Columna | Nulos en `train` | % en `train` |
|---|---:|---:|
| `resolucion` | 3,910 | 4.08% |
| `dist_comida` | 3,349 | 3.49% |
| `pildoras_restantes` | 2,449 | 2.55% |
| `agresividad` | 2,077 | 2.17% |
| `prob_mov_fantasma` | 1,914 | 2.00% |
| `fantasmas_cercanos` | 1,887 | 1.97% |
| `volumen` | 1,703 | 1.78% |
| `ghost_x_inky` | 1,177 | 1.23% |
| `comida_restante` | 1,167 | 1.22% |
| `pacman_y` | 1,166 | 1.22% |
| `ghost_x_blinky` | 1,161 | 1.21% |
| `movimientos_validos` | 1,160 | 1.21% |
| `vidas` | 1,146 | 1.19% |
| `ghost_x_pinky` | 1,141 | 1.19% |
| `ghost_x_clyde` | 1,132 | 1.18% |
| `ev_ultimo_turno_evento` | 1,071 | 1.12% |
| `puntuacion_final` | 990 | 1.03% |
| `puntuacion` | 883 | 0.92% |
| `ghost_y_blinky` | 881 | 0.92% |
| `pacman_x` | 878 | 0.92% |
| `ghost_y_inky` | 873 | 0.91% |
| `ghost_y_pinky` | 859 | 0.90% |
| `ghost_y_clyde` | 832 | 0.87% |

## 2. Análisis por `mapa_id` y `estrategia` en `train`

| mapa_id | Partidas | Filas | Tasa `pierde_vida` |
|---|---:|---:|---:|
| `M01` | 212 | 18,503 | 33.93% |
| `M02` | 209 | 20,071 | 30.84% |
| `M03` | 214 | 20,566 | 29.79% |
| `M04` | 216 | 15,642 | 40.29% |
| `M05` | 220 | 21,130 | 29.98% |

| estrategia | Partidas | Filas | Tasa `pierde_vida` |
|---|---:|---:|---:|
| `aleatorio` | 273 | 21,779 | 37.40% |
| `evasivo` | 276 | 27,118 | 29.72% |
| `hibrido` | 255 | 26,890 | 26.89% |
| `recolector` | 267 | 20,125 | 38.73% |

## 3. Correlaciones principales con `pierde_vida` y redundancias

| Variable | Correlación Pearson con `pierde_vida` |
|---|---:|
| `dist_min_registrada` | -0.4645 |
| `fantasmas_cercanos` | +0.4230 |
| `poder_activo` | -0.2179 |
| `tiempo_poder` | -0.2163 |
| `prob_mov_fantasma` | +0.1308 |
| `dist_comida` | +0.1008 |
| `agresividad` | +0.0940 |
| `vidas` | -0.0928 |
| `ev_acum_muerte` | +0.0922 |
| `turno` | +0.0873 |
| `ev_acum_comida` | +0.0794 |
| `comida_restante` | -0.0777 |

### Pares de variables altamente colineales (`|r| >= 0.70`)

| Variable 1 | Variable 2 | Pearson `r` |
|---|---|---:|
| `vidas` | `ev_acum_muerte` | -1.0000 |
| `puntuacion` | `ev_acum_puntos` | +1.0000 |
| `pildoras_restantes` | `ev_acum_poder` | -1.0000 |
| `comida_restante` | `ev_acum_comida` | -0.9985 |
| `puntuacion` | `ev_acum_fantasma_comido` | +0.8774 |
| `ev_acum_fantasma_comido` | `ev_acum_puntos` | +0.8773 |
| `tiempo_poder` | `poder_activo` | +0.8685 |
| `puntuacion` | `ev_acum_comida` | +0.8658 |
| `ev_acum_comida` | `ev_acum_puntos` | +0.8658 |
| `puntuacion` | `comida_restante` | -0.8642 |
| `comida_restante` | `ev_acum_puntos` | -0.8642 |
| `puntuacion` | `ev_acum_poder` | +0.8205 |
| `ev_acum_poder` | `ev_acum_puntos` | +0.8204 |
| `puntuacion` | `pildoras_restantes` | -0.8202 |
| `pildoras_restantes` | `ev_acum_puntos` | -0.8201 |
| `ev_acum_comida` | `ev_acum_poder` | +0.7896 |
| `pildoras_restantes` | `ev_acum_comida` | -0.7895 |
| `comida_restante` | `ev_acum_poder` | -0.7816 |
| `comida_restante` | `pildoras_restantes` | +0.7815 |

## 4. Interpretación técnica: patrones, redundancias y riesgos/sesgos a evitar en Fase 3

1. **Señales de proximidad y vulnerabilidad:** `dist_min_registrada` (correlación negativa) y `fantasmas_cercanos` (correlación positiva) son las señales instantáneas más fuertes de pérdida de vida en `(t, t+10]`, moduladas fuertemente por `tiempo_poder` / `poder_activo`.
2. **Redundancias estructurales:** `poder_activo` y `tiempo_poder` codifican el mismo régimen (el primero es indicador binario de `tiempo_poder > 0`); `puntuacion` y `ev_acum_puntos`, así como `comida_restante` y `ev_acum_comida`, muestran colinealidad muy alta.
3. **Riesgo crítico de fuga temporal (`games.csv`):** Las columnas `turnos_finales`, `puntuacion_final`, `vidas_finales` y `resultado_final` solo se conocen al cerrar la partida y **deben excluirse** del modelado predictivo en `t`.
4. **Ruido sintético e identificadores (`game_metadata.csv` y claves):** `partida_id`, `codigo_sesion`, `semilla_simulacion`, `ruido_aleatorio`, `tema_visual`, `volumen`, `resolucion`, `control` e `idioma` no afectan la dinámica del simulador según `DICCIONARIO.md` y deben excluirse para evitar sobreajuste espurio.
5. **Valores especiales válidos:** `-1` en `dist_comida` y `dist_pildora` indica ausencia de comida/píldoras restantes; para modelos lineales o basados en distancias en Fase 3 convendrá crear un indicador binario (`sin_pildoras`) y evitar tratar `-1` como una distancia física continua.

## 5. Figuras generadas

- `artifacts/fase2/figuras/01_distribucion_pierde_vida.png`
- `artifacts/fase2/figuras/02_riesgo_por_mapa_y_estrategia.png`
- `artifacts/fase2/figuras/03_distribucion_variables_clave.png`
- `artifacts/fase2/figuras/04_correlaciones_numericas.png`
- `artifacts/fase2/figuras/05_boxplots_variables_clave.png`
