# Diccionario de datos · GhostPredict

Los dominios que se describen son los esperados en datos válidos. Los archivos de desarrollo pueden incumplirlos deliberadamente. Todas las coordenadas son enteras, con origen (0,0) arriba a la izquierda: x es columna, y es fila. Los movimientos son ortogonales (N: y-1; S: y+1; O: x-1; E: x+1). Las distancias del simulador son longitudes de camino mínimo (BFS), en celdas recorridas. Los cinco mapas son conexos.

## games.csv
Clave lógica: partida_id. Campos registrados al inicio, salvo los explícitamente finales.

| Campo | Significado | Dominio esperado |
|---|---|---|
| partida_id | Identificador de partida | Entero positivo |
| mapa_id | Identificador del mapa | M01–M05 |
| estrategia | Política programada de Pac-Man | aleatorio, recolector, evasivo, hibrido |
| prob_mov_fantasma | Probabilidad de que cada fantasma se mueva en un turno | 0.50, 0.70, 0.90 |
| agresividad | Probabilidad de comportamiento dirigido frente al aleatorio | 0.55, 0.75, 0.95 |
| vidas_iniciales | Vidas al comienzo | 3 |
| turnos_finales | Duración total, al cerrar partida | 1–180 |
| puntuacion_final | Puntos al cerrar partida | Entero no negativo |
| vidas_finales | Vidas al cerrar partida | 0–3 |
| resultado_final | Motivo de terminación, al cerrar partida | derrota, victoria, limite |
| semilla_simulacion | Identificador numérico de la semilla del generador | Entero; metadato técnico |

## pacman_states.csv
Clave lógica: partida_id + turno. Estado observado justo antes del siguiente movimiento. Todas las variables, salvo la etiqueta, describen el instante t.

| Campo | Significado | Dominio esperado |
|---|---|---|
| partida_id | Referencia a games | Entero positivo |
| turno | Número de transiciones ya ejecutadas | 0–179 |
| mapa_id | Mapa actual | M01–M05 |
| pacman_x | Columna de Pac-Man | 0–14, transitable |
| pacman_y | Fila de Pac-Man | 0–12, transitable |
| direccion | Último movimiento; E por defecto al reiniciar vida | N,S,O,E |
| vidas | Vidas restantes | 1–3 |
| puntuacion | Puntuación acumulada | Entero no negativo |
| comida_restante | Puntos de comida que quedan en el mapa | Entero no negativo, no mayor al número inicial |
| pildoras_restantes | Píldoras disponibles | 0–4 |
| tiempo_poder | Turnos de poder restantes al observar el estado | 0–13 |
| dist_comida | Distancia BFS a la comida más cercana | Entero no negativo; -1 significa que no queda comida |
| dist_pildora | Distancia BFS a la píldora más cercana | Entero no negativo; -1 significa que no quedan píldoras |
| movimientos_validos | Número de vecinos transitables de Pac-Man | 1–4 |
| dist_min_registrada | Distancia BFS registrada al fantasma más cercano, sin distinguir vulnerabilidad | Entero no negativo |
| fantasmas_cercanos | Fantasmas a distancia BFS <= 4 | 0–4 |
| poder_activo | Indicador de poder activo | 0 o 1 |
| pierde_vida | Etiqueta obtenida retrospectivamente: alguna muerte en (t,t+10] | 0 o 1 |

## ghost_states.csv
Clave lógica: partida_id + turno + fantasma. Cuatro fantasmas por estado. Las posiciones pueden coincidir entre fantasmas; no es un error en este simulador.

| Campo | Significado | Dominio esperado |
|---|---|---|
| partida_id | Referencia a partida | Entero positivo |
| turno | Instante de observación | 0–179 |
| fantasma | Identidad del fantasma | Blinky, Pinky, Inky, Clyde |
| ghost_x | Columna | 0–14, transitable |
| ghost_y | Fila | 0–12, transitable |
| direccion_fantasma | Última dirección; N por defecto al reiniciar | N,S,O,E |
| estado_fantasma | Vulnerabilidad en el instante observado | normal, vulnerable |

## game_events.csv
Clave lógica: partida_id + evento_id. Uno o más eventos pueden ocurrir en un turno; los turnos sin eventos no tienen fila. El evento en t corresponde a la transición que finaliza en t. Se registran todos los eventos hasta el cierre, incluso si no existe un estado etiquetado para ese turno.

| Campo | Significado | Dominio esperado |
|---|---|---|
| partida_id | Referencia a partida | Entero positivo |
| turno_evento | Turno en que finaliza la transición | 1–180 |
| evento_id | Número secuencial dentro de la partida | Entero positivo |
| evento | Tipo de evento | comida, poder, fantasma_comido, muerte, victoria |
| actor | Entidad asociada | Pacman o uno de los cuatro fantasmas |
| valor | Puntos ganados para comida (10), poder (50) y fantasma_comido (200); vidas restantes para muerte; 0 para victoria | Entero según tipo |

## game_metadata.csv
Clave lógica: partida_id. Configuraciones de sesión sintéticas asignadas independientemente del desarrollo del juego; no afectan sus transiciones. Disponibles desde el comienzo a efectos de este ejercicio.

| Campo | Significado | Dominio esperado |
|---|---|---|
| partida_id | Referencia a partida | Entero positivo |
| tema_visual | Tema visual de sesión | azul, clasico, neon |
| volumen | Volumen | 0–100 |
| resolucion | Resolución de interfaz | 720p, 1080p, 1440p |
| control | Dispositivo | teclado, mando |
| codigo_sesion | Código arbitrario | Entero de seis dígitos |
| ruido_aleatorio | Medición sintética sin efecto en el juego | [0,1) |
| idioma | Idioma de interfaz | es, en, pt |

## maze_layouts.json
`version`, `coordenadas` y arreglo `mapas`. Cada mapa tiene `mapa_id`, `ancho=15`, `alto=13`, `filas` (13 cadenas de 15 caracteres, `#` pared y `.` celda transitable), `inicio_pacman` (x,y), `inicio_fantasmas` (posiciones por nombre) y `pildoras` (cuatro pares x,y). Al inicio, toda celda transitable salvo posiciones iniciales de personajes y píldoras contiene comida. Al perder una vida, los personajes se reinician, la comida consumida no se restaura y se cancela el poder activo. No hay túneles de borde. Los fantasmas pueden quedarse quietos; Pac-Man se mueve una celda por turno. La simulación es una abstracción educativa, no una réplica exacta.
