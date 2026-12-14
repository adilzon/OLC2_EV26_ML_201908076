# GhostPredict · OLC2 · Escuela de Vacaciones, diciembre 2026
## Paquete de datos de desarrollo — versión 1.0

Datos sintéticos producidos mediante partidas automáticas de un simulador 2D inspirado en Pac-Man, no datos del videojuego comercial. El reto consiste en predecir la pérdida de al menos una vida en los próximos diez turnos, usando únicamente información disponible al momento de la predicción.

### Archivos

- `games.csv`: una fila lógica por partida.
- `pacman_states.csv`: una fila lógica por estado de Pac-Man, con la etiqueta `pierde_vida`.
- `ghost_states.csv`: cuatro filas lógicas por estado (una por fantasma).
- `game_events.csv`: registro histórico de eventos, con su instante de ocurrencia.
- `game_metadata.csv`: información adicional de la sesión.
- `maze_layouts.json`: cinco laberintos y sus posiciones iniciales.
- `DICCIONARIO.md`: significado de cada campo y convención temporal.

CSV: UTF-8, separador coma, cabecera. Hay registros duplicados, valores faltantes, formatos mezclados, categorías inconsistentes y mediciones alteradas; las filas no están ordenadas. No se proporciona una lista de errores individuales. Justifique cómo identifica y trata cada problema, documente las transformaciones y conserve una copia de los datos originales. No confunda un valor extremo válido con un error.

### Unidad de predicción

La clave del estado es `(partida_id, turno)`. La etiqueta es 1 si hay al menos una pérdida de vida durante las transiciones que terminan en los turnos `t+1` a `t+10` inclusive; en otro caso es 0. El estado `t=0` es inicial. Los eventos con `turno_evento <= t` ya sucedieron cuando se observa el estado `t`. La partida se termina por derrota, victoria o límite de 180 movimientos. Se excluyen las ventanas negativas no observables por el límite de turnos. Una partida puede registrar varias pérdidas de vida.

### Criterios de trabajo

- Analice cardinalidades y deduplique antes de integrar; evite un producto cartesiano entre fantasmas y eventos.
- Separe entrenamiento, validación y pruebas por partida completa, no por filas independientes.
- Ajuste imputadores, escaladores, codificadores, selección de variables y cualquier reequilibrio solo en entrenamiento; evalúe en datos no utilizados para ajustar.
- No utilice como entrada información del futuro, etiquetas, identificadores arbitrarios ni variables no disponibles en la interfaz de predicción. Los eventos pueden usarse únicamente hasta el instante de observación.
- La etiqueta y las claves principales se conservan en los registros, aunque se repiten por duplicados. No derive características de la etiqueta.
- Compare modelos y documente decisiones de limpieza, ingeniería y selección de características. No existe un umbral de métrica garantizado.

Los modelos que se obtengan representan este simulador y sus estrategias de movimiento, no probabilidades universales del Pac-Man comercial ni de jugadores humanos. No se requiere instalar un videojuego ni utilizar servicios de pago.
