"""Fase 2 de GhostPredict: limpieza, validación de dominio, partición agrupada y EDA en train.

Parte del dataset integrado de Fase 1 (data/procesado/ghostpredict_fase1_integrado.csv)
y de Proyecto1/GhostPredict_Estudiantes/maze_layouts.json sin modificar los archivos
originales de entrada.

Salidas generadas:
    - data/procesado/ghostpredict_fase2_limpio.csv
    - data/procesado/train.csv
    - data/procesado/val.csv
    - data/procesado/test.csv
    - artifacts/fase2/reporte_limpieza_fase2.md
    - artifacts/fase2/resumen_limpieza_fase2.json
    - artifacts/fase2/particiones_partida_id.json
    - artifacts/fase2/reporte_eda_train.md
    - artifacts/fase2/figuras/*.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

RANDOM_STATE: int = 42
FANTASMAS: tuple[str, ...] = ("blinky", "pinky", "inky", "clyde")

ESTRATEGIAS_VALIDAS: set[str] = {"aleatorio", "recolector", "evasivo", "hibrido"}
RESULTADOS_VALIDOS: set[str] = {"derrota", "victoria", "limite"}
DIRECCIONES_VALIDAS: set[str] = {"N", "S", "O", "E"}
ESTADOS_FANTASMA_MAP: dict[str, str] = {
    "normal": "normal",
    "nomral": "normal",
    "vulnerable": "vulnerable",
    "vulnreable": "vulnerable",
}
PODER_ACTIVO_MAP: dict[str, int] = {
    "0": 0,
    "1": 1,
    "0.0": 0,
    "1.0": 1,
    "no": 0,
    "si": 1,
    "sí": 1,
}
TEMAS_VALIDOS: set[str] = {"azul", "clasico", "neon"}
RESOLUCIONES_VALIDAS: set[str] = {"720p", "1080p", "1440p"}
CONTROLES_VALIDOS: set[str] = {"teclado", "mando"}
IDIOMAS_VALIDOS: set[str] = {"es", "en", "pt"}

PROB_MOV_VALIDAS: set[float] = {0.5, 0.7, 0.9}
AGRESIVIDAD_VALIDAS: set[float] = {0.55, 0.75, 0.95}
PUNTUACION_MAX_VALIDA: int = 10000  # El centinela corrupto observado es 99999999; máx real ~2380.

COLUMNAS_CIERRE_FUTURO: tuple[str, ...] = (
    "turnos_finales",
    "puntuacion_final",
    "vidas_finales",
    "resultado_final",
)
COLUMNAS_METADATOS_SINTETICOS: tuple[str, ...] = (
    "semilla_simulacion",
    "tema_visual",
    "volumen",
    "resolucion",
    "control",
    "codigo_sesion",
    "ruido_aleatorio",
    "idioma",
)


def cargar_laberintos(ruta_json: Path) -> tuple[dict[str, set[tuple[int, int]]], dict[str, int]]:
    """Carga celdas transitables y comida inicial teórica por mapa desde maze_layouts.json."""
    if not ruta_json.is_file():
        raise FileNotFoundError(f"No se encontró maze_layouts.json en: {ruta_json}")

    with ruta_json.open("r", encoding="utf-8") as fh:
        maze = json.load(fh)

    transitables: dict[str, set[tuple[int, int]]] = {}
    comida_inicial: dict[str, int] = {}

    for mapa in maze["mapas"]:
        mapa_id = str(mapa["mapa_id"]).strip().upper()
        filas = mapa["filas"]
        celdas = {
            (x, y)
            for y, fila in enumerate(filas)
            for x, ch in enumerate(fila)
            if ch == "."
        }
        no_comida = (
            {tuple(mapa["inicio_pacman"])}
            | {tuple(pos) for pos in mapa["inicio_fantasmas"].values()}
            | {tuple(p) for p in mapa["pildoras"]}
        )
        transitables[mapa_id] = celdas
        comida_inicial[mapa_id] = len(celdas - no_comida)

    return transitables, comida_inicial


def _resumen_columna_antes_despues(
    s_antes: pd.Series,
    s_despues: pd.Series,
    fuente: str,
    regla: str,
    correcciones_formato: int = 0,
    invalidos_a_nan: int = 0,
) -> dict[str, Any]:
    """Construye registro de auditoría ANTES/DESPUÉS para una columna."""
    return {
        "columna": s_despues.name,
        "fuente": fuente,
        "dtype_antes": str(s_antes.dtype),
        "dtype_despues": str(s_despues.dtype),
        "nulos_antes": int(s_antes.isna().sum()),
        "nulos_despues": int(s_despues.isna().sum()),
        "unicos_antes": int(s_antes.nunique(dropna=True)),
        "unicos_despues": int(s_despues.nunique(dropna=True)),
        "correcciones_formato_categoria": int(correcciones_formato),
        "valores_invalidos_a_nan": int(invalidos_a_nan),
        "regla_aplicada": regla,
    }


def _normalizar_categoria(
    serie: pd.Series,
    transform: str,
    validos: set[str] | None = None,
    mapeo: dict[str, str] | None = None,
) -> tuple[pd.Series, int, int]:
    """Normaliza espacios/capitalización y mapea variantes; inválidos pasan a NA."""
    no_nulos = serie.notna()
    crudo = serie.loc[no_nulos].astype(str)
    limpio = crudo.str.strip()
    if transform == "lower":
        limpio = limpio.str.lower()
    elif transform == "upper":
        limpio = limpio.str.upper()

    if mapeo is not None:
        limpio = limpio.map(mapeo)
    elif validos is not None:
        limpio = limpio.where(limpio.isin(validos), other=pd.NA)

    corregidos = int(((limpio.notna()) & (limpio != crudo)).sum())
    invalidos = int(limpio.isna().sum())

    salida = pd.Series(pd.NA, index=serie.index, dtype="string", name=serie.name)
    salida.loc[no_nulos] = limpio.astype("string")
    return salida, corregidos, invalidos


def _parsear_entero_con_sufijo(serie: pd.Series, sufijo: str) -> tuple[pd.Series, int, int]:
    """Elimina un sufijo textual (ej. ' turnos', ' bloques') y convierte a Int64."""
    no_nulos = serie.notna()
    crudo = serie.loc[no_nulos].astype(str).str.strip()
    con_sufijo = int(crudo.str.endswith(sufijo).sum())
    limpio = crudo.str.removesuffix(sufijo).str.strip()
    num = pd.to_numeric(limpio, errors="coerce")
    no_enteros = num.notna() & (num % 1 != 0)
    num = num.where(~no_enteros, other=np.nan)
    invalidos = int(num.isna().sum())

    salida = pd.Series(pd.NA, index=serie.index, dtype="Int64", name=serie.name)
    salida.loc[no_nulos] = num.round().astype("Int64")
    return salida, con_sufijo, invalidos


def _validar_rango_entero(
    serie: pd.Series,
    min_val: int | None = None,
    max_val: int | None = None,
) -> tuple[pd.Series, int]:
    """Convierte a Int64 y pasa a NA valores fuera de [min_val, max_val]."""
    num = pd.to_numeric(serie, errors="coerce")
    invalido = pd.Series(False, index=serie.index)
    if min_val is not None:
        invalido |= num.notna() & (num < min_val)
    if max_val is not None:
        invalido |= num.notna() & (num > max_val)
    invalido |= num.notna() & (num % 1 != 0)

    n_invalidos = int(invalido.sum())
    limpio = num.where(~invalido, other=np.nan).astype("Int64")
    limpio.name = serie.name
    return limpio, n_invalidos


def _invalidar_paredes(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    transitables: dict[str, set[tuple[int, int]]],
) -> int:
    """Invalida a NA las coordenadas (x, y) válidas en rango que caen en pared (#)."""
    valid_mask = df[x_col].notna() & df[y_col].notna() & df["mapa_id"].notna()
    sub = df.loc[valid_mask, ["mapa_id", x_col, y_col]]
    indices_pared: list[Any] = []

    for mapa_id, grupo in sub.groupby("mapa_id"):
        celdas = transitables.get(str(mapa_id), set())
        for idx, x, y in zip(grupo.index, grupo[x_col], grupo[y_col]):
            if (int(x), int(y)) not in celdas:
                indices_pared.append(idx)

    if indices_pared:
        df.loc[indices_pared, [x_col, y_col]] = pd.NA
    return len(indices_pared)


def limpiar_y_validar(
    df_crudo: pd.DataFrame,
    transitables: dict[str, set[tuple[int, int]]],
    comida_inicial: dict[str, int],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aplica limpieza de formatos/categorías y validación de dominio, devolviendo resumen ANTES/DESPUÉS."""
    df = df_crudo.copy()
    cambios: list[dict[str, Any]] = []

    # 1. Variables de pacman_states
    s, corr, inv = _normalizar_categoria(df["mapa_id"], "upper", validos=set(transitables.keys()))
    cambios.append(_resumen_columna_antes_despues(df_crudo["mapa_id"], s, "pacman_states", "Normalización a M01–M05 y verificación en maze_layouts.json", corr, inv))
    df["mapa_id"] = s

    s, corr, inv = _normalizar_categoria(df["direccion"], "upper", validos=DIRECCIONES_VALIDAS)
    cambios.append(_resumen_columna_antes_despues(df_crudo["direccion"], s, "pacman_states", "Trim + mayúsculas; dominio {N, S, O, E}", corr, inv))
    df["direccion"] = s

    sx, inv_x = _validar_rango_entero(df["pacman_x"], 0, 14)
    sy, inv_y = _validar_rango_entero(df["pacman_y"], 0, 12)
    df["pacman_x"] = sx
    df["pacman_y"] = sy
    paredes_pac = _invalidar_paredes(df, "pacman_x", "pacman_y", transitables)
    cambios.append(_resumen_columna_antes_despues(df_crudo["pacman_x"], df["pacman_x"], "pacman_states", "Entero en [0, 14] y celda transitable (.) en mapa; 999 -> NA", 0, inv_x + paredes_pac))
    cambios.append(_resumen_columna_antes_despues(df_crudo["pacman_y"], df["pacman_y"], "pacman_states", "Entero en [0, 12] y celda transitable (.) en mapa", 0, inv_y + paredes_pac))

    s, inv = _validar_rango_entero(df["vidas"], 1, 3)
    cambios.append(_resumen_columna_antes_despues(df_crudo["vidas"], s, "pacman_states", "Entero en [1, 3]; negativos como -5 -> NA", 0, inv))
    df["vidas"] = s

    s, inv = _validar_rango_entero(df["puntuacion"], 0, PUNTUACION_MAX_VALIDA)
    cambios.append(_resumen_columna_antes_despues(df_crudo["puntuacion"], s, "pacman_states", f"Entero en [0, {PUNTUACION_MAX_VALIDA}]; centinela 99999999 -> NA", 0, inv))
    df["puntuacion"] = s

    # comida_restante: [0, comida_inicial[mapa_id]]
    max_comida = df["mapa_id"].map(comida_inicial)
    comida_num = pd.to_numeric(df["comida_restante"], errors="coerce")
    inval_comida = comida_num.notna() & ((comida_num < 0) | (comida_num > max_comida) | (comida_num % 1 != 0))
    inv_c = int(inval_comida.sum())
    s_comida = comida_num.where(~inval_comida, other=np.nan).astype("Int64")
    s_comida.name = "comida_restante"
    cambios.append(_resumen_columna_antes_despues(df_crudo["comida_restante"], s_comida, "pacman_states", "Entero en [0, comida_inicial(mapa_id)]; -15 -> NA", 0, inv_c))
    df["comida_restante"] = s_comida

    s, inv = _validar_rango_entero(df["pildoras_restantes"], 0, 4)
    cambios.append(_resumen_columna_antes_despues(df_crudo["pildoras_restantes"], s, "pacman_states", "Entero en [0, 4]", 0, inv))
    df["pildoras_restantes"] = s

    s, corr, inv_fmt = _parsear_entero_con_sufijo(df["tiempo_poder"], "turnos")
    s, inv_rng = _validar_rango_entero(s, 0, 13)
    cambios.append(_resumen_columna_antes_despues(df_crudo["tiempo_poder"], s, "pacman_states", "Eliminar sufijo 'turnos', entero en [0, 13]", corr, inv_fmt + inv_rng))
    df["tiempo_poder"] = s

    # -1 es válido en dist_comida y dist_pildora
    s, inv = _validar_rango_entero(df["dist_comida"], -1, None)
    cambios.append(_resumen_columna_antes_despues(df_crudo["dist_comida"], s, "pacman_states", "Entero >= -1 (-1 válido sin comida restante)", 0, inv))
    df["dist_comida"] = s

    s, corr, inv_fmt = _parsear_entero_con_sufijo(df["dist_pildora"], "bloques")
    s, inv_rng = _validar_rango_entero(s, -1, None)
    cambios.append(_resumen_columna_antes_despues(df_crudo["dist_pildora"], s, "pacman_states", "Eliminar sufijo 'bloques', entero >= -1 (-1 válido sin píldoras)", corr, inv_fmt + inv_rng))
    df["dist_pildora"] = s

    s, inv = _validar_rango_entero(df["movimientos_validos"], 1, 4)
    cambios.append(_resumen_columna_antes_despues(df_crudo["movimientos_validos"], s, "pacman_states", "Entero en [1, 4]; valor 8 -> NA", 0, inv))
    df["movimientos_validos"] = s

    s, corr, inv_fmt = _parsear_entero_con_sufijo(df["dist_min_registrada"], "bloques")
    s, inv_rng = _validar_rango_entero(s, 0, None)
    cambios.append(_resumen_columna_antes_despues(df_crudo["dist_min_registrada"], s, "pacman_states", "Eliminar sufijo 'bloques', entero >= 0", corr, inv_fmt + inv_rng))
    df["dist_min_registrada"] = s

    s, inv = _validar_rango_entero(df["fantasmas_cercanos"], 0, 4)
    cambios.append(_resumen_columna_antes_despues(df_crudo["fantasmas_cercanos"], s, "pacman_states", "Entero en [0, 4]", 0, inv))
    df["fantasmas_cercanos"] = s

    # poder_activo: '0'/'No' -> 0, '1'/'Sí' -> 1
    pa_crudo = df["poder_activo"].astype(str).str.strip().str.lower()
    pa_num = pa_crudo.map(PODER_ACTIVO_MAP)
    corr_pa = int(((pa_num.notna()) & (df["poder_activo"].astype(str).isin(["No", "Sí"]))).sum())
    inv_pa = int(pa_num.isna().sum())
    s_pa = pa_num.astype("Int64")
    s_pa.name = "poder_activo"
    cambios.append(_resumen_columna_antes_despues(df_crudo["poder_activo"], s_pa, "pacman_states", "Mapeo {'0','No'}->0 y {'1','Sí'}->1 a Int64", corr_pa, inv_pa))
    df["poder_activo"] = s_pa

    # 2. Variables de games
    s, corr, inv = _normalizar_categoria(df["estrategia"], "lower", validos=ESTRATEGIAS_VALIDAS)
    cambios.append(_resumen_columna_antes_despues(df_crudo["estrategia"], s, "games", "Trim + minúsculas; dominio {aleatorio, recolector, evasivo, hibrido}", corr, inv))
    df["estrategia"] = s

    s, corr, inv = _normalizar_categoria(df["resultado_final"], "lower", validos=RESULTADOS_VALIDOS)
    cambios.append(_resumen_columna_antes_despues(df_crudo["resultado_final"], s, "games", "Trim + minúsculas; dominio {derrota, victoria, limite}", corr, inv))
    df["resultado_final"] = s

    prob = pd.to_numeric(df["prob_mov_fantasma"], errors="coerce")
    inv_prob_mask = prob.notna() & (~prob.isin(PROB_MOV_VALIDAS))
    inv_prob = int(inv_prob_mask.sum())
    s_prob = prob.where(~inv_prob_mask, other=np.nan).astype("float64")
    s_prob.name = "prob_mov_fantasma"
    cambios.append(_resumen_columna_antes_despues(df_crudo["prob_mov_fantasma"], s_prob, "games", "Dominio {0.50, 0.70, 0.90}; valor 1.5 -> NA", 0, inv_prob))
    df["prob_mov_fantasma"] = s_prob

    agr = pd.to_numeric(df["agresividad"], errors="coerce")
    inv_agr_mask = agr.notna() & (~agr.isin(AGRESIVIDAD_VALIDAS))
    inv_agr = int(inv_agr_mask.sum())
    s_agr = agr.where(~inv_agr_mask, other=np.nan).astype("float64")
    s_agr.name = "agresividad"
    cambios.append(_resumen_columna_antes_despues(df_crudo["agresividad"], s_agr, "games", "Dominio {0.55, 0.75, 0.95}", 0, inv_agr))
    df["agresividad"] = s_agr

    s, inv = _validar_rango_entero(df["puntuacion_final"], 0, PUNTUACION_MAX_VALIDA)
    cambios.append(_resumen_columna_antes_despues(df_crudo["puntuacion_final"], s, "games", f"Entero en [0, {PUNTUACION_MAX_VALIDA}]; centinela 99999999 -> NA", 0, inv))
    df["puntuacion_final"] = s

    # 3. Variables de game_metadata
    s, corr, inv = _normalizar_categoria(df["tema_visual"], "lower", validos=TEMAS_VALIDOS)
    cambios.append(_resumen_columna_antes_despues(df_crudo["tema_visual"], s, "game_metadata", "Trim + minúsculas; dominio {azul, clasico, neon}", corr, inv))
    df["tema_visual"] = s

    s, inv = _validar_rango_entero(df["volumen"], 0, 100)
    cambios.append(_resumen_columna_antes_despues(df_crudo["volumen"], s, "game_metadata", "Entero en [0, 100]; valor 180 -> NA", 0, inv))
    df["volumen"] = s

    s, corr, inv = _normalizar_categoria(df["resolucion"], "lower", validos=RESOLUCIONES_VALIDAS)
    cambios.append(_resumen_columna_antes_despues(df_crudo["resolucion"], s, "game_metadata", "Trim + minúsculas; dominio {720p, 1080p, 1440p}", corr, inv))
    df["resolucion"] = s

    s, corr, inv = _normalizar_categoria(df["control"], "lower", validos=CONTROLES_VALIDOS)
    cambios.append(_resumen_columna_antes_despues(df_crudo["control"], s, "game_metadata", "Trim + minúsculas; dominio {teclado, mando}", corr, inv))
    df["control"] = s

    s, corr, inv = _normalizar_categoria(df["idioma"], "lower", validos=IDIOMAS_VALIDOS)
    cambios.append(_resumen_columna_antes_despues(df_crudo["idioma"], s, "game_metadata", "Trim + minúsculas; dominio {es, en, pt}", corr, inv))
    df["idioma"] = s

    # 4. Variables de ghost_states (4 fantasmas)
    paredes_fantasmas: dict[str, int] = {}
    for g in FANTASMAS:
        x_col = f"ghost_x_{g}"
        y_col = f"ghost_y_{g}"
        dir_col = f"direccion_fantasma_{g}"
        est_col = f"estado_fantasma_{g}"

        sx, inv_gx = _validar_rango_entero(df[x_col], 0, 14)
        sy, inv_gy = _validar_rango_entero(df[y_col], 0, 12)
        df[x_col] = sx
        df[y_col] = sy
        pared_g = _invalidar_paredes(df, x_col, y_col, transitables)
        paredes_fantasmas[g] = pared_g

        cambios.append(_resumen_columna_antes_despues(df_crudo[x_col], df[x_col], f"ghost_states ({g})", "Entero en [0, 14] y celda transitable (.)", 0, inv_gx + pared_g))
        cambios.append(_resumen_columna_antes_despues(df_crudo[y_col], df[y_col], f"ghost_states ({g})", "Entero en [0, 12] y celda transitable (.); -3 -> NA", 0, inv_gy + pared_g))

        s_dir, corr_dir, inv_dir = _normalizar_categoria(df[dir_col], "upper", validos=DIRECCIONES_VALIDAS)
        cambios.append(_resumen_columna_antes_despues(df_crudo[dir_col], s_dir, f"ghost_states ({g})", "Trim + mayúsculas; dominio {N, S, O, E}", corr_dir, inv_dir))
        df[dir_col] = s_dir

        s_est, corr_est, inv_est = _normalizar_categoria(df[est_col], "lower", mapeo=ESTADOS_FANTASMA_MAP)
        cambios.append(_resumen_columna_antes_despues(df_crudo[est_col], s_est, f"ghost_states ({g})", "Trim + minúsculas + corrección ('nomral'->'normal', 'vulnreable'->'vulnerable')", corr_est, inv_est))
        df[est_col] = s_est

    # 5. Reglas de coherencia cruzada verificadas tras limpieza
    mask_pa = df["poder_activo"].notna() & df["tiempo_poder"].notna()
    incoh_poder = int((df.loc[mask_pa, "poder_activo"] != (df.loc[mask_pa, "tiempo_poder"] > 0).astype("Int64")).sum())

    mask_pil = df["pildoras_restantes"].notna() & df["dist_pildora"].notna()
    incoh_pildora = int(((df.loc[mask_pil, "pildoras_restantes"] == 0) != (df.loc[mask_pil, "dist_pildora"] == -1)).sum())

    mask_com = df["comida_restante"].notna() & df["dist_comida"].notna()
    incoh_comida = int(((df.loc[mask_com, "comida_restante"] == 0) != (df.loc[mask_com, "dist_comida"] == -1)).sum())

    # Coincidencias de coordenadas entre fantasmas (válidas en el simulador)
    colisiones_entre_fantasmas = 0
    for i, g1 in enumerate(FANTASMAS):
        for g2 in FANTASMAS[i + 1 :]:
            valid = df[f"ghost_x_{g1}"].notna() & df[f"ghost_y_{g1}"].notna() & df[f"ghost_x_{g2}"].notna() & df[f"ghost_y_{g2}"].notna()
            colisiones_entre_fantasmas += int(
                ((df.loc[valid, f"ghost_x_{g1}"] == df.loc[valid, f"ghost_x_{g2}"])
                 & (df.loc[valid, f"ghost_y_{g1}"] == df.loc[valid, f"ghost_y_{g2}"])).sum()
            )

    resumen = {
        "filas_entrada": int(df_crudo.shape[0]),
        "filas_salida": int(df.shape[0]),
        "columnas": int(df.shape[1]),
        "duplicados_clave_post_limpieza": int(df.duplicated(subset=["partida_id", "turno"]).sum()),
        "nulos_totales_antes": int(df_crudo.isna().sum().sum()),
        "nulos_totales_despues": int(df.isna().sum().sum()),
        "paredes_invalidadas": {"pacman": paredes_pac, "fantasmas": paredes_fantasmas},
        "coherencia_cruzada": {
            "inconsistencias_poder_activo_vs_tiempo_poder": incoh_poder,
            "inconsistencias_pildoras_0_vs_dist_menos1": incoh_pildora,
            "inconsistencias_comida_0_vs_dist_menos1": incoh_comida,
            "pares_fantasmas_compartiendo_celda_validos_conservados": colisiones_entre_fantasmas,
        },
        "detalle_columnas": cambios,
    }
    return df, resumen


def dividir_por_partida(
    df: pd.DataFrame,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Divide df por partida_id en ~70% train, 15% val y 15% test usando GroupShuffleSplit."""
    splitter_1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=random_state)
    idx_train, idx_temp = next(splitter_1.split(df, df["pierde_vida"], groups=df["partida_id"]))

    train_df = df.iloc[idx_train].copy().reset_index(drop=True)
    temp_df = df.iloc[idx_temp].copy().reset_index(drop=True)

    splitter_2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=random_state)
    idx_val, idx_test = next(splitter_2.split(temp_df, temp_df["pierde_vida"], groups=temp_df["partida_id"]))

    val_df = temp_df.iloc[idx_val].copy().reset_index(drop=True)
    test_df = temp_df.iloc[idx_test].copy().reset_index(drop=True)

    ids_train = set(train_df["partida_id"].unique())
    ids_val = set(val_df["partida_id"].unique())
    ids_test = set(test_df["partida_id"].unique())

    assert ids_train.isdisjoint(ids_val), "Fuga de partidas entre train y val."
    assert ids_train.isdisjoint(ids_test), "Fuga de partidas entre train y test."
    assert ids_val.isdisjoint(ids_test), "Fuga de partidas entre val y test."
    assert len(train_df) + len(val_df) + len(test_df) == len(df), "Se perdieron filas en la partición."

    def _stats(part: pd.DataFrame) -> dict[str, Any]:
        return {
            "partidas": int(part["partida_id"].nunique()),
            "filas": int(len(part)),
            "proporcion_filas": round(len(part) / len(df), 4),
            "pierde_vida_1": int((part["pierde_vida"] == 1).sum()),
            "pierde_vida_0": int((part["pierde_vida"] == 0).sum()),
            "tasa_pierde_vida": round(float(part["pierde_vida"].mean()), 4),
        }

    info = {
        "metodo": "GroupShuffleSplit (agrupado por partida_id)",
        "random_state": random_state,
        "disjuntos_verificados": True,
        "resumen": {
            "train": _stats(train_df),
            "val": _stats(val_df),
            "test": _stats(test_df),
        },
        "partida_ids": {
            "train": sorted(int(x) for x in ids_train),
            "val": sorted(int(x) for x in ids_val),
            "test": sorted(int(x) for x in ids_test),
        },
    }
    return train_df, val_df, test_df, info


def ejecutar_eda_train(train_df: pd.DataFrame, figuras_dir: Path) -> dict[str, Any]:
    """Ejecuta EDA exclusivamente sobre train y genera gráficas PNG en figuras_dir."""
    figuras_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.25})

    nulos_train = {
        col: {"nulos": int(cnt), "pct": round(float(cnt / len(train_df) * 100), 2)}
        for col, cnt in train_df.isna().sum().items()
        if cnt > 0
    }

    vc_target = train_df["pierde_vida"].value_counts().sort_index()
    target_stats = {
        "conteos": {int(k): int(v) for k, v in vc_target.items()},
        "porcentajes": {int(k): round(float(v / len(train_df) * 100), 2) for k, v in vc_target.items()},
    }

    # Estadísticas descriptivas numéricas clave (observables + resumen)
    cols_num_clave = [
        "turno",
        "pacman_x",
        "pacman_y",
        "vidas",
        "puntuacion",
        "comida_restante",
        "pildoras_restantes",
        "tiempo_poder",
        "dist_comida",
        "dist_pildora",
        "movimientos_validos",
        "dist_min_registrada",
        "fantasmas_cercanos",
        "poder_activo",
        "prob_mov_fantasma",
        "agresividad",
        "ev_acum_total",
        "ev_acum_comida",
        "ev_acum_poder",
        "ev_acum_fantasma_comido",
        "ev_acum_muerte",
        "ev_acum_puntos",
    ]
    desc_df = train_df[cols_num_clave].astype("float64").describe().T
    desc_df["skew"] = train_df[cols_num_clave].astype("float64").skew()
    desc_dict = desc_df[["count", "mean", "std", "min", "25%", "50%", "75%", "max", "skew"]].round(3).to_dict(orient="index")

    por_mapa = (
        train_df.groupby("mapa_id", dropna=False)
        .agg(
            filas=("pierde_vida", "count"),
            partidas=("partida_id", "nunique"),
            tasa_pierde_vida=("pierde_vida", "mean"),
        )
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )

    por_estrategia = (
        train_df.groupby("estrategia", dropna=False)
        .agg(
            filas=("pierde_vida", "count"),
            partidas=("partida_id", "nunique"),
            tasa_pierde_vida=("pierde_vida", "mean"),
        )
        .round(4)
        .reset_index()
        .to_dict(orient="records")
    )

    cruce_mapa_estrategia = (
        train_df.pivot_table(
            index="mapa_id",
            columns="estrategia",
            values="pierde_vida",
            aggfunc="mean",
        )
        .round(4)
    )

    cols_cat = [
        "mapa_id",
        "estrategia",
        "direccion",
        "resultado_final",
        "tema_visual",
        "resolucion",
        "control",
        "idioma",
        "estado_fantasma_blinky",
        "estado_fantasma_pinky",
        "estado_fantasma_inky",
        "estado_fantasma_clyde",
    ]
    frecuencias_cat = {
        col: {str(k): int(v) for k, v in train_df[col].value_counts(dropna=False).items()}
        for col in cols_cat
    }

    # Correlaciones numéricas (solo variables observables y target; excluimos cierre futuro y metadatos técnicos)
    cols_corr = [
        "turno",
        "vidas",
        "puntuacion",
        "comida_restante",
        "pildoras_restantes",
        "tiempo_poder",
        "dist_comida",
        "dist_pildora",
        "movimientos_validos",
        "dist_min_registrada",
        "fantasmas_cercanos",
        "poder_activo",
        "prob_mov_fantasma",
        "agresividad",
        "ev_acum_comida",
        "ev_acum_poder",
        "ev_acum_fantasma_comido",
        "ev_acum_muerte",
        "ev_acum_puntos",
        "pierde_vida",
    ]
    corr_mat = train_df[cols_corr].astype("float64").corr()
    corr_target = corr_mat["pierde_vida"].drop("pierde_vida").sort_values(key=lambda s: s.abs(), ascending=False)

    # Pares altamente redundantes (|r| >= 0.70)
    pares_redundantes: list[dict[str, Any]] = []
    cols_list = list(corr_mat.columns)
    for i in range(len(cols_list)):
        for j in range(i + 1, len(cols_list)):
            c1, c2 = cols_list[i], cols_list[j]
            if c1 == "pierde_vida" or c2 == "pierde_vida":
                continue
            r = float(corr_mat.loc[c1, c2])
            if abs(r) >= 0.70:
                pares_redundantes.append({"var_1": c1, "var_2": c2, "pearson_r": round(r, 4)})
    pares_redundantes.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    # --- Gráfica 1: Distribución de pierde_vida y tasa por turno ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colores = ["#2b7bba", "#d95f02"]
    barras = axes[0].bar(["0 (Sobrevive)", "1 (Pierde vida)"], [vc_target[0], vc_target[1]], color=colores)
    axes[0].set_title("Distribución de pierde_vida (Train)")
    axes[0].set_ylabel("Número de estados")
    axes[0].set_ylim(0, max(vc_target[0], vc_target[1]) * 1.15)
    for b, cnt in zip(barras, [vc_target[0], vc_target[1]]):
        pct = cnt / len(train_df) * 100
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{cnt:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=9)

    tasa_turno = train_df.groupby("turno")["pierde_vida"].agg(["mean", "count"]).reset_index()
    axes[1].plot(tasa_turno["turno"], tasa_turno["mean"] * 100, color="#d95f02", linewidth=1.8)
    axes[1].set_title("Tasa de pierde_vida (%) según turno en Train")
    axes[1].set_xlabel("Turno (t)")
    axes[1].set_ylabel("% estados con pierde_vida = 1")
    axes[1].set_ylim(0, max(50, float(tasa_turno["mean"].max() * 100) + 5))
    fig.tight_layout()
    fig.savefig(figuras_dir / "01_distribucion_pierde_vida.png")
    plt.close(fig)

    # --- Gráfica 2: Riesgo por mapa_id y estrategia ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    df_mapa = pd.DataFrame(por_mapa).sort_values("mapa_id")
    axes[0].bar(df_mapa["mapa_id"], df_mapa["tasa_pierde_vida"] * 100, color="#3b82f6")
    axes[0].set_title("Tasa de pierde_vida por mapa_id")
    axes[0].set_ylabel("% pierde_vida = 1")
    for idx, row in enumerate(df_mapa.itertuples()):
        axes[0].text(idx, row.tasa_pierde_vida * 100 + 0.6, f"{row.tasa_pierde_vida*100:.1f}%", ha="center", fontsize=8)

    df_est = pd.DataFrame(por_estrategia).sort_values("tasa_pierde_vida", ascending=False)
    axes[1].bar(df_est["estrategia"], df_est["tasa_pierde_vida"] * 100, color="#10b981")
    axes[1].set_title("Tasa de pierde_vida por estrategia")
    axes[1].set_ylabel("% pierde_vida = 1")
    for idx, row in enumerate(df_est.itertuples()):
        axes[1].text(idx, row.tasa_pierde_vida * 100 + 0.6, f"{row.tasa_pierde_vida*100:.1f}%", ha="center", fontsize=8)

    im = axes[2].imshow(cruce_mapa_estrategia.values * 100, cmap="YlOrRd", aspect="auto")
    axes[2].set_xticks(range(len(cruce_mapa_estrategia.columns)))
    axes[2].set_xticklabels(cruce_mapa_estrategia.columns, rotation=25, ha="right")
    axes[2].set_yticks(range(len(cruce_mapa_estrategia.index)))
    axes[2].set_yticklabels(cruce_mapa_estrategia.index)
    axes[2].set_title("Mapa × Estrategia (% pierde_vida)")
    for i in range(cruce_mapa_estrategia.shape[0]):
        for j in range(cruce_mapa_estrategia.shape[1]):
            val = cruce_mapa_estrategia.iloc[i, j] * 100
            axes[2].text(j, i, f"{val:.1f}%", ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figuras_dir / "02_riesgo_por_mapa_y_estrategia.png")
    plt.close(fig)

    # --- Gráfica 3: Distribuciones de variables clave según pierde_vida ---
    vars_dist = [
        ("dist_min_registrada", "Distancia BFS mín. a fantasma"),
        ("fantasmas_cercanos", "Fantasmas cercanos (BFS <= 4)"),
        ("tiempo_poder", "Turnos de poder restantes"),
        ("dist_comida", "Distancia BFS a comida (-1=sin comida)"),
        ("comida_restante", "Comida restante"),
        ("turno", "Turno t"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (col, titulo) in zip(axes.ravel(), vars_dist):
        s0 = train_df.loc[train_df["pierde_vida"] == 0, col].dropna().astype("float64")
        s1 = train_df.loc[train_df["pierde_vida"] == 1, col].dropna().astype("float64")
        ax.hist([s0, s1], bins=20, density=True, label=["pierde_vida=0", "pierde_vida=1"], color=["#2b7bba", "#d95f02"], alpha=0.75)
        ax.set_title(titulo)
        ax.set_ylabel("Densidad")
        ax.legend(fontsize=8)
    fig.suptitle("Distribuciones en Train según pierde_vida", fontsize=12)
    fig.tight_layout()
    fig.savefig(figuras_dir / "03_distribucion_variables_clave.png")
    plt.close(fig)

    # --- Gráfica 4: Mapa de calor de correlaciones numéricas y top correlaciones ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.6, 1.0]})
    im = axes[0].imshow(corr_mat.values, cmap="coolwarm", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(corr_mat.columns)))
    axes[0].set_xticklabels(corr_mat.columns, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticks(range(len(corr_mat.index)))
    axes[0].set_yticklabels(corr_mat.index, fontsize=8)
    axes[0].set_title("Matriz de correlaciones (Train — variables observables)")
    for i in range(corr_mat.shape[0]):
        for j in range(corr_mat.shape[1]):
            val = corr_mat.iloc[i, j]
            if abs(val) >= 0.35 or i == j:
                axes[0].text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.5, color="black")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    top_c = corr_target.head(14)[::-1]
    colores_c = ["#d95f02" if v > 0 else "#2b7bba" for v in top_c.values]
    axes[1].barh(top_c.index, top_c.values, color=colores_c)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title("Correlación con pierde_vida (Train)")
    axes[1].set_xlabel("Correlación de Pearson (r)")
    axes[1].set_xlim(-0.62, 0.56)
    for idx, val in enumerate(top_c.values):
        axes[1].text(val + (0.01 if val >= 0 else -0.01), idx, f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right", fontsize=8)

    fig.tight_layout()
    fig.savefig(figuras_dir / "04_correlaciones_numericas.png")
    plt.close(fig)

    # --- Gráfica 5: Boxplots comparativos de variables clave según pierde_vida ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, (col, titulo) in zip(axes.ravel(), vars_dist):
        s0 = train_df.loc[train_df["pierde_vida"] == 0, col].dropna().astype("float64").values
        s1 = train_df.loc[train_df["pierde_vida"] == 1, col].dropna().astype("float64").values
        bp = ax.boxplot([s0, s1], tick_labels=["pierde_vida=0", "pierde_vida=1"], patch_artist=True)
        for patch, color in zip(bp["boxes"], ["#2b7bba", "#d95f02"]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title(titulo)
    fig.suptitle("Boxplots en Train según pierde_vida", fontsize=12)
    fig.tight_layout()
    fig.savefig(figuras_dir / "05_boxplots_variables_clave.png")
    plt.close(fig)

    return {
        "forma_train": {"filas": int(train_df.shape[0]), "columnas": int(train_df.shape[1])},
        "duplicados_train": int(train_df.duplicated(subset=["partida_id", "turno"]).sum()),
        "nulos_train": nulos_train,
        "target": target_stats,
        "descriptivas_numericas": desc_dict,
        "por_mapa": por_mapa,
        "por_estrategia": por_estrategia,
        "cruce_mapa_estrategia": cruce_mapa_estrategia.to_dict(),
        "frecuencias_categoricas": frecuencias_cat,
        "top_correlaciones_target": {k: round(float(v), 4) for k, v in corr_target.items()},
        "pares_redundantes_r_ge_070": pares_redundantes,
        "figuras_generadas": sorted(p.name for p in figuras_dir.glob("*.png")),
    }


def generar_reporte_limpieza_md(resumen_limp: dict[str, Any], info_split: dict[str, Any]) -> str:
    """Genera reporte Markdown ANTES/DESPUÉS de la limpieza y partición agrupada."""
    lineas = [
        "# Reporte de Fase 2 — Limpieza, Validación y Partición (`GhostPredict`)",
        "",
        "## 1. Resumen general de limpieza",
        "",
        f"- **Filas entrada (Fase 1):** {resumen_limp['filas_entrada']:,}",
        f"- **Filas salida (Fase 2 limpio):** {resumen_limp['filas_salida']:,} (sin descartar filas válidas)",
        f"- **Duplicados en clave `(partida_id, turno)`:** {resumen_limp['duplicados_clave_post_limpieza']}",
        f"- **Nulos totales ANTES:** {resumen_limp['nulos_totales_antes']:,} *(incluye 1,530 `NaN` estructurales de `ev_ultimo_turno_evento` en `t=0`)*",
        f"- **Nulos totales DESPUÉS:** {resumen_limp['nulos_totales_despues']:,} *(incremento debido únicamente a valores corruptos/fuera de dominio pasados a `NA` para imputación exclusiva en `train` en Fase 3)*",
        f"- **Paredes inválidas detectadas vs `maze_layouts.json`:** {resumen_limp['paredes_invalidadas']}",
        f"- **Verificación de coherencia cruzada:** {resumen_limp['coherencia_cruzada']}",
        "",
        "## 2. Tabla comparativa ANTES / DESPUÉS por columna tratada",
        "",
        "| Columna | Fuente | Dtype antes → después | Nulos antes → después | Únicos antes → después | Formato/cat. corregidos | Inválidos → NA | Regla aplicada |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for c in resumen_limp["detalle_columnas"]:
        lineas.append(
            f"| `{c['columna']}` | `{c['fuente']}` | `{c['dtype_antes']}` → `{c['dtype_despues']}` | "
            f"{c['nulos_antes']:,} → {c['nulos_despues']:,} | {c['unicos_antes']} → {c['unicos_despues']} | "
            f"{c['correcciones_formato_categoria']:,} | {c['valores_invalidos_a_nan']:,} | {c['regla_aplicada']} |"
        )

    lineas.extend(
        [
            "",
            "## 3. Partición agrupada por `partida_id` (70 / 15 / 15)",
            "",
            f"- **Método:** {info_split['metodo']} (`random_state={info_split['random_state']}`)",
            f"- **Partidas disjuntas verificadas (`assert`):** {info_split['disjuntos_verificados']}",
            "",
            "| Conjunto | Partidas | Filas | Proporción filas | `pierde_vida=1` | `pierde_vida=0` | Tasa `pierde_vida` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for nombre, st in info_split["resumen"].items():
        lineas.append(
            f"| `{nombre}` | {st['partidas']:,} | {st['filas']:,} | {st['proporcion_filas']*100:.2f}% | "
            f"{st['pierde_vida_1']:,} | {st['pierde_vida_0']:,} | {st['tasa_pierde_vida']*100:.2f}% |"
        )
    lineas.append("")
    return "\n".join(lineas)


def generar_reporte_eda_md(eda: dict[str, Any], info_split: dict[str, Any]) -> str:
    """Genera reporte técnico de EDA realizado exclusivamente sobre train."""
    t = eda["target"]
    lineas = [
        "# Reporte de EDA sobre Entrenamiento (`train`) — Fase 2 (`GhostPredict`)",
        "",
        "> **Regla anti-fuga:** Este análisis exploratorio se realizó **exclusivamente sobre `train`**; `val` y `test` no se utilizaron para inspecciones ni decisiones.",
        "",
        "## 1. Dimensiones, nulos y balance del objetivo (`pierde_vida`)",
        "",
        f"- **Dimensiones de `train`:** {eda['forma_train']['filas']:,} filas × {eda['forma_train']['columnas']} columnas ({info_split['resumen']['train']['partidas']:,} partidas únicas)",
        f"- **Duplicados en `(partida_id, turno)`:** {eda['duplicados_train']}",
        f"- **Distribución de `pierde_vida`:** clase `0` = {t['conteos'][0]:,} ({t['porcentajes'][0]}%), clase `1` = {t['conteos'][1]:,} ({t['porcentajes'][1]}%). Desbalance moderado (~2:1), manejable con métricas como PR-AUC / F1 / ROC-AUC y pesos de clase ajustados solo en `train`.",
        "",
        "### Nulos residuales en `train` (para imputación en Fase 3)",
        "",
        "| Columna | Nulos en `train` | % en `train` |",
        "|---|---:|---:|",
    ]
    for col, info in sorted(eda["nulos_train"].items(), key=lambda x: x[1]["nulos"], reverse=True):
        lineas.append(f"| `{col}` | {info['nulos']:,} | {info['pct']:.2f}% |")

    lineas.extend(["", "## 2. Análisis por `mapa_id` y `estrategia` en `train`", "", "| mapa_id | Partidas | Filas | Tasa `pierde_vida` |", "|---|---:|---:|---:|"])
    for r in eda["por_mapa"]:
        lineas.append(f"| `{r['mapa_id']}` | {r['partidas']:,} | {r['filas']:,} | {r['tasa_pierde_vida']*100:.2f}% |")

    lineas.extend(["", "| estrategia | Partidas | Filas | Tasa `pierde_vida` |", "|---|---:|---:|---:|"])
    for r in eda["por_estrategia"]:
        lineas.append(f"| `{r['estrategia']}` | {r['partidas']:,} | {r['filas']:,} | {r['tasa_pierde_vida']*100:.2f}% |")

    lineas.extend(["", "## 3. Correlaciones principales con `pierde_vida` y redundancias", "", "| Variable | Correlación Pearson con `pierde_vida` |", "|---|---:|"])
    for col, r in list(eda["top_correlaciones_target"].items())[:12]:
        lineas.append(f"| `{col}` | {r:+.4f} |")

    lineas.extend(["", "### Pares de variables altamente colineales (`|r| >= 0.70`)", "", "| Variable 1 | Variable 2 | Pearson `r` |", "|---|---|---:|"])
    for p in eda["pares_redundantes_r_ge_070"]:
        lineas.append(f"| `{p['var_1']}` | `{p['var_2']}` | {p['pearson_r']:+.4f} |")

    lineas.extend(
        [
            "",
            "## 4. Interpretación técnica: patrones, redundancias y riesgos/sesgos a evitar en Fase 3",
            "",
            "1. **Señales de proximidad y vulnerabilidad:** `dist_min_registrada` (correlación negativa) y `fantasmas_cercanos` (correlación positiva) son las señales instantáneas más fuertes de pérdida de vida en `(t, t+10]`, moduladas fuertemente por `tiempo_poder` / `poder_activo`.",
            "2. **Redundancias estructurales:** `poder_activo` y `tiempo_poder` codifican el mismo régimen (el primero es indicador binario de `tiempo_poder > 0`); `puntuacion` y `ev_acum_puntos`, así como `comida_restante` y `ev_acum_comida`, muestran colinealidad muy alta.",
            "3. **Riesgo crítico de fuga temporal (`games.csv`):** Las columnas `turnos_finales`, `puntuacion_final`, `vidas_finales` y `resultado_final` solo se conocen al cerrar la partida y **deben excluirse** del modelado predictivo en `t`.",
            "4. **Ruido sintético e identificadores (`game_metadata.csv` y claves):** `partida_id`, `codigo_sesion`, `semilla_simulacion`, `ruido_aleatorio`, `tema_visual`, `volumen`, `resolucion`, `control` e `idioma` no afectan la dinámica del simulador según `DICCIONARIO.md` y deben excluirse para evitar sobreajuste espurio.",
            "5. **Valores especiales válidos:** `-1` en `dist_comida` y `dist_pildora` indica ausencia de comida/píldoras restantes; para modelos lineales o basados en distancias en Fase 3 convendrá crear un indicador binario (`sin_pildoras`) y evitar tratar `-1` como una distancia física continua.",
            "",
            "## 5. Figuras generadas",
            "",
        ]
    )
    for fig_name in eda["figuras_generadas"]:
        lineas.append(f"- `artifacts/fase2/figuras/{fig_name}`")
    lineas.append("")
    return "\n".join(lineas)


def imprimir_resumen_consola(resumen_limp: dict[str, Any], info_split: dict[str, Any], eda: dict[str, Any]) -> None:
    """Imprime resumen legible de limpieza, partición y EDA."""
    print("=" * 80)
    print("GHOSTPREDICT — FASE 2: LIMPIEZA, PARTICIÓN AGRUPADA Y EDA EN TRAIN")
    print("=" * 80)
    print(f"Filas: {resumen_limp['filas_entrada']:,} -> {resumen_limp['filas_salida']:,} | Nulos: {resumen_limp['nulos_totales_antes']:,} -> {resumen_limp['nulos_totales_despues']:,}")
    print(f"Coherencia cruzada: {resumen_limp['coherencia_cruzada']}")
    print("-" * 80)
    print("Columnas modificadas / validadas (resumen):")
    for c in resumen_limp["detalle_columnas"]:
        if c["correcciones_formato_categoria"] > 0 or c["valores_invalidos_a_nan"] > 0 or c["dtype_antes"] != c["dtype_despues"]:
            print(
                f"  - {c['columna']:28s} | {c['dtype_antes']:8s}->{c['dtype_despues']:8s} | "
                f"nulos {c['nulos_antes']:5d}->{c['nulos_despues']:5d} | fmt={c['correcciones_formato_categoria']:5d} | inv->NA={c['valores_invalidos_a_nan']:5d}"
            )
    print("-" * 80)
    print("Particiones agrupadas por partida_id (disjuntos=True):")
    for k, st in info_split["resumen"].items():
        print(f"  - {k:5s}: {st['partidas']:4d} partidas | {st['filas']:6,d} filas ({st['proporcion_filas']*100:5.2f}%) | pierde_vida=1: {st['tasa_pierde_vida']*100:5.2f}%")
    print("-" * 80)
    print(f"EDA Train target: {eda['target']}")
    print(f"EDA Train top 6 correlaciones con pierde_vida: {dict(list(eda['top_correlaciones_target'].items())[:6])}")
    print(f"Figuras PNG: {eda['figuras_generadas']}")
    print("=" * 80)


def ejecutar_fase2(
    ruta_fase1: Path = Path("data/procesado/ghostpredict_fase1_integrado.csv"),
    ruta_mapas: Path = Path("Proyecto1/GhostPredict_Estudiantes/maze_layouts.json"),
    output_dir: Path = Path("data/procesado"),
    artifacts_dir: Path = Path("artifacts/fase2"),
) -> dict[str, Any]:
    """Ejecuta de punta a punta la Fase 2 y persiste datasets y reportes."""
    if not ruta_fase1.is_file():
        raise FileNotFoundError(f"No existe el dataset de Fase 1: {ruta_fase1}")

    df_crudo = pd.read_csv(ruta_fase1, encoding="utf-8", low_memory=False)
    transitables, comida_inicial = cargar_laberintos(ruta_mapas)

    df_limpio, resumen_limp = limpiar_y_validar(df_crudo, transitables, comida_inicial)
    train_df, val_df, test_df, info_split = dividir_por_partida(df_limpio, random_state=RANDOM_STATE)

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figuras_dir = artifacts_dir / "figuras"

    eda_train = ejecutar_eda_train(train_df, figuras_dir)

    df_limpio.to_csv(output_dir / "ghostpredict_fase2_limpio.csv", index=False, encoding="utf-8")
    train_df.to_csv(output_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(output_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(output_dir / "test.csv", index=False, encoding="utf-8")

    with (artifacts_dir / "resumen_limpieza_fase2.json").open("w", encoding="utf-8") as fh:
        json.dump(resumen_limp, fh, ensure_ascii=False, indent=2)
    with (artifacts_dir / "particiones_partida_id.json").open("w", encoding="utf-8") as fh:
        json.dump(info_split, fh, ensure_ascii=False, indent=2)
    with (artifacts_dir / "resumen_eda_train.json").open("w", encoding="utf-8") as fh:
        json.dump(eda_train, fh, ensure_ascii=False, indent=2)

    (artifacts_dir / "reporte_limpieza_fase2.md").write_text(
        generar_reporte_limpieza_md(resumen_limp, info_split), encoding="utf-8"
    )
    (artifacts_dir / "reporte_eda_train.md").write_text(
        generar_reporte_eda_md(eda_train, info_split), encoding="utf-8"
    )

    imprimir_resumen_consola(resumen_limp, info_split, eda_train)
    return {"limpieza": resumen_limp, "split": info_split, "eda_train": eda_train}


if __name__ == "__main__":
    ejecutar_fase2()
