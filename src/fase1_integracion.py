"""Fase 1 de GhostPredict: carga, auditoría, transformación temporalmente segura e integración.

Este módulo implementa la Fase 1 del proyecto GhostPredict (OLC2, diciembre 2026)
sin modificar los archivos originales ni realizar limpieza profunda de dominios o
imputación de nulos (tareas correspondientes a la Fase 2).

Salidas generadas:
    - data/procesado/ghostpredict_fase1_integrado.csv
    - artifacts/fase1/reporte_fase1.md
    - artifacts/fase1/resumen_auditoria_fase1.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ORDEN_FANTASMAS: tuple[str, ...] = ("Blinky", "Pinky", "Inky", "Clyde")
MAPA_FANTASMAS: dict[str, str] = {nombre.lower(): nombre for nombre in ORDEN_FANTASMAS}
EVENTOS_ESPERADOS: tuple[str, ...] = (
    "comida",
    "poder",
    "fantasma_comido",
    "muerte",
    "victoria",
)
EVENTOS_PUNTUACION: tuple[str, ...] = ("comida", "poder", "fantasma_comido")

COLUMNAS_ESPERADAS: dict[str, tuple[str, ...]] = {
    "games": (
        "partida_id",
        "mapa_id",
        "estrategia",
        "prob_mov_fantasma",
        "agresividad",
        "vidas_iniciales",
        "turnos_finales",
        "puntuacion_final",
        "vidas_finales",
        "resultado_final",
        "semilla_simulacion",
    ),
    "pacman_states": (
        "partida_id",
        "turno",
        "mapa_id",
        "pacman_x",
        "pacman_y",
        "direccion",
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
        "pierde_vida",
    ),
    "ghost_states": (
        "partida_id",
        "turno",
        "fantasma",
        "ghost_x",
        "ghost_y",
        "direccion_fantasma",
        "estado_fantasma",
    ),
    "game_events": (
        "partida_id",
        "turno_evento",
        "evento_id",
        "evento",
        "actor",
        "valor",
    ),
    "game_metadata": (
        "partida_id",
        "tema_visual",
        "volumen",
        "resolucion",
        "control",
        "codigo_sesion",
        "ruido_aleatorio",
        "idioma",
    ),
}

CLAVES_LOGICAS: dict[str, list[str]] = {
    "games": ["partida_id"],
    "pacman_states": ["partida_id", "turno"],
    "ghost_states": ["partida_id", "turno", "fantasma"],
    "game_events": ["partida_id", "evento_id"],
    "game_metadata": ["partida_id"],
}

ARCHIVOS_CSV: dict[str, str] = {
    "games": "games.csv",
    "pacman_states": "pacman_states.csv",
    "ghost_states": "ghost_states.csv",
    "game_events": "game_events.csv",
    "game_metadata": "game_metadata.csv",
}


def cargar_fuentes(data_dir: Path) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Any]]:
    """Carga los 5 CSV en UTF-8 y maze_layouts.json verificando existencia y estructura."""
    if not data_dir.exists():
        raise FileNotFoundError(f"No existe el directorio de datos de entrada: {data_dir}")

    tablas: dict[str, pd.DataFrame] = {}
    info_carga: dict[str, Any] = {}

    for nombre, archivo in ARCHIVOS_CSV.items():
        ruta = data_dir / archivo
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró el archivo requerido: {ruta}")

        df = pd.read_csv(ruta, encoding="utf-8")
        esperadas = COLUMNAS_ESPERADAS[nombre]
        faltantes = [col for col in esperadas if col not in df.columns]
        adicionales = [col for col in df.columns if col not in esperadas]
        if faltantes:
            raise ValueError(f"{archivo} carece de columnas esperadas: {faltantes}")

        tablas[nombre] = df
        info_carga[nombre] = {
            "archivo": archivo,
            "filas_iniciales": int(df.shape[0]),
            "columnas_iniciales": int(df.shape[1]),
            "columnas": list(df.columns),
            "columnas_adicionales": adicionales,
        }

    ruta_json = data_dir / "maze_layouts.json"
    if not ruta_json.is_file():
        raise FileNotFoundError(f"No se encontró el archivo requerido: {ruta_json}")

    with ruta_json.open("r", encoding="utf-8") as fh:
        maze_data = json.load(fh)

    if "mapas" not in maze_data or not isinstance(maze_data["mapas"], list):
        raise ValueError("maze_layouts.json no contiene la lista 'mapas'.")

    info_carga["maze_layouts"] = {
        "archivo": "maze_layouts.json",
        "version": maze_data.get("version"),
        "coordenadas": maze_data.get("coordenadas"),
        "cantidad_mapas": len(maze_data["mapas"]),
    }
    return tablas, maze_data, info_carga


def _detectar_observaciones_crudas(df: pd.DataFrame) -> dict[str, list[str]]:
    """Detecta señales de suciedad (espacios, mayúsculas o valores mixtos) sin modificar datos."""
    observaciones: dict[str, list[str]] = {}
    for col in df.columns:
        serie = df[col]
        notas: list[str] = []
        if pd.api.types.is_string_dtype(serie) or serie.dtype == object:
            no_nulos = serie.dropna().astype(str)
            con_espacios = int((no_nulos != no_nulos.str.strip()).sum())
            if con_espacios > 0:
                notas.append(f"{con_espacios} valores con espacios iniciales/finales")
            unicos = no_nulos.unique()
            if len(unicos) <= 25:
                variantes_case = len(set(no_nulos.str.strip().str.lower())) < len(set(no_nulos))
                if variantes_case:
                    notas.append("variantes de mayúsculas/minúsculas o espacios")
        if notas:
            observaciones[col] = notas
    return observaciones


def auditar_y_deduplicar_tabla(
    df: pd.DataFrame,
    nombre: str,
    clave_logica: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Audita una tabla y elimina únicamente filas duplicadas exactas."""
    duplicados_exactos = int(df.duplicated(keep="first").sum())
    duplicados_clave_bruto = int(df.duplicated(subset=clave_logica, keep=False).sum())

    df_dedup = df.drop_duplicates(keep="first").copy()
    duplicados_clave_post = int(df_dedup.duplicated(subset=clave_logica, keep=False).sum())

    nulos_por_columna = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    nulos_post_dedup = {col: int(cnt) for col, cnt in df_dedup.isna().sum().items()}
    tipos = {col: str(dtype) for col, dtype in df.dtypes.items()}

    auditoria = {
        "nombre": nombre,
        "clave_logica": clave_logica,
        "filas_iniciales": int(df.shape[0]),
        "columnas": int(df.shape[1]),
        "filas_duplicadas_exactas": duplicados_exactos,
        "filas_post_dedup_exacta": int(df_dedup.shape[0]),
        "filas_en_conflicto_clave_bruto": duplicados_clave_bruto,
        "filas_en_conflicto_clave_post_dedup": duplicados_clave_post,
        "clave_unica_post_dedup": duplicados_clave_post == 0,
        "tipos_datos": tipos,
        "nulos_bruto": nulos_por_columna,
        "nulos_post_dedup": nulos_post_dedup,
        "observaciones_crudas_para_fase2": _detectar_observaciones_crudas(df_dedup),
    }
    return df_dedup, auditoria


def auditar_mapas(maze_data: dict[str, Any]) -> tuple[set[str], dict[str, Any]]:
    """Audita la estructura, dimensiones (15x13) y claves de maze_layouts.json."""
    mapas = maze_data["mapas"]
    detalles: list[dict[str, Any]] = []
    ids_vistos: list[str] = []

    for mapa in mapas:
        mapa_id = str(mapa["mapa_id"])
        ids_vistos.append(mapa_id)
        filas = mapa.get("filas", [])
        ancho = int(mapa.get("ancho", -1))
        alto = int(mapa.get("alto", -1))
        longitudes_filas = sorted({len(fila) for fila in filas})
        celdas_transitables = sum(fila.count(".") for fila in filas)
        dimensiones_validas = (
            ancho == 15 and alto == 13 and len(filas) == 13 and longitudes_filas == [15]
        )
        detalles.append(
            {
                "mapa_id": mapa_id,
                "ancho": ancho,
                "alto": alto,
                "num_filas": len(filas),
                "longitudes_filas": longitudes_filas,
                "dimensiones_validas_15x13": dimensiones_validas,
                "celdas_transitables": celdas_transitables,
                "num_pildoras": len(mapa.get("pildoras", [])),
                "fantasmas_inicio": sorted(mapa.get("inicio_fantasmas", {}).keys()),
            }
        )

    ids_unicos = set(ids_vistos)
    auditoria = {
        "version": maze_data.get("version"),
        "cantidad_mapas": len(mapas),
        "claves_mapa_unicas": len(ids_unicos) == len(ids_vistos),
        "mapa_ids": sorted(ids_unicos),
        "todos_15x13_validos": all(d["dimensiones_validas_15x13"] for d in detalles),
        "detalle_mapas": detalles,
    }
    return ids_unicos, auditoria


def auditar_integridad_referencial(
    tablas: dict[str, pd.DataFrame],
    mapas_ids: set[str],
) -> dict[str, Any]:
    """Verifica correspondencias referenciales y cardinalidades entre tablas deduplicadas."""
    games = tablas["games"]
    pacman = tablas["pacman_states"]
    ghosts = tablas["ghost_states"]
    events = tablas["game_events"]
    metadata = tablas["game_metadata"]

    ids_games = set(games["partida_id"].dropna())
    ids_pacman = set(pacman["partida_id"].dropna())
    ids_ghosts = set(ghosts["partida_id"].dropna())
    ids_events = set(events["partida_id"].dropna())
    ids_meta = set(metadata["partida_id"].dropna())

    claves_pacman = set(zip(pacman["partida_id"], pacman["turno"]))
    claves_ghosts = set(zip(ghosts["partida_id"], ghosts["turno"]))

    ghosts_por_estado = ghosts.groupby(["partida_id", "turno"]).size()
    distribucion_ghosts = {int(k): int(v) for k, v in ghosts_por_estado.value_counts().items()}

    mapas_games = set(games["mapa_id"].dropna().astype(str).str.strip())
    mapas_pacman = set(pacman["mapa_id"].dropna().astype(str).str.strip())

    cruce_mapa = pacman[["partida_id", "mapa_id"]].merge(
        games[["partida_id", "mapa_id"]],
        on="partida_id",
        how="inner",
        suffixes=("_pacman", "_games"),
    )
    inconsistencias_mapa = int((cruce_mapa["mapa_id_pacman"] != cruce_mapa["mapa_id_games"]).sum())

    return {
        "partidas_unicas": {
            "games": len(ids_games),
            "pacman_states": len(ids_pacman),
            "ghost_states": len(ids_ghosts),
            "game_events": len(ids_events),
            "game_metadata": len(ids_meta),
        },
        "huerfanos_partida_id": {
            "pacman_sin_games": len(ids_pacman - ids_games),
            "games_sin_pacman": len(ids_games - ids_pacman),
            "metadata_sin_games": len(ids_meta - ids_games),
            "games_sin_metadata": len(ids_games - ids_meta),
            "ghosts_sin_pacman": len(ids_ghosts - ids_pacman),
            "pacman_sin_ghosts": len(ids_pacman - ids_ghosts),
            "events_sin_games": len(ids_events - ids_games),
            "games_sin_events": len(ids_games - ids_events),
        },
        "estados_partida_turno": {
            "pacman_states_unicos": len(claves_pacman),
            "ghost_states_pares_unicos": len(claves_ghosts),
            "ghosts_sin_estado_pacman": len(claves_ghosts - claves_pacman),
            "estados_pacman_sin_ghosts": len(claves_pacman - claves_ghosts),
            "fantasmas_por_estado_distribucion": distribucion_ghosts,
        },
        "integridad_mapas": {
            "mapas_en_games_fuera_de_json": sorted(mapas_games - mapas_ids),
            "mapas_en_pacman_fuera_de_json": sorted(mapas_pacman - mapas_ids),
            "inconsistencias_mapa_pacman_vs_games": inconsistencias_mapa,
        },
    }


def pivotar_fantasmas(ghost_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Normaliza 'fantasma' y pivota ghost_states a 1 fila por (partida_id, turno)."""
    trabajo = ghost_df.copy()
    valores_crudos = {str(k): int(v) for k, v in trabajo["fantasma"].value_counts(dropna=False).items()}

    trabajo["fantasma_norm"] = (
        trabajo["fantasma"].astype(str).str.strip().str.lower().map(MAPA_FANTASMAS)
    )
    no_mapeados = int(trabajo["fantasma_norm"].isna().sum())
    if no_mapeados > 0:
        invalidos = trabajo.loc[trabajo["fantasma_norm"].isna(), "fantasma"].unique().tolist()
        raise ValueError(f"Se encontraron nombres de fantasma no reconocidos: {invalidos}")

    duplicados_norm = int(
        trabajo.duplicated(subset=["partida_id", "turno", "fantasma_norm"], keep=False).sum()
    )
    if duplicados_norm > 0:
        raise ValueError(
            f"Existen {duplicados_norm} conflictos en (partida_id, turno, fantasma_norm) tras normalizar."
        )

    campos_valor = ["ghost_x", "ghost_y", "direccion_fantasma", "estado_fantasma"]
    pivote = trabajo.pivot(index=["partida_id", "turno"], columns="fantasma_norm", values=campos_valor)

    columnas_ordenadas: list[tuple[str, str]] = [
        (campo, fantasma) for fantasma in ORDEN_FANTASMAS for campo in campos_valor
    ]
    pivote = pivote.reindex(columns=pd.MultiIndex.from_tuples(columnas_ordenadas))
    pivote.columns = [f"{campo}_{fantasma.lower()}" for campo, fantasma in pivote.columns]
    pivote = pivote.reset_index()

    auditoria = {
        "filas_entrada_dedup": int(ghost_df.shape[0]),
        "valores_fantasma_crudos": valores_crudos,
        "valores_fantasma_no_mapeados": no_mapeados,
        "conflictos_clave_normalizada": duplicados_norm,
        "filas_salida_pivotada": int(pivote.shape[0]),
        "columnas_generadas": [c for c in pivote.columns if c not in ("partida_id", "turno")],
        "unicidad_clave_salida": int(pivote.duplicated(subset=["partida_id", "turno"]).sum()) == 0,
    }
    return pivote, auditoria


def agregar_eventos_sin_fuga(
    events_df: pd.DataFrame,
    estados_claves: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Agrega game_events hasta turno_evento <= t sin fuga temporal ni producto cartesiano."""
    ev = events_df.copy()
    ev["evento_norm"] = ev["evento"].astype(str).str.strip().str.lower()
    eventos_desconocidos = sorted(set(ev["evento_norm"].unique()) - set(EVENTOS_ESPERADOS))
    if eventos_desconocidos:
        raise ValueError(f"Tipos de evento no esperados en game_events: {eventos_desconocidos}")

    # Parseo local de 'valor' (ej. '10 pts' -> 10) únicamente para calcular acumulados numéricos.
    valor_limpio = ev["valor"].astype(str).str.replace("pts", "", regex=False).str.strip()
    ev["valor_num"] = pd.to_numeric(valor_limpio, errors="coerce")
    valores_no_parseables = int(ev["valor_num"].isna().sum())
    valores_con_sufijo_pts = int(
        ev["valor"].astype(str).str.contains("pts", case=False, na=False).sum()
    )

    ev["puntos_evento"] = np.where(
        ev["evento_norm"].isin(EVENTOS_PUNTUACION),
        ev["valor_num"].fillna(0.0),
        0.0,
    )

    for tipo in EVENTOS_ESPERADOS:
        ev[f"es_{tipo}"] = (ev["evento_norm"] == tipo).astype("int64")

    por_turno = (
        ev.groupby(["partida_id", "turno_evento"], as_index=False)
        .agg(
            ev_turno_total=("evento_id", "count"),
            ev_turno_comida=("es_comida", "sum"),
            ev_turno_poder=("es_poder", "sum"),
            ev_turno_fantasma_comido=("es_fantasma_comido", "sum"),
            ev_turno_muerte=("es_muerte", "sum"),
            ev_turno_victoria=("es_victoria", "sum"),
            ev_turno_puntos=("puntos_evento", "sum"),
        )
        .sort_values(["partida_id", "turno_evento"], kind="mergesort")
        .reset_index(drop=True)
    )
    por_turno["ev_turno_puntos"] = por_turno["ev_turno_puntos"].astype("int64")

    acum = por_turno.copy()
    mapa_acum = {
        "ev_turno_total": "ev_acum_total",
        "ev_turno_comida": "ev_acum_comida",
        "ev_turno_poder": "ev_acum_poder",
        "ev_turno_fantasma_comido": "ev_acum_fantasma_comido",
        "ev_turno_muerte": "ev_acum_muerte",
        "ev_turno_victoria": "ev_acum_victoria",
        "ev_turno_puntos": "ev_acum_puntos",
    }
    cols_suma = list(mapa_acum.keys())
    acum_vals = acum.groupby("partida_id", sort=False)[cols_suma].cumsum()
    acum_vals = acum_vals.rename(columns=mapa_acum)
    acum_para_asof = pd.concat(
        [acum[["partida_id", "turno_evento"]].rename(columns={"turno_evento": "ev_ultimo_turno_evento"}), acum_vals],
        axis=1,
    )
    acum_para_asof["turno_evento_clave"] = acum["turno_evento"]

    estados_ord = (
        estados_claves[["partida_id", "turno"]]
        .drop_duplicates()
        .sort_values(["turno", "partida_id"], kind="mergesort")
        .reset_index(drop=True)
    )
    acum_ord = acum_para_asof.sort_values(["turno_evento_clave", "partida_id"], kind="mergesort").reset_index(drop=True)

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

    cols_acum = list(mapa_acum.values())
    for col in cols_acum:
        alineado[col] = alineado[col].fillna(0).astype("int64")

    # También anexamos los eventos ocurridos exactamente en la transición que finaliza en turno == t.
    alineado = alineado.merge(
        por_turno,
        left_on=["partida_id", "turno"],
        right_on=["partida_id", "turno_evento"],
        how="left",
        validate="one_to_one",
    ).drop(columns=["turno_evento"])

    cols_exacto = list(mapa_acum.keys())
    for col in cols_exacto:
        alineado[col] = alineado[col].fillna(0).astype("int64")

    # Verificación estricta de ausencia de fuga temporal (turno_evento <= turno).
    con_eventos = alineado["ev_ultimo_turno_evento"].notna()
    fugas = int((alineado.loc[con_eventos, "ev_ultimo_turno_evento"] > alineado.loc[con_eventos, "turno"]).sum())
    if fugas > 0:
        raise AssertionError(f"Fuga temporal detectada en {fugas} filas de eventos.")

    alineado["ev_ultimo_turno_evento"] = alineado["ev_ultimo_turno_evento"].astype("Int64")

    if len(alineado) != len(estados_claves):
        raise AssertionError(
            f"La agregación de eventos alteró el número de estados: {len(alineado)} vs {len(estados_claves)}"
        )

    max_turno_estado = estados_claves.groupby("partida_id")["turno"].max().rename("max_turno_estado")
    ev_post_estado = ev.merge(max_turno_estado, on="partida_id", how="left")
    eventos_posteriores_ultimo_estado = int((ev_post_estado["turno_evento"] > ev_post_estado["max_turno_estado"]).sum())

    auditoria = {
        "eventos_dedup": int(ev.shape[0]),
        "turnos_evento_distintos_partida": int(por_turno.shape[0]),
        "valores_con_sufijo_pts_parseados_localmente": valores_con_sufijo_pts,
        "valores_no_parseables": valores_no_parseables,
        "eventos_en_turnos_posteriores_al_ultimo_estado": eventos_posteriores_ultimo_estado,
        "fugas_temporales_detectadas": fugas,
        "estados_t0_con_acum_cero": bool((alineado.loc[alineado["turno"] == 0, "ev_acum_total"] == 0).all()),
        "columnas_agregadas": [c for c in alineado.columns if c not in ("partida_id", "turno")],
    }
    return alineado, auditoria


def integrar_fuentes(
    tablas_dedup: dict[str, pd.DataFrame],
    fantasmas_pivot: pd.DataFrame,
    eventos_agg: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Integra las tablas usando pacman_states como base y validando cardinalidades."""
    pacman = tablas_dedup["pacman_states"]
    games = tablas_dedup["games"]
    metadata = tablas_dedup["game_metadata"]

    estados_base = int(pacman.shape[0])

    # 1) pacman_states + games (many_to_one por partida_id).
    # mapa_id existe en ambas tablas y ya fue validado como 100% consistente; evitamos duplicar columna.
    games_sin_mapa = games.drop(columns=["mapa_id"])
    integrado = pacman.merge(
        games_sin_mapa,
        on="partida_id",
        how="left",
        validate="many_to_one",
        indicator="_m_games",
    )
    sin_match_games = int((integrado["_m_games"] != "both").sum())
    integrado = integrado.drop(columns=["_m_games"])

    # 2) + game_metadata (many_to_one por partida_id).
    integrado = integrado.merge(
        metadata,
        on="partida_id",
        how="left",
        validate="many_to_one",
        indicator="_m_meta",
    )
    sin_match_meta = int((integrado["_m_meta"] != "both").sum())
    integrado = integrado.drop(columns=["_m_meta"])

    # 3) + ghost_states pivotado (one_to_one por partida_id, turno).
    integrado = integrado.merge(
        fantasmas_pivot,
        on=["partida_id", "turno"],
        how="left",
        validate="one_to_one",
        indicator="_m_ghosts",
    )
    sin_match_ghosts = int((integrado["_m_ghosts"] != "both").sum())
    integrado = integrado.drop(columns=["_m_ghosts"])

    # 4) + eventos acumulados hasta t (one_to_one por partida_id, turno).
    integrado = integrado.merge(
        eventos_agg,
        on=["partida_id", "turno"],
        how="left",
        validate="one_to_one",
        indicator="_m_events",
    )
    sin_match_events = int((integrado["_m_events"] != "both").sum())
    integrado = integrado.drop(columns=["_m_events"])

    integrado = integrado.sort_values(["partida_id", "turno"], kind="mergesort").reset_index(drop=True)

    estados_conservados = int(integrado.shape[0])
    estados_descartados = estados_base - estados_conservados

    trazabilidad = {
        "estados_unicos_base": estados_base,
        "estados_conservados": estados_conservados,
        "estados_descartados_post_dedup": estados_descartados,
        "uniones_sin_correspondencia": {
            "pacman_vs_games": sin_match_games,
            "pacman_vs_game_metadata": sin_match_meta,
            "pacman_vs_ghost_states_pivot": sin_match_ghosts,
            "pacman_vs_game_events_agg": sin_match_events,
        },
        "forma_final": {
            "filas": int(integrado.shape[0]),
            "columnas": int(integrado.shape[1]),
        },
        "clave_integrada_unica": int(integrado.duplicated(subset=["partida_id", "turno"]).sum()) == 0,
    }
    return integrado, trazabilidad


def generar_reporte_markdown(resumen: dict[str, Any]) -> str:
    """Construye un reporte legible en Markdown con toda la auditoría e integración."""
    lineas: list[str] = [
        "# Reporte de Fase 1 — Carga, Auditoría e Integración (`GhostPredict`)",
        "",
        "## 1. Resumen ejecutivo de trazabilidad",
        "",
    ]

    traz = resumen["trazabilidad"]
    pac_aud = resumen["auditoria_tablas"]["pacman_states"]
    lineas.extend(
        [
            f"- **Estados iniciales en `pacman_states.csv` (bruto):** {pac_aud['filas_iniciales']:,}",
            f"- **Duplicados exactos eliminados en `pacman_states.csv`:** {pac_aud['filas_duplicadas_exactas']:,}",
            f"- **Estados únicos conservados tras deduplicación:** {traz['estados_conservados']:,}",
            f"- **Estados descartados tras deduplicación:** {traz['estados_descartados_post_dedup']:,}",
            f"- **Forma final del DataFrame integrado:** {traz['forma_final']['filas']:,} filas × {traz['forma_final']['columnas']} columnas",
            f"- **Unicidad de `(partida_id, turno)` en salida:** {'Sí' if traz['clave_integrada_unica'] else 'No'}",
            "",
            "### Uniones sin correspondencia (`left join`)",
            "",
        ]
    )
    for k, v in traz["uniones_sin_correspondencia"].items():
        lineas.append(f"- `{k}`: {v}")

    lineas.extend(["", "## 2. Auditoría por fuente", ""])
    lineas.append(
        "| Fuente | Clave lógica | Filas bruto | Duplicados exactos | Filas post-dedup | Columnas | Conflictos clave post-dedup |"
    )
    lineas.append("|---|---|---:|---:|---:|---:|---:|")
    for nombre, aud in resumen["auditoria_tablas"].items():
        clave = " + ".join(aud["clave_logica"])
        lineas.append(
            f"| `{nombre}` | `{clave}` | {aud['filas_iniciales']:,} | {aud['filas_duplicadas_exactas']:,} | "
            f"{aud['filas_post_dedup_exacta']:,} | {aud['columnas']} | {aud['filas_en_conflicto_clave_post_dedup']:,} |"
        )

    lineas.extend(["", "### Nulos y tipos detectados por fuente (para limpieza en Fase 2)", ""])
    for nombre, aud in resumen["auditoria_tablas"].items():
        nulos = {k: v for k, v in aud["nulos_post_dedup"].items() if v > 0}
        obs = aud["observaciones_crudas_para_fase2"]
        lineas.append(f"#### `{nombre}`")
        lineas.append(f"- **Nulos post-dedup:** {nulos if nulos else 'Ninguno'}")
        lineas.append(f"- **Observaciones de formato/categorías (se preservan para Fase 2):** {obs if obs else 'Ninguna'}")
        lineas.append(f"- **Tipos (`dtypes`):** `{aud['tipos_datos']}`")
        lineas.append("")

    mapas = resumen["auditoria_mapas"]
    lineas.extend(
        [
            "## 3. Auditoría de `maze_layouts.json`",
            "",
            f"- **Versión:** {mapas['version']} | **Cantidad de mapas:** {mapas['cantidad_mapas']} | **IDs:** {', '.join(mapas['mapa_ids'])}",
            f"- **Claves únicas:** {mapas['claves_mapa_unicas']} | **Todos 15×13 válidos:** {mapas['todos_15x13_validos']}",
            "",
            "| mapa_id | Ancho×Alto | Celdas transitables | Píldoras | Fantasmas inicio |",
            "|---|---|---:|---:|---|",
        ]
    )
    for m in mapas["detalle_mapas"]:
        lineas.append(
            f"| `{m['mapa_id']}` | {m['ancho']}×{m['alto']} | {m['celdas_transitables']} | {m['num_pildoras']} | {', '.join(m['fantasmas_inicio'])} |"
        )

    ref = resumen["integridad_referencial"]
    lineas.extend(
        [
            "",
            "## 4. Integridad referencial y cardinalidades",
            "",
            f"- **Partidas únicas por tabla:** {ref['partidas_unicas']}",
            f"- **Huérfanos por `partida_id`:** {ref['huerfanos_partida_id']}",
            f"- **Estados `(partida_id, turno)`:** {ref['estados_partida_turno']}",
            f"- **Integridad de `mapa_id`:** {ref['integridad_mapas']}",
            "",
            "## 5. Pivoteo de `ghost_states` y agregación de `game_events`",
            "",
            f"- **Pivoteo de fantasmas:** {resumen['auditoria_fantasmas']}",
            f"- **Agregación temporal de eventos (`turno_evento <= t`):** {resumen['auditoria_eventos']}",
            "",
        ]
    )
    return "\n".join(lineas)


def imprimir_resumen_consola(resumen: dict[str, Any], ruta_csv: Path, ruta_md: Path) -> None:
    """Imprime en consola los hallazgos clave de auditoría, cardinalidades e integración."""
    print("=" * 78)
    print("GHOSTPREDICT — FASE 1: AUDITORÍA E INTEGRACIÓN COMPLETADAS")
    print("=" * 78)
    for nombre, aud in resumen["auditoria_tablas"].items():
        nulos_activos = {k: v for k, v in aud["nulos_post_dedup"].items() if v > 0}
        print(
            f"[{nombre}] bruto={aud['filas_iniciales']:,}x{aud['columnas']} | "
            f"dup_exactos={aud['filas_duplicadas_exactas']:,} | "
            f"post_dedup={aud['filas_post_dedup_exacta']:,} | "
            f"clave_unica={aud['clave_unica_post_dedup']} | "
            f"nulos_post_dedup={nulos_activos}"
        )

    mapas = resumen["auditoria_mapas"]
    print(
        f"[maze_layouts.json] mapas={mapas['cantidad_mapas']} ({', '.join(mapas['mapa_ids'])}) | "
        f"15x13_validos={mapas['todos_15x13_validos']}"
    )
    ref = resumen["integridad_referencial"]
    print(f"[Referencial] huérfanos_partida_id={ref['huerfanos_partida_id']}")
    print(f"[Referencial] estados_partida_turno={ref['estados_partida_turno']}")
    print(f"[Referencial] integridad_mapas={ref['integridad_mapas']}")

    gh = resumen["auditoria_fantasmas"]
    print(
        f"[Fantasmas pivotados] filas_dedup={gh['filas_entrada_dedup']:,} -> "
        f"filas_pivot={gh['filas_salida_pivotada']:,} | "
        f"no_mapeados={gh['valores_fantasma_no_mapeados']} | "
        f"unicidad={gh['unicidad_clave_salida']}"
    )

    ev = resumen["auditoria_eventos"]
    print(
        f"[Eventos sin fuga] eventos_dedup={ev['eventos_dedup']:,} | "
        f"pts_parseados={ev['valores_con_sufijo_pts_parseados_localmente']} | "
        f"post_ultimo_estado={ev['eventos_en_turnos_posteriores_al_ultimo_estado']} | "
        f"fugas_temporales={ev['fugas_temporales_detectadas']} | "
        f"t0_cero={ev['estados_t0_con_acum_cero']}"
    )

    traz = resumen["trazabilidad"]
    pac_bruto = resumen["auditoria_tablas"]["pacman_states"]["filas_iniciales"]
    print("-" * 78)
    print(f"Estados iniciales (bruto):         {pac_bruto:,}")
    print(f"Estados conservados (post-dedup):  {traz['estados_conservados']:,}")
    print(f"Estados descartados (post-dedup):  {traz['estados_descartados_post_dedup']:,}")
    print(f"Uniones sin correspondencia:       {traz['uniones_sin_correspondencia']}")
    print(f"Forma final DataFrame integrado:   {traz['forma_final']['filas']:,} x {traz['forma_final']['columnas']}")
    print(f"CSV integrado guardado en:         {ruta_csv}")
    print(f"Reporte Markdown guardado en:      {ruta_md}")
    print("=" * 78)


def ejecutar_fase1(
    data_dir: Path = Path("Proyecto1/GhostPredict_Estudiantes"),
    output_dir: Path = Path("data/procesado"),
    artifacts_dir: Path = Path("artifacts/fase1"),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ejecuta de punta a punta la Fase 1 y persiste los artefactos de salida."""
    tablas_crudas, maze_data, info_carga = cargar_fuentes(data_dir)

    tablas_dedup: dict[str, pd.DataFrame] = {}
    auditoria_tablas: dict[str, Any] = {}
    for nombre, df in tablas_crudas.items():
        df_dedup, aud = auditar_y_deduplicar_tabla(df, nombre, CLAVES_LOGICAS[nombre])
        tablas_dedup[nombre] = df_dedup
        auditoria_tablas[nombre] = aud

    mapas_ids, auditoria_mapas = auditar_mapas(maze_data)
    integridad_ref = auditar_integridad_referencial(tablas_dedup, mapas_ids)

    fantasmas_pivot, auditoria_fantasmas = pivotar_fantasmas(tablas_dedup["ghost_states"])
    eventos_agg, auditoria_eventos = agregar_eventos_sin_fuga(
        tablas_dedup["game_events"],
        tablas_dedup["pacman_states"][["partida_id", "turno"]],
    )

    df_integrado, trazabilidad = integrar_fuentes(tablas_dedup, fantasmas_pivot, eventos_agg)

    resumen: dict[str, Any] = {
        "info_carga": info_carga,
        "auditoria_tablas": auditoria_tablas,
        "auditoria_mapas": auditoria_mapas,
        "integridad_referencial": integridad_ref,
        "auditoria_fantasmas": auditoria_fantasmas,
        "auditoria_eventos": auditoria_eventos,
        "trazabilidad": trazabilidad,
    }
    resumen["trazabilidad"]["estados_iniciales_bruto"] = auditoria_tablas["pacman_states"][
        "filas_iniciales"
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    ruta_csv = output_dir / "ghostpredict_fase1_integrado.csv"
    ruta_json = artifacts_dir / "resumen_auditoria_fase1.json"
    ruta_md = artifacts_dir / "reporte_fase1.md"

    df_integrado.to_csv(ruta_csv, index=False, encoding="utf-8")
    with ruta_json.open("w", encoding="utf-8") as fh:
        json.dump(resumen, fh, ensure_ascii=False, indent=2)
    ruta_md.write_text(generar_reporte_markdown(resumen), encoding="utf-8")

    imprimir_resumen_consola(resumen, ruta_csv, ruta_md)
    return df_integrado, resumen


if __name__ == "__main__":
    ejecutar_fase1()
