"""Módulo reutilizable de validación e inferencia de GhostPredict.

Carga el artefacto persistido (artifacts/modelo/modelo_ghostpredict.joblib) sin
reentrenar, valida estrictamente el estado de entrada (tipos, rangos, celdas
transitables '.' vs paredes '#' en 15x13, coherencia cruzada), calcula de forma
determinista las variables espaciales (Manhattan + BFS) y de dominio, y ejecuta
la predicción con el pipeline y umbral persistidos.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.fase3_features_seleccion import construir_features

DEFAULT_MODEL_PATH: Path = ROOT_DIR / "artifacts/modelo/modelo_ghostpredict.joblib"
FANTASMAS: tuple[str, ...] = ("blinky", "pinky", "inky", "clyde")
DIRECCIONES_VALIDAS: set[str] = {"N", "S", "O", "E"}
ESTADOS_FANTASMA_VALIDOS: set[str] = {"normal", "vulnerable"}
ESTRATEGIAS_VALIDAS: set[str] = {"aleatorio", "recolector", "evasivo", "hibrido"}


@lru_cache(maxsize=2)
def cargar_artefacto_modelo(ruta_modelo: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Carga una sola vez en memoria el artefacto persistido (.joblib)."""
    ruta = Path(ruta_modelo)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el modelo persistido en: {ruta}")
    return joblib.load(ruta)


def _es_entero(valor: Any) -> bool:
    if valor is None or isinstance(valor, bool):
        return False
    if isinstance(valor, (int, np.integer)):
        return True
    if isinstance(valor, (float, np.floating)):
        return bool(np.isfinite(valor) and float(valor).is_integer())
    try:
        f = float(valor)
        return bool(np.isfinite(f) and f.is_integer())
    except (TypeError, ValueError):
        return False


def _a_float(valor: Any) -> float | None:
    if valor is None or isinstance(valor, bool):
        return None
    try:
        f = float(valor)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def validar_estado_entrada(
    estado: dict[str, Any],
    geometria: dict[str, Any],
) -> tuple[bool, list[str], dict[str, Any]]:
    """Valida campos requeridos, rangos, transitabilidad en el mapa 15x13 y coherencia.

    No genera predicción si el estado es inválido; devuelve (es_valido, errores, normalizado).
    """
    errores: list[str] = []
    norm: dict[str, Any] = dict(estado)

    # 1. Mapa
    mapa_raw = estado.get("mapa_id")
    if mapa_raw is None or str(mapa_raw).strip() == "":
        errores.append("Falta el campo obligatorio 'mapa_id' (esperado M01–M05).")
        return False, errores, norm
    mapa_id = str(mapa_raw).strip().upper()
    if mapa_id not in geometria:
        errores.append(f"'mapa_id' inválido: '{mapa_raw}'. Valores permitidos: {sorted(geometria.keys())}.")
        return False, errores, norm
    norm["mapa_id"] = mapa_id
    geo = geometria[mapa_id]
    ancho, alto = int(geo["ancho"]), int(geo["alto"])
    cell_grid = geo["cell_id_grid"]
    comida_max = int(geo["comida_inicial"])

    # 2. Campos requeridos básicos
    requeridos = [
        "turno",
        "pacman_x",
        "pacman_y",
        "direccion",
        "estrategia",
        "prob_mov_fantasma",
        "agresividad",
        "vidas",
        "puntuacion",
        "comida_restante",
        "pildoras_restantes",
        "tiempo_poder",
    ]
    for g in FANTASMAS:
        requeridos.extend(
            [f"ghost_x_{g}", f"ghost_y_{g}", f"direccion_fantasma_{g}", f"estado_fantasma_{g}"]
        )

    for campo in requeridos:
        val = estado.get(campo)
        if val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == "":
            errores.append(f"El campo requerido '{campo}' está vacío o ausente.")

    if errores:
        return False, errores, norm

    # 3. Validaciones numéricas de rango
    rangos_enteros: list[tuple[str, int, int]] = [
        ("turno", 0, 179),
        ("vidas", 1, 3),
        ("puntuacion", 0, 10000),
        ("comida_restante", 0, comida_max),
        ("pildoras_restantes", 0, 4),
        ("tiempo_poder", 0, 13),
    ]
    for campo, vmin, vmax in rangos_enteros:
        val = estado.get(campo)
        if not _es_entero(val):
            errores.append(f"'{campo}' debe ser un número entero (recibido: {val!r}).")
        else:
            iv = int(float(val))
            if iv < vmin or iv > vmax:
                errores.append(f"'{campo}'={iv} está fuera del rango permitido [{vmin}, {vmax}].")
            norm[campo] = iv

    for campo in ("prob_mov_fantasma", "agresividad"):
        fv = _a_float(estado.get(campo))
        if fv is None:
            errores.append(f"'{campo}' debe ser numérico en [0.0, 1.0] (recibido: {estado.get(campo)!r}).")
        elif fv < 0.0 or fv > 1.0:
            errores.append(f"'{campo}'={fv} está fuera del rango válido de probabilidad [0.0, 1.0].")
        else:
            norm[campo] = fv

    # 4. Categorías
    estrategia = str(estado["estrategia"]).strip().lower()
    if estrategia not in ESTRATEGIAS_VALIDAS:
        errores.append(f"'estrategia' inválida: '{estado['estrategia']}'. Permitidas: {sorted(ESTRATEGIAS_VALIDAS)}.")
    norm["estrategia"] = estrategia

    dir_pac = str(estado["direccion"]).strip().upper()
    if dir_pac not in DIRECCIONES_VALIDAS:
        errores.append(f"'direccion' inválida: '{estado['direccion']}'. Permitidas: N, S, O, E.")
    norm["direccion"] = dir_pac

    # 5. Coordenadas (0..14, 0..12) y transitabilidad ('.' vs '#') para Pac-Man y los 4 fantasmas
    entidades_xy = [("Pac-Man", "pacman_x", "pacman_y")] + [
        (g.capitalize(), f"ghost_x_{g}", f"ghost_y_{g}") for g in FANTASMAS
    ]
    for etiqueta, cx, cy in entidades_xy:
        vx, vy = estado.get(cx), estado.get(cy)
        if not _es_entero(vx) or not _es_entero(vy):
            errores.append(f"Las coordenadas ({cx}, {cy}) de {etiqueta} deben ser enteras.")
            continue
        ix, iy = int(float(vx)), int(float(vy))
        if not (0 <= ix < ancho and 0 <= iy < alto):
            errores.append(f"{etiqueta} en ({ix}, {iy}) está fuera del tablero {ancho}×{alto} (x: 0..{ancho-1}, y: 0..{alto-1}).")
        elif int(cell_grid[iy, ix]) < 0:
            errores.append(f"{etiqueta} en ({ix}, {iy}) cae sobre una pared '#' del mapa {mapa_id}.")
        norm[cx] = ix
        norm[cy] = iy

    for g in FANTASMAS:
        dcol = f"direccion_fantasma_{g}"
        ecol = f"estado_fantasma_{g}"
        dg = str(estado[dcol]).strip().upper()
        eg = str(estado[ecol]).strip().lower()
        if dg not in DIRECCIONES_VALIDAS:
            errores.append(f"'{dcol}' inválida: '{estado[dcol]}'. Permitidas: N, S, O, E.")
        if eg not in ESTADOS_FANTASMA_VALIDOS:
            errores.append(f"'{ecol}' inválido: '{estado[ecol]}'. Permitidos: normal, vulnerable.")
        norm[dcol] = dg
        norm[ecol] = eg

    # 6. Coherencia cruzada
    tp = norm.get("tiempo_poder")
    if isinstance(tp, int):
        pa_raw = estado.get("poder_activo")
        if pa_raw is None or str(pa_raw).strip() == "":
            norm["poder_activo"] = 1 if tp > 0 else 0
        else:
            if not _es_entero(pa_raw) or int(float(pa_raw)) not in (0, 1):
                errores.append(f"'poder_activo' debe ser 0 o 1 (recibido: {pa_raw!r}).")
            else:
                pa = int(float(pa_raw))
                norm["poder_activo"] = pa
                if (tp > 0 and pa != 1) or (tp == 0 and pa != 0):
                    errores.append(
                        f"Incoherencia: 'tiempo_poder'={tp} exige 'poder_activo'={1 if tp > 0 else 0}, pero se recibió {pa}."
                    )

        if tp == 0:
            vulns = [g.capitalize() for g in FANTASMAS if norm.get(f"estado_fantasma_{g}") == "vulnerable"]
            if vulns:
                errores.append(
                    f"Incoherencia: 'tiempo_poder'=0, pero los fantasmas {vulns} figuran como 'vulnerable'."
                )

    pil = norm.get("pildoras_restantes")
    dp_raw = estado.get("dist_pildora")
    if dp_raw is None or str(dp_raw).strip() == "":
        norm["dist_pildora"] = -1 if pil == 0 else 4
    elif not _es_entero(dp_raw):
        errores.append(f"'dist_pildora' debe ser entero >= -1 (recibido: {dp_raw!r}).")
    else:
        dp = int(float(dp_raw))
        norm["dist_pildora"] = dp
        if dp < -1:
            errores.append(f"'dist_pildora'={dp} no puede ser menor que -1.")
        elif isinstance(pil, int) and pil == 0 and dp != -1:
            errores.append(f"Incoherencia: 'pildoras_restantes'=0 requiere 'dist_pildora'=-1 (recibido {dp}).")
        elif isinstance(pil, int) and pil > 0 and dp < 0:
            errores.append(f"Incoherencia: 'pildoras_restantes'={pil} > 0 requiere 'dist_pildora' >= 0 (recibido {dp}).")

    com = norm.get("comida_restante")
    dc_raw = estado.get("dist_comida")
    if dc_raw is None or str(dc_raw).strip() == "":
        norm["dist_comida"] = -1 if com == 0 else 1
    elif not _es_entero(dc_raw):
        errores.append(f"'dist_comida' debe ser entero >= -1 (recibido: {dc_raw!r}).")
    else:
        dc = int(float(dc_raw))
        norm["dist_comida"] = dc
        if dc < -1:
            errores.append(f"'dist_comida'={dc} no puede ser menor que -1.")
        elif isinstance(com, int) and com == 0 and dc != -1:
            errores.append(f"Incoherencia: 'comida_restante'=0 requiere 'dist_comida'=-1 (recibido {dc}).")
        elif isinstance(com, int) and com > 0 and dc < 0:
            errores.append(f"Incoherencia: 'comida_restante'={com} > 0 requiere 'dist_comida' >= 0 (recibido {dc}).")

    if errores:
        return False, errores, norm

    # 7. Completar campos auxiliares observables si no fueron provistos explícitamente
    # Calculados determinísticamente desde la geometría del estado válido en t.
    px, py = norm["pacman_x"], norm["pacman_y"]
    pid_celda = int(cell_grid[py, px])
    bfs_dists = [
        float(geo["bfs_matrix"][pid_celda, int(cell_grid[norm[f"ghost_y_{g}"], norm[f"ghost_x_{g}"]])])
        for g in FANTASMAS
    ]

    if estado.get("dist_min_registrada") is None or str(estado.get("dist_min_registrada")).strip() == "":
        norm["dist_min_registrada"] = int(min(bfs_dists))
    else:
        if not _es_entero(estado["dist_min_registrada"]) or int(float(estado["dist_min_registrada"])) < 0:
            errores.append("'dist_min_registrada' debe ser un entero >= 0.")
        else:
            norm["dist_min_registrada"] = int(float(estado["dist_min_registrada"]))

    if estado.get("fantasmas_cercanos") is None or str(estado.get("fantasmas_cercanos")).strip() == "":
        norm["fantasmas_cercanos"] = int(sum(1 for d in bfs_dists if d <= 4.0))
    else:
        fc = estado["fantasmas_cercanos"]
        if not _es_entero(fc) or not (0 <= int(float(fc)) <= 4):
            errores.append("'fantasmas_cercanos' debe ser un entero en [0, 4].")
        else:
            norm["fantasmas_cercanos"] = int(float(fc))

    # Eventos acumulados hasta t (derivados consistentemente si se omiten en la UI manual)
    ev_comida = estado.get("ev_acum_comida")
    if ev_comida is None or str(ev_comida).strip() == "":
        ev_comida = max(0, comida_max - norm["comida_restante"])
    norm["ev_acum_comida"] = int(float(ev_comida))

    ev_muerte = estado.get("ev_acum_muerte")
    if ev_muerte is None or str(ev_muerte).strip() == "":
        ev_muerte = max(0, 3 - norm["vidas"])
    norm["ev_acum_muerte"] = int(float(ev_muerte))

    ev_poder = estado.get("ev_acum_poder")
    if ev_poder is None or str(ev_poder).strip() == "":
        ev_poder = max(0, 4 - norm["pildoras_restantes"])
    norm["ev_acum_poder"] = int(float(ev_poder))

    ev_fcom = estado.get("ev_acum_fantasma_comido")
    if ev_fcom is None or (isinstance(ev_fcom, float) and np.isnan(ev_fcom)) or str(ev_fcom).strip() == "":
        norm["ev_acum_fantasma_comido"] = 0
    elif not _es_entero(ev_fcom) or int(float(ev_fcom)) < 0:
        errores.append(f"'ev_acum_fantasma_comido' debe ser un entero >= 0 (recibido: {ev_fcom!r}).")
        norm["ev_acum_fantasma_comido"] = 0
    else:
        norm["ev_acum_fantasma_comido"] = int(float(ev_fcom))

    ev_tot = estado.get("ev_acum_total")
    if ev_tot is None or str(ev_tot).strip() == "":
        norm["ev_acum_total"] = norm["ev_acum_comida"] + norm["ev_acum_muerte"] + norm["ev_acum_poder"] + norm["ev_acum_fantasma_comido"]
    else:
        norm["ev_acum_total"] = int(float(ev_tot))

    ult_ev = estado.get("ev_ultimo_turno_evento")
    if ult_ev is None or (isinstance(ult_ev, float) and np.isnan(ult_ev)) or str(ult_ev).strip() == "":
        norm["ev_ultimo_turno_evento"] = np.nan if norm["turno"] == 0 or norm["ev_acum_total"] == 0 else float(norm["turno"])
    elif not _es_entero(ult_ev):
        errores.append(f"'ev_ultimo_turno_evento' debe ser un número entero en [1, {norm['turno']}] (recibido: {ult_ev!r}).")
    else:
        val_u = float(int(float(ult_ev)))
        if val_u > norm["turno"] or val_u < 1:
            errores.append(f"'ev_ultimo_turno_evento'={int(val_u)} no puede superar 'turno'={norm['turno']} ni ser < 1.")
        norm["ev_ultimo_turno_evento"] = val_u

    if norm["turno"] == 0 and norm["ev_acum_total"] > 0 and estado.get("ev_acum_total") is not None:
        errores.append("En turno=0 (estado inicial), 'ev_acum_total' debe ser 0.")

    if errores:
        return False, errores, norm
    return True, [], norm


def predecir_estado(
    estado: dict[str, Any],
    artefacto: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Valida un estado en t, construye sus features deterministas y predice con el modelo persistido."""
    if artefacto is None:
        artefacto = cargar_artefacto_modelo()

    geometria = artefacto["geometria_mapas"]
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

    columnas_modelo = artefacto["columnas_entrada_modelo"]
    X = df_fe[columnas_modelo]
    prob = float(artefacto["pipeline"].predict_proba(X)[0, 1])
    umbral = float(artefacto["umbral_decision"])
    clase = int(prob >= umbral)

    resumen_espacial = {
        "dist_bfs_min_normal": None if pd.isna(df_fe.loc[0, "dist_bfs_min_normal"]) else float(df_fe.loc[0, "dist_bfs_min_normal"]),
        "dist_bfs_min_todos": float(df_fe.loc[0, "dist_bfs_min_todos"]),
        "dist_manhattan_min_todos": float(df_fe.loc[0, "dist_manhattan_min_todos"]),
        "fantasmas_normales_cercanos_4": int(df_fe.loc[0, "fantasmas_normales_cercanos_4"]),
        "fantasmas_normales_cercanos_6": int(df_fe.loc[0, "fantasmas_normales_cercanos_6"]),
        "vecinos_transitables_mapa": int(df_fe.loc[0, "vecinos_transitables_mapa"]),
    }

    return {
        "valido": True,
        "errores": [],
        "clase_predicha": clase,
        "etiqueta_predicha": "Pierde al menos una vida en (t, t+10]" if clase == 1 else "Sobrevive los próximos 10 turnos",
        "probabilidad_pierde_vida": round(prob, 4),
        "umbral_utilizado": umbral,
        "modelo_activo": str(artefacto["modelo_nombre"]),
        "resumen_espacial": resumen_espacial,
        "advertencia_probabilistica": artefacto["metadatos"]["nota_probabilidad"],
    }
