"""Pruebas automatizadas de validación e inferencia para GhostPredict (OLC2 - Proyecto 1).

Ejecución directa desde la raíz del repositorio:
    .venv\\Scripts\\python.exe tests\\test_validacion_inferencia.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.fase1_integracion import auditar_mapas
from src.fase2_limpieza_eda import cargar_laberintos
from src.fase3_features_seleccion import construir_features, precomputar_geometria_mapas
from src.inferencia_ghostpredict import cargar_artefacto_modelo, predecir_estado

RUTA_MAZE = ROOT_DIR / "Proyecto1" / "GhostPredict_Estudiantes" / "maze_layouts.json"
RUTA_MODELO = ROOT_DIR / "artifacts" / "modelo" / "modelo_ghostpredict.joblib"
RUTA_PARTICIONES = ROOT_DIR / "artifacts" / "fase2" / "particiones_partida_id.json"
RUTA_TRAIN = ROOT_DIR / "data" / "procesado" / "train.csv"
RUTA_VAL = ROOT_DIR / "data" / "procesado" / "val.csv"
RUTA_TEST = ROOT_DIR / "data" / "procesado" / "test.csv"

CAMPOS_OBSERVABLES_INFERENCIA: tuple[str, ...] = (
    "mapa_id",
    "turno",
    "pacman_x",
    "pacman_y",
    "direccion",
    "vidas",
    "puntuacion",
    "comida_restante",
    "pildoras_restantes",
    "tiempo_poder",
    "poder_activo",
    "dist_comida",
    "dist_pildora",
    "estrategia",
    "prob_mov_fantasma",
    "agresividad",
    "ghost_x_blinky",
    "ghost_y_blinky",
    "direccion_fantasma_blinky",
    "estado_fantasma_blinky",
    "ghost_x_pinky",
    "ghost_y_pinky",
    "direccion_fantasma_pinky",
    "estado_fantasma_pinky",
    "ghost_x_inky",
    "ghost_y_inky",
    "direccion_fantasma_inky",
    "estado_fantasma_inky",
    "ghost_x_clyde",
    "ghost_y_clyde",
    "direccion_fantasma_clyde",
    "estado_fantasma_clyde",
    "dist_min_registrada",
    "fantasmas_cercanos",
    "ev_acum_total",
    "ev_acum_comida",
    "ev_acum_poder",
    "ev_acum_fantasma_comido",
    "ev_acum_muerte",
    "ev_ultimo_turno_evento",
)


def construir_estado_base_valido() -> dict[str, Any]:
    """Construye un estado válido determinista sobre celdas transitables de M01."""
    return {
        "mapa_id": "M01",
        "turno": 45,
        "pacman_x": 3,
        "pacman_y": 3,
        "direccion": "E",
        "estrategia": "recolector",
        "prob_mov_fantasma": 0.70,
        "agresividad": 0.75,
        "vidas": 3,
        "puntuacion": 180,
        "comida_restante": 66,
        "pildoras_restantes": 4,
        "tiempo_poder": 0,
        "poder_activo": 0,
        "dist_comida": 1,
        "dist_pildora": 2,
        "ghost_x_blinky": 13,
        "ghost_y_blinky": 11,
        "direccion_fantasma_blinky": "O",
        "estado_fantasma_blinky": "normal",
        "ghost_x_pinky": 13,
        "ghost_y_pinky": 1,
        "direccion_fantasma_pinky": "S",
        "estado_fantasma_pinky": "normal",
        "ghost_x_inky": 1,
        "ghost_y_inky": 11,
        "direccion_fantasma_inky": "N",
        "estado_fantasma_inky": "normal",
        "ghost_x_clyde": 7,
        "ghost_y_clyde": 7,
        "direccion_fantasma_clyde": "O",
        "estado_fantasma_clyde": "normal",
    }


def _extraer_estado_valido_de_csv(ruta_csv: Path, artefacto: dict[str, Any]) -> dict[str, Any]:
    """Obtiene la primera fila de val.csv sin nulos en los campos requeridos por inferencia."""
    requeridos = artefacto["campos_estado_crudos_requeridos"]
    df_val = pd.read_csv(ruta_csv, encoding="utf-8", low_memory=False)
    mask_completo = df_val[requeridos].notna().all(axis=1)
    fila = df_val.loc[mask_completo].iloc[0]

    estado: dict[str, Any] = {}
    for col in CAMPOS_OBSERVABLES_INFERENCIA:
        if col in fila.index:
            val = fila[col]
            if pd.isna(val):
                estado[col] = None
            elif hasattr(val, "item"):
                estado[col] = val.item()
            else:
                estado[col] = val
    return estado


class TestValidacionEInferenciaGhostPredict(unittest.TestCase):
    """Suite de pruebas de validación, geometría, particiones e inferencia de GhostPredict."""

    artefacto: dict[str, Any]
    maze_data: dict[str, Any]
    geometria: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        with RUTA_MAZE.open("r", encoding="utf-8") as fh:
            cls.maze_data = json.load(fh)
        cls.geometria = precomputar_geometria_mapas(RUTA_MAZE)
        cls.artefacto = cargar_artefacto_modelo(RUTA_MODELO)

    def test_01_integridad_maze_y_artefacto_persistido(self) -> None:
        """1. Verifica carga e integridad de maze_layouts.json y modelo_ghostpredict.joblib."""
        self.assertTrue(RUTA_MAZE.is_file(), f"No existe {RUTA_MAZE}")
        self.assertTrue(RUTA_MODELO.is_file(), f"No existe {RUTA_MODELO}")

        ids_unicos, aud_mapas = auditar_mapas(self.maze_data)
        transitables, comida_ini = cargar_laberintos(RUTA_MAZE)
        esperados = {"M01", "M02", "M03", "M04", "M05"}

        self.assertEqual(ids_unicos, esperados)
        self.assertTrue(aud_mapas["claves_mapa_unicas"])
        self.assertTrue(aud_mapas["todos_15x13_validos"])
        self.assertEqual(set(self.geometria.keys()), esperados)
        self.assertEqual(set(transitables.keys()), esperados)

        for mid in sorted(esperados):
            geo = self.geometria[mid]
            bfs = geo["bfs_matrix"]
            self.assertEqual(geo["ancho"], 15)
            self.assertEqual(geo["alto"], 13)
            self.assertEqual(geo["cell_id_grid"].shape, (13, 15))
            self.assertTrue(geo["conexo"], f"El mapa {mid} debe ser conexo en BFS.")
            self.assertEqual(bfs.shape[0], bfs.shape[1])
            self.assertEqual(bfs.shape[0], len(transitables[mid]))
            self.assertTrue(np.allclose(np.diag(bfs), 0.0))
            self.assertTrue(np.allclose(bfs, bfs.T))
            self.assertGreater(comida_ini[mid], 0)

        art = self.artefacto
        self.assertIn("pipeline", art)
        self.assertTrue(hasattr(art["pipeline"], "predict_proba"))
        self.assertAlmostEqual(float(art["umbral_decision"]), 0.37, places=6)
        self.assertEqual(len(art["columnas_entrada_modelo"]), 51)
        self.assertEqual(set(art["geometria_mapas"].keys()), esperados)
        self.assertEqual(art["modelo_nombre"], "RandomForestClassifier")
        self.assertTrue(bool(art["metadatos"].get("nota_probabilidad")))

    def test_02_calculo_geometrico_manhattan_vs_bfs_en_m01(self) -> None:
        """2. Verifica determinismo geométrico (dist_bfs >= dist_manhattan y bloqueo por '#')."""
        geo_m01 = self.geometria["M01"]
        cgrid = geo_m01["cell_id_grid"]
        bfs_mat = geo_m01["bfs_matrix"]

        # En M01, (2,1) y (2,2) son paredes '#': ir de (1,1) a (3,1) requiere rodear por y=3 (6 pasos vs Manhattan=2)
        self.assertEqual(int(cgrid[1, 2]), -1, "Se esperaba pared '#' en M01 (2, 1).")
        self.assertEqual(int(cgrid[2, 2]), -1, "Se esperaba pared '#' en M01 (2, 2).")
        cid_origen = int(cgrid[1, 1])
        cid_destino = int(cgrid[1, 3])
        self.assertGreaterEqual(cid_origen, 0)
        self.assertGreaterEqual(cid_destino, 0)
        self.assertEqual(float(bfs_mat[cid_origen, cid_destino]), 6.0)

        estado_m01 = construir_estado_base_valido()
        estado_m01.update(
            {
                "mapa_id": "M01",
                "pacman_x": 1,
                "pacman_y": 1,
                "ghost_x_blinky": 3,
                "ghost_y_blinky": 1,  # Bloqueado por pared (2,1) y (2,2) -> Manhattan=2, BFS=6
                "ghost_x_pinky": 1,
                "ghost_y_pinky": 3,   # Corredor directo vertical -> Manhattan=2, BFS=2
                "dist_min_registrada": 2,
                "fantasmas_cercanos": 1,
                "ev_acum_total": 0,
                "ev_acum_comida": 0,
                "ev_acum_poder": 0,
                "ev_acum_fantasma_comido": 0,
                "ev_acum_muerte": 0,
                "ev_ultimo_turno_evento": np.nan,
            }
        )
        df_fe = construir_features(pd.DataFrame([estado_m01]), self.geometria)

        self.assertEqual(float(df_fe.loc[0, "dist_manhattan_blinky"]), 2.0)
        self.assertEqual(float(df_fe.loc[0, "dist_bfs_blinky"]), 6.0)
        self.assertEqual(float(df_fe.loc[0, "brecha_pared_blinky"]), 4.0)
        self.assertGreater(float(df_fe.loc[0, "dist_bfs_blinky"]), float(df_fe.loc[0, "dist_manhattan_blinky"]))

        self.assertEqual(float(df_fe.loc[0, "dist_manhattan_pinky"]), 2.0)
        self.assertEqual(float(df_fe.loc[0, "dist_bfs_pinky"]), 2.0)
        self.assertEqual(float(df_fe.loc[0, "brecha_pared_pinky"]), 0.0)

        for g in ("blinky", "pinky", "inky", "clyde"):
            self.assertGreaterEqual(
                float(df_fe.loc[0, f"dist_bfs_{g}"]),
                float(df_fe.loc[0, f"dist_manhattan_{g}"]),
            )

        # Verificación exhaustiva sobre todas las celdas transitables de M01: BFS >= Manhattan siempre
        ys, xs = np.where(cgrid >= 0)
        cids = cgrid[ys, xs]
        man_all = np.abs(xs[:, None] - xs[None, :]) + np.abs(ys[:, None] - ys[None, :])
        bfs_all = bfs_mat[np.ix_(cids, cids)]
        self.assertTrue(np.all(bfs_all >= man_all), "En M01 toda distancia BFS debe ser >= Manhattan.")

    def test_03_particiones_disjuntas_por_partida_id(self) -> None:
        """3. Verifica particiones disjuntas por partida_id en JSON y en train/val/test."""
        with RUTA_PARTICIONES.open("r", encoding="utf-8") as fh:
            part_json = json.load(fh)

        self.assertTrue(part_json.get("disjuntos_verificados"))
        ids_json = part_json["partida_ids"]
        j_train = set(ids_json["train"])
        j_val = set(ids_json["val"])
        j_test = set(ids_json["test"])

        self.assertTrue(j_train.isdisjoint(j_val), "Intersección detectada en JSON entre train y val.")
        self.assertTrue(j_train.isdisjoint(j_test), "Intersección detectada en JSON entre train y test.")
        self.assertTrue(j_val.isdisjoint(j_test), "Intersección detectada en JSON entre val y test.")

        csv_train = set(pd.read_csv(RUTA_TRAIN, usecols=["partida_id"])["partida_id"].unique().tolist())
        csv_val = set(pd.read_csv(RUTA_VAL, usecols=["partida_id"])["partida_id"].unique().tolist())
        csv_test = set(pd.read_csv(RUTA_TEST, usecols=["partida_id"])["partida_id"].unique().tolist())

        self.assertTrue(csv_train.isdisjoint(csv_val), "Fuga de partida_id entre train.csv y val.csv.")
        self.assertTrue(csv_train.isdisjoint(csv_test), "Fuga de partida_id entre train.csv y test.csv.")
        self.assertTrue(csv_val.isdisjoint(csv_test), "Fuga de partida_id entre val.csv y test.csv.")

        self.assertEqual(j_train, csv_train)
        self.assertEqual(j_val, csv_val)
        self.assertEqual(j_test, csv_test)

    def test_04_inferencia_valida_con_estado_real_de_val(self) -> None:
        """4. Evalúa un estado válido real de val.csv sin reentrenar."""
        estado_real = _extraer_estado_valido_de_csv(RUTA_VAL, self.artefacto)
        res = predecir_estado(estado_real, artefacto=self.artefacto)

        self.assertIs(res["valido"], True, f"Se esperaba estado válido, errores: {res.get('errores')}")
        self.assertEqual(res["errores"], [])
        self.assertIn(res["clase_predicha"], {0, 1})
        self.assertIsInstance(res["probabilidad_pierde_vida"], float)
        self.assertGreaterEqual(res["probabilidad_pierde_vida"], 0.0)
        self.assertLessEqual(res["probabilidad_pierde_vida"], 1.0)
        self.assertAlmostEqual(float(res["umbral_utilizado"]), 0.37, places=6)
        self.assertIn("advertencia_probabilistica", res)
        self.assertTrue(isinstance(res["advertencia_probabilistica"], str) and len(res["advertencia_probabilistica"]) > 0)

    def test_05_inferencia_valida_fantasmas_compartiendo_celda(self) -> None:
        """5. Acepta dos fantasmas (Blinky y Pinky) compartiendo la misma celda transitable '.'."""
        estado = construir_estado_base_valido()
        # (5, 3) es celda transitable '.' en M01
        estado["ghost_x_blinky"] = 5
        estado["ghost_y_blinky"] = 3
        estado["ghost_x_pinky"] = 5
        estado["ghost_y_pinky"] = 3

        res = predecir_estado(estado, artefacto=self.artefacto)
        self.assertIs(res["valido"], True, f"No debería rechazar fantasmas en misma celda: {res.get('errores')}")
        self.assertEqual(res["errores"], [])
        self.assertIn(res["clase_predicha"], {0, 1})
        self.assertGreaterEqual(res["probabilidad_pierde_vida"], 0.0)
        self.assertLessEqual(res["probabilidad_pierde_vida"], 1.0)
        self.assertAlmostEqual(float(res["umbral_utilizado"]), 0.37, places=6)

    def test_06_rechazo_coordenadas_invalidas(self) -> None:
        """6. Rechaza coordenadas sobre pared '#' o fuera de [0..14, 0..12] antes de predecir."""
        casos = [
            ("pacman_en_pared_0_0", {"pacman_x": 0, "pacman_y": 0}, "pared '#'"),
            ("fantasma_blinky_en_pared_0_0", {"ghost_x_blinky": 0, "ghost_y_blinky": 0}, "pared '#'"),
            ("pacman_fuera_rango_x15", {"pacman_x": 15, "pacman_y": 3}, "fuera del tablero"),
            ("fantasma_pinky_fuera_rango_negativo", {"ghost_x_pinky": 3, "ghost_y_pinky": -1}, "fuera del tablero"),
            ("fantasma_clyde_fuera_rango_y13", {"ghost_x_clyde": 7, "ghost_y_clyde": 13}, "fuera del tablero"),
        ]
        for nombre_caso, cambios, texto_esperado in casos:
            with self.subTest(caso=nombre_caso):
                estado = construir_estado_base_valido()
                estado.update(cambios)
                res = predecir_estado(estado, artefacto=self.artefacto)

                self.assertIs(res["valido"], False)
                self.assertIsNone(res["clase_predicha"])
                self.assertIsNone(res["probabilidad_pierde_vida"])
                self.assertTrue(len(res["errores"]) > 0)
                mensaje_unido = " | ".join(res["errores"]).lower()
                self.assertIn(texto_esperado.lower(), mensaje_unido)

    def test_07_rechazo_incoherencias_dominio_y_rangos(self) -> None:
        """7. Rechaza incoherencias de dominio y rangos inválidos antes de predecir."""
        casos = [
            (
                "tiempo_poder_0_con_poder_activo_1",
                {"tiempo_poder": 0, "poder_activo": 1},
                "poder_activo",
            ),
            (
                "tiempo_poder_0_con_fantasma_vulnerable",
                {"tiempo_poder": 0, "poder_activo": 0, "estado_fantasma_inky": "vulnerable"},
                "vulnerable",
            ),
            (
                "pildoras_0_con_dist_pildora_distinta_menos1",
                {"pildoras_restantes": 0, "dist_pildora": 3},
                "dist_pildora",
            ),
            (
                "prob_mov_fantasma_fuera_de_rango_1_5",
                {"prob_mov_fantasma": 1.5},
                "prob_mov_fantasma",
            ),
        ]
        for nombre_caso, cambios, token_error in casos:
            with self.subTest(caso=nombre_caso):
                estado = construir_estado_base_valido()
                estado.update(cambios)
                res = predecir_estado(estado, artefacto=self.artefacto)

                self.assertIs(res["valido"], False)
                self.assertIsNone(res["clase_predicha"])
                self.assertIsNone(res["probabilidad_pierde_vida"])
                self.assertTrue(len(res["errores"]) > 0)
                mensaje_unido = " | ".join(res["errores"]).lower()
                self.assertIn(token_error.lower(), mensaje_unido)


def main() -> int:
    print("=" * 80)
    print("GHOSTPREDICT — SUITE DE PRUEBAS DE VALIDACIÓN E INFERENCIA")
    print("=" * 80)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestValidacionEInferenciaGhostPredict)
    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    resultado = runner.run(suite)
    print("-" * 80)
    print(
        f"Resumen: ejecutadas={resultado.testsRun} | "
        f"fallos={len(resultado.failures)} | "
        f"errores={len(resultado.errors)} | "
        f"estado={'PASS' if resultado.wasSuccessful() else 'FAIL'}"
    )
    print("=" * 80)
    return 0 if resultado.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
