"""Pruebas automatizadas de validación e inferencia para GhostPredict (OLC2 - Proyecto 1).

Ejecución directa desde la carpeta Proyecto1/:
    .venv\\Scripts\\python.exe tests\\test_validacion_inferencia.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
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
from src.generar_pdf_estatico import generar_pdf
from src.inferencia_ghostpredict import cargar_artefacto_modelo, predecir_estado

RUTA_MAZE = ROOT_DIR / "GhostPredict_Estudiantes" / "maze_layouts.json"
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

    def test_08_vista_exploracion_sin_excepciones_ni_st_image(self) -> None:
        """8. Verifica con AppTest la vista 2. Exploración sin excepciones ni st.image."""
        from streamlit.testing.v1 import AppTest

        ruta_app = ROOT_DIR / "app" / "app_ghostpredict.py"
        at = AppTest.from_file(str(ruta_app), default_timeout=60)
        at.run()
        at.sidebar.radio[0].set_value("2. Exploración")
        at.run()

        self.assertEqual(list(at.exception), [], f"Excepciones en vista 2: {at.exception}")
        self.assertGreaterEqual(len(at.dataframe), 5)
        self.assertGreaterEqual(len(at.metric), 5)
        self.assertTrue(
            any("Interpretación técnica" in md.value for md in at.markdown),
            "Falta el bloque de interpretación leído desde reporte_eda_train.md.",
        )

        # st.pyplot serializa figuras como elementos Image en at.image; confirmar 6 gráficas (5 tab1 + 1 tab4)
        # y 0 llamadas a st.image / use_container_width en el AST de vista_exploracion.
        self.assertEqual(len(at.image), 6)
        tree = ast.parse(ruta_app.read_text(encoding="utf-8"))
        fn_exploracion = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "vista_exploracion"
        )
        llamadas_st = [
            n.func.attr
            for n in ast.walk(fn_exploracion)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "st"
        ]
        self.assertNotIn("image", llamadas_st)
        self.assertEqual(llamadas_st.count("pyplot"), 6)
        kwargs_exploracion = [
            kw.arg for n in ast.walk(fn_exploracion) if isinstance(n, ast.Call) for kw in n.keywords
        ]
        self.assertNotIn("use_container_width", kwargs_exploracion)

    def test_09_inferencia_con_historial_eventos(self) -> None:
        """9. Verifica campos ev_acum_fantasma_comido y ev_ultimo_turno_evento: válidos, rechazos y equivalencia."""
        # (a) Predicción válida con ambos campos nuevos y prioridad sobre valores asumidos
        estado = construir_estado_base_valido()
        estado["ev_acum_fantasma_comido"] = 2
        estado["ev_ultimo_turno_evento"] = 30  # turno = 45
        res = predecir_estado(estado, artefacto=self.artefacto)
        self.assertIs(res["valido"], True, f"Errores inesperados: {res.get('errores')}")
        self.assertEqual(res["errores"], [])
        self.assertIn(res["clase_predicha"], {0, 1})

        # (b) Rechazo si ev_ultimo_turno_evento > turno, < 1, negativo o no entero, o ev_acum_fantasma_comido inválido
        casos_invalidos = [
            ("ultimo_evento_mayor_que_turno", {"ev_ultimo_turno_evento": 46}, "ev_ultimo_turno_evento"),
            ("ultimo_evento_cero", {"ev_ultimo_turno_evento": 0}, "ev_ultimo_turno_evento"),
            ("ultimo_evento_negativo", {"ev_ultimo_turno_evento": -3}, "ev_ultimo_turno_evento"),
            ("ultimo_evento_no_entero", {"ev_ultimo_turno_evento": 12.5}, "ev_ultimo_turno_evento"),
            ("fantasma_comido_negativo", {"ev_acum_fantasma_comido": -1}, "ev_acum_fantasma_comido"),
            ("fantasma_comido_no_entero", {"ev_acum_fantasma_comido": 1.5}, "ev_acum_fantasma_comido"),
        ]
        for nombre, cambios, token in casos_invalidos:
            with self.subTest(caso=nombre):
                est_bad = construir_estado_base_valido()
                est_bad.update(cambios)
                res_bad = predecir_estado(est_bad, artefacto=self.artefacto)
                self.assertIs(res_bad["valido"], False)
                self.assertIsNone(res_bad["clase_predicha"])
                self.assertIn(token, " | ".join(res_bad["errores"]).lower())

        # (c) Equivalencia exacta con valores por defecto de UI (0 y 0->None) vs campos omitidos en >= 10 filas de val.csv
        df_val = pd.read_csv(RUTA_VAL, encoding="utf-8", low_memory=False)
        req = self.artefacto["campos_estado_crudos_requeridos"]
        sub = df_val.loc[df_val[req].notna().all(axis=1)].head(12)
        self.assertGreaterEqual(len(sub), 10)
        for _, fila in sub.iterrows():
            est_omitido = {
                c: (None if pd.isna(fila[c]) else (fila[c].item() if hasattr(fila[c], "item") else fila[c]))
                for c in req
            }
            est_default_ui = dict(est_omitido)
            est_default_ui["ev_acum_fantasma_comido"] = 0
            est_default_ui["ev_ultimo_turno_evento"] = None

            r_old = predecir_estado(est_omitido, artefacto=self.artefacto)
            r_new = predecir_estado(est_default_ui, artefacto=self.artefacto)
            self.assertIs(r_old["valido"], True)
            self.assertIs(r_new["valido"], True)
            self.assertEqual(r_old["clase_predicha"], r_new["clase_predicha"])
            self.assertEqual(r_old["probabilidad_pierde_vida"], r_new["probabilidad_pierde_vida"])

    def test_10_vista_prediccion_apptest_sin_excepciones(self) -> None:
        """10. Verifica con AppTest la vista 5. Predicción y los nuevos campos opcionales."""
        from streamlit.testing.v1 import AppTest

        ruta_app = ROOT_DIR / "app" / "app_ghostpredict.py"
        at = AppTest.from_file(str(ruta_app), default_timeout=60)
        at.run()
        at.sidebar.radio[0].set_value("5. Predicción")
        at.run()

        self.assertEqual(list(at.exception), [], f"Excepciones en vista 5: {at.exception}")
        etiquetas_num = [ni.label for ni in at.number_input]
        self.assertIn("ev_acum_fantasma_comido", etiquetas_num)
        self.assertIn("ev_ultimo_turno_evento (0 = automático)", etiquetas_num)

        # Verificar interacción con valores explícitos en la vista 5
        ni_turno = next(ni for ni in at.number_input if ni.label == "Turno (0..179)")
        ni_fcom = next(ni for ni in at.number_input if ni.label == "ev_acum_fantasma_comido")
        ni_ult = next(ni for ni in at.number_input if ni.label == "ev_ultimo_turno_evento (0 = automático)")
        ni_turno.set_value(10)
        ni_fcom.set_value(1)
        ni_ult.set_value(5)
        at.run()
        self.assertEqual(list(at.exception), [], f"Excepciones tras editar eventos en vista 5: {at.exception}")

    def test_11_vista_prediccion_grilla_clics(self) -> None:
        """11. Verifica grilla de clics en vista 5: sin excepciones, paredes disabled, sync y predicción idéntica."""
        from streamlit.testing.v1 import AppTest

        ruta_app = ROOT_DIR / "app" / "app_ghostpredict.py"

        # (a) Carga sin excepciones
        at_click = AppTest.from_file(str(ruta_app), default_timeout=60)
        at_click.run()
        at_click.sidebar.radio[0].set_value("5. Predicción")
        at_click.run()
        self.assertEqual(list(at_click.exception), [], f"Excepciones al cargar vista 5: {at_click.exception}")

        # Fijar escenario determinista en M01 antes de probar clics
        btn_riesgo = next(b for b in at_click.button if "Escenario de alto riesgo" in b.label)
        btn_riesgo.click()
        at_click.run()
        self.assertEqual(list(at_click.exception), [])

        # (c) Las celdas pared '#' están deshabilitadas y tienen key única por mapa y celda
        btn_pared = next(b for b in at_click.button if b.key == "grid_M01_0_0")
        self.assertTrue(btn_pared.disabled)
        self.assertEqual(btn_pared.label, "#")

        # (b) Clic en celda transitable (5, 3) para Pac-Man y (7, 3) para Blinky
        btn_walk_pac = next(b for b in at_click.button if b.key == "grid_M01_5_3")
        self.assertFalse(btn_walk_pac.disabled)
        btn_walk_pac.click()
        at_click.run()
        self.assertEqual(list(at_click.exception), [])
        self.assertEqual(next(n.value for n in at_click.number_input if n.key == "pred_pacman_x"), 5)
        self.assertEqual(next(n.value for n in at_click.number_input if n.key == "pred_pacman_y"), 3)
        self.assertIn("P", next(b for b in at_click.button if b.key == "grid_M01_5_3").label)

        radio_ent = next(r for r in at_click.radio if r.key == "pred_entidad_activa")
        radio_ent.set_value("Blinky")
        at_click.run()
        next(b for b in at_click.button if b.key == "grid_M01_7_3").click()
        at_click.run()
        self.assertEqual(list(at_click.exception), [])
        self.assertEqual(next(n.value for n in at_click.number_input if n.key == "pred_ghost_x_blinky"), 7)
        self.assertEqual(next(n.value for n in at_click.number_input if n.key == "pred_ghost_y_blinky"), 3)
        self.assertIn("B", next(b for b in at_click.button if b.key == "grid_M01_7_3").label)

        # (d) Predicción por clic idéntica a ingresar las mismas coordenadas vía number_input
        at_num = AppTest.from_file(str(ruta_app), default_timeout=60)
        at_num.run()
        at_num.sidebar.radio[0].set_value("5. Predicción")
        at_num.run()
        next(b for b in at_num.button if "Escenario de alto riesgo" in b.label).click()
        at_num.run()
        next(n for n in at_num.number_input if n.key == "pred_pacman_x").set_value(5)
        next(n for n in at_num.number_input if n.key == "pred_pacman_y").set_value(3)
        next(n for n in at_num.number_input if n.key == "pred_ghost_x_blinky").set_value(7)
        next(n for n in at_num.number_input if n.key == "pred_ghost_y_blinky").set_value(3)
        at_num.run()
        self.assertEqual(list(at_num.exception), [])

        prob_click = float(next(m.value for m in at_click.metric if m.label == "Probabilidad pierde_vida = 1").rstrip("%"))
        prob_num = float(next(m.value for m in at_num.metric if m.label == "Probabilidad pierde_vida = 1").rstrip("%"))
        clase_click = next(m.value for m in at_click.metric if m.label == "Clase predicha")
        clase_num = next(m.value for m in at_num.metric if m.label == "Clase predicha")
        self.assertEqual(prob_click - prob_num, 0.0)
        self.assertEqual(clase_click, clase_num)
        self.assertIn("B", next(b for b in at_num.button if b.key == "grid_M01_7_3").label)

        # Confirmar ausencia de use_container_width en vista_prediccion y auxiliares
        tree = ast.parse(ruta_app.read_text(encoding="utf-8"))
        for fname in ("vista_prediccion", "_renderizar_grilla_clics"):
            fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fname)
            kwargs_fn = [kw.arg for n in ast.walk(fn) if isinstance(n, ast.Call) for kw in n.keywords]
            self.assertNotIn("use_container_width", kwargs_fn)

    def test_12_generacion_pdf_estatico(self) -> None:
        """12. Genera el reporte PDF estático en ruta temporal y verifica %PDF, tamaño > 0 y sin residuos."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            ruta_pdf = Path(tmp_dir) / "reporte_evaluacion_test.pdf"
            salida = generar_pdf(ruta_salida=ruta_pdf)

            self.assertEqual(salida, ruta_pdf)
            self.assertTrue(ruta_pdf.is_file(), f"No se creó el PDF en {ruta_pdf}")
            self.assertFalse(
                ruta_pdf.with_suffix(".pdf.tmp").exists(),
                "No debe quedar ningún archivo temporal .pdf.tmp tras generar el PDF.",
            )
            contenido = ruta_pdf.read_bytes()
            self.assertGreater(len(contenido), 0)
            self.assertTrue(contenido.startswith(b"%PDF"), "El archivo generado no empieza con cabecera %PDF.")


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
