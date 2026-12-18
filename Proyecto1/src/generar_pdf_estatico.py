"""Genera el reporte PDF estático de evaluación a partir de `artifacts/fase4/`.

Ejecución desde `Proyecto1/`:
    .venv\\Scripts\\python.exe src\\generar_pdf_estatico.py
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any

import pandas as pd

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

F4_DIR: Path = ROOT_DIR / "artifacts" / "fase4"
DEFAULT_OUTPUT_PDF: Path = F4_DIR / "reporte_evaluacion_ghostpredict.pdf"


def _importar_construir_pdf_evaluacion():
    """Importa `construir_pdf_evaluacion` silenciando logs bare-mode de Streamlit solo durante el import."""
    import streamlit.logger as st_logger

    loggers = [logging.getLogger(name) for name in ("streamlit", "streamlit.runtime")]
    niveles_previos = [lg.level for lg in loggers]
    nivel_st_previo = st_logger._global_log_level
    for lg in loggers:
        lg.setLevel(logging.ERROR)
    st_logger.set_log_level(logging.ERROR)
    try:
        from app.app_ghostpredict import construir_pdf_evaluacion
    finally:
        st_logger.set_log_level(nivel_st_previo)
        for lg, nivel in zip(loggers, niveles_previos):
            lg.setLevel(nivel)
    return construir_pdf_evaluacion


def cargar_entradas_fase4(f4_dir: Path = F4_DIR) -> tuple[dict[str, Any], pd.DataFrame]:
    """Carga los artefactos de Fase 4 exactamente como la Vista 4 de la app."""
    ruta_resumen = f4_dir / "resumen_experimentos_fase4.json"
    ruta_tabla = f4_dir / "tabla_4_etapas_3_modelos.csv"

    faltantes = [str(r) for r in (ruta_resumen, ruta_tabla) if not r.is_file()]
    if faltantes:
        raise FileNotFoundError(
            "Faltan archivos de entrada requeridos para generar el PDF de evaluación: "
            + ", ".join(faltantes)
        )

    with ruta_resumen.open("r", encoding="utf-8") as fh:
        res_f4 = json.load(fh)
    df_etapas = pd.read_csv(ruta_tabla, encoding="utf-8", low_memory=False)
    return res_f4, df_etapas


def generar_pdf(
    ruta_salida: Path = DEFAULT_OUTPUT_PDF,
    f4_dir: Path = F4_DIR,
) -> Path:
    """Genera el reporte PDF reutilizando `construir_pdf_evaluacion` y lo guarda en disco."""
    res_f4, df_etapas = cargar_entradas_fase4(f4_dir=f4_dir)
    construir_pdf_evaluacion = _importar_construir_pdf_evaluacion()
    pdf_bytes = construir_pdf_evaluacion(res_f4, df_etapas)

    if not pdf_bytes or not pdf_bytes.startswith(b"%PDF"):
        raise RuntimeError("El contenido generado no corresponde a un documento PDF válido.")

    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ruta_salida.with_suffix(".pdf.tmp")
    tmp_path.write_bytes(pdf_bytes)
    tmp_path.replace(ruta_salida)
    return ruta_salida


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Genera el reporte PDF estático de evaluación (Fase 4).")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PDF,
        help="Ruta de salida del archivo PDF (por defecto artifacts/fase4/reporte_evaluacion_ghostpredict.pdf).",
    )
    parser.add_argument(
        "--f4-dir",
        type=Path,
        default=F4_DIR,
        help="Directorio de artefactos de Fase 4 (por defecto artifacts/fase4).",
    )
    args = parser.parse_args(argv)

    try:
        salida = generar_pdf(ruta_salida=args.output, f4_dir=args.f4_dir)
    except Exception as exc:
        print(f"Error al generar el reporte PDF: {exc}", file=sys.stderr)
        return 1

    print(f"PDF generado correctamente: {salida} ({salida.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
