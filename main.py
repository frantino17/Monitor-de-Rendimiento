#!/usr/bin/env python3
"""
main.py
=======
Punto de entrada del Monitor de Rendimiento de PCs con Prometheus.

Pipeline completo:
  1. Carga configuración desde config.yaml
  2. Se conecta a Prometheus y valida conexión
  3. Consulta métricas de CPU, RAM y Disco para todos los hosts
  4. Convierte datos a DataFrames de Pandas
  5. Detecta anomalías (Z-Score, Rolling, IQR, Threshold)
  6. Genera reportes (CSV, JSON, HTML)
  7. Genera visualizaciones (opcional)

Uso:
  python main.py                               # Usa config.yaml por defecto
  python main.py --config mi_config.yaml       # Config personalizada
  python main.py --hours 2 --step 30s          # Override de parámetros
  python main.py --no-plots                    # Sin visualizaciones
  python main.py --watch --interval 300        # Modo continuo cada 5 min
"""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# Asegurar que el directorio raíz esté en el path
sys.path.insert(0, str(Path(__file__).parent))

from src.prometheus_client import PrometheusClient, PrometheusError, build_time_range
from src.data_processor import DataProcessor
from src.anomaly_detector import AnomalyDetector, AnomalyConfig
from src.report_generator import ReportGenerator
from src.visualizer import Visualizer

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DEFAULT_CONFIG_PATH = "config.yaml"
BANNER = """
╔══════════════════════════════════════════════════════════════╗
║       Monitor de Rendimiento  —  Prometheus + Pandas         ║
║       Detección de Anomalías en PCs con Windows Exporter     ║
╚══════════════════════════════════════════════════════════════╝
"""


# ---------------------------------------------------------------------------
# Configuración de logging
# ---------------------------------------------------------------------------

def setup_logging(config: Dict[str, Any]) -> None:
    """Configura el sistema de logging desde la configuración YAML."""
    log_cfg = config.get("logging", {})
    level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)
    log_file = log_cfg.get("log_file", "logs/monitor.log")
    max_bytes = log_cfg.get("max_bytes", 10_485_760)
    backup_count = log_cfg.get("backup_count", 5)

    Path(log_file).parent.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(level)

    # Handler para archivo rotativo
    file_handler = logging.handlers.RotatingFileHandler(
        log_file, maxBytes=max_bytes, backupCount=backup_count, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    # Handler para consola
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)


# ---------------------------------------------------------------------------
# Carga de configuración
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> Dict[str, Any]:
    """Carga y valida el archivo de configuración YAML."""
    path = Path(config_path)
    if not path.exists():
        print(f"[ERROR] Archivo de configuración no encontrado: {config_path}")
        sys.exit(1)

    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    required_keys = ["prometheus", "hosts", "query"]
    for key in required_keys:
        if key not in cfg:
            print(f"[ERROR] Clave requerida ausente en config.yaml: '{key}'")
            sys.exit(1)

    if not cfg.get("hosts"):
        print("[ERROR] La lista 'hosts' en config.yaml está vacía.")
        sys.exit(1)

    return cfg


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Aplica overrides de CLI sobre la configuración cargada."""
    if args.hours is not None:
        cfg["query"]["start_offset_hours"] = args.hours
    if args.step is not None:
        cfg["query"]["step"] = args.step
    if args.prometheus_url is not None:
        cfg["prometheus"]["url"] = args.prometheus_url
    if args.no_plots:
        cfg.setdefault("visualization", {})["enabled"] = False
    return cfg


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def run_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ejecuta el pipeline completo de monitoreo y retorna un dict con:
      - combined_df
      - anomalies_df
      - summary_df
      - report_paths
      - plot_paths
    """
    logger = logging.getLogger("pipeline")
    results: Dict[str, Any] = {}

    # ── 1. Validar conexión con Prometheus ─────────────────────────────
    prom_cfg = cfg["prometheus"]
    auth = None
    if "auth" in prom_cfg:
        auth = (prom_cfg["auth"]["username"], prom_cfg["auth"]["password"])

    client = PrometheusClient(
        url=prom_cfg["url"],
        timeout=prom_cfg.get("timeout", 30),
        verify_ssl=prom_cfg.get("verify_ssl", False),
        auth=auth,
    )

    logger.info("Verificando conexión con Prometheus en %s...", prom_cfg["url"])
    if not client.check_health():
        logger.error(
            "No se pudo conectar a Prometheus en %s. "
            "Verifique que Prometheus esté corriendo y la URL sea correcta.",
            prom_cfg["url"]
        )
        # En modo demo, continuar con datos simulados
        logger.warning("Iniciando en modo DEMO con datos simulados...")
        return _run_demo_pipeline(cfg)

    # ── 2. Construir rango temporal ─────────────────────────────────────
    query_cfg = cfg["query"]
    offset_hours = query_cfg.get("start_offset_hours", 1)
    step = query_cfg.get("step", "60s")

    start, end = build_time_range(offset_hours)
    time_range_str = (
        f"{start.strftime('%Y-%m-%d %H:%M')} → {end.strftime('%Y-%m-%d %H:%M')}"
    )
    logger.info("Rango temporal: %s (step=%s)", time_range_str, step)

    # ── 3. Consultar métricas ────────────────────────────────────────────
    hosts = cfg["hosts"]
    all_metrics = client.query_all_metrics(
        hosts=hosts,
        start=start,
        end=end,
        step=step,
        metrics=["cpu_usage_percent", "memory_usage_percent", "disk_usage_percent", "disk_latency_ms"],
    )

    # ── 4. Procesar datos con Pandas ────────────────────────────────────
    processor = DataProcessor(hosts=hosts)
    combined_df = processor.build_combined_dataframe(all_metrics)

    if combined_df.empty:
        logger.error("No se obtuvieron datos de Prometheus. Verifique Windows Exporter.")
        return results

    results["combined_df"] = combined_df
    host_summary_df = processor.get_summary_by_host(combined_df)
    results["host_summary_df"] = host_summary_df

    # ── 5. Detectar anomalías ───────────────────────────────────────────
    anomaly_config = AnomalyConfig.from_config(cfg)
    detector = AnomalyDetector(config=anomaly_config)
    anomalies_df = detector.detect_all(combined_df)
    summary_df = detector.summary(anomalies_df)
    top_offenders_df = detector.top_offenders(
        anomalies_df, n=cfg.get("report", {}).get("top_n", 5)
    )

    results["anomalies_df"] = anomalies_df
    results["summary_df"] = summary_df
    results["top_offenders_df"] = top_offenders_df

    # ── 6. Generar reportes ─────────────────────────────────────────────
    report_cfg = cfg.get("report", {})
    reporter = ReportGenerator(
        output_dir=report_cfg.get("output_dir", "reports"),
        formats=report_cfg.get("formats", ["csv", "html", "json"]),
    )
    report_paths = reporter.generate(
        combined_df=combined_df,
        anomalies_df=anomalies_df,
        summary_df=summary_df,
        top_offenders_df=top_offenders_df,
        host_summary_df=host_summary_df,
        time_range_str=time_range_str,
    )
    results["report_paths"] = report_paths

    logger.info("Reportes generados:")
    for fmt, path in report_paths.items():
        logger.info("  [%s] → %s", fmt.upper(), path)

    # ── 7. Visualizaciones ──────────────────────────────────────────────
    viz_cfg = cfg.get("visualization", {})
    if viz_cfg.get("enabled", True):
        visualizer = Visualizer(
            output_dir=viz_cfg.get("output_dir", "reports/plots"),
            dpi=viz_cfg.get("dpi", 150),
            figsize=tuple(viz_cfg.get("figsize", [16, 6])),
            style=viz_cfg.get("style", "seaborn-v0_8-darkgrid"),
        )
        plot_paths = visualizer.generate_all(
            combined_df=combined_df,
            anomalies_df=anomalies_df,
            plots=viz_cfg.get("plots"),
        )
        results["plot_paths"] = plot_paths
        logger.info("Visualizaciones generadas: %d archivos", len(plot_paths))
    else:
        logger.info("Visualizaciones deshabilitadas.")

    return results


# ---------------------------------------------------------------------------
# Modo Demo (cuando Prometheus no está disponible)
# ---------------------------------------------------------------------------

def _run_demo_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ejecuta el pipeline con datos SIMULADOS para demostración.
    Genera series temporales realistas de CPU, RAM y Disco con anomalías artificiales.
    """
    import numpy as np
    import pandas as pd

    logger = logging.getLogger("demo")
    logger.info("=" * 60)
    logger.info("MODO DEMO — Datos simulados para %d hosts", len(cfg["hosts"]))
    logger.info("=" * 60)

    hosts = cfg["hosts"]
    step_seconds = 60
    n_points = 60  # 1 hora de datos

    rng = np.random.default_rng(seed=42)
    records = []
    now = datetime.now(tz=timezone.utc)

    for host_info in hosts:
        host_name = host_info["name"]
        instance = host_info["instance"]

        # Base "normal" para cada host (variación de host a host)
        cpu_base = rng.uniform(20, 50)
        ram_base = rng.uniform(40, 70)
        disk_base = rng.uniform(50, 75)

        for i in range(n_points):
            ts = pd.Timestamp(now) - pd.Timedelta(seconds=(n_points - i) * step_seconds)
            ts = ts.tz_convert("America/Bogota")

            # Señal normal + ruido
            cpu = float(np.clip(cpu_base + rng.normal(0, 5), 0, 100))
            ram = float(np.clip(ram_base + rng.normal(0, 3), 0, 100))
            disk = float(np.clip(disk_base + rng.normal(0, 1), 0, 100))

            # Inyectar anomalías artificiales ~5% del tiempo
            if rng.random() < 0.05:
                cpu = float(np.clip(cpu + rng.uniform(30, 50), 0, 100))
            if rng.random() < 0.04:
                ram = float(np.clip(ram + rng.uniform(15, 25), 0, 100))
            if rng.random() < 0.02:
                disk = float(np.clip(disk + rng.uniform(10, 20), 0, 100))

            records.append({
                "timestamp": ts,
                "instance": instance,
                "host_name": host_name,
                "cpu_usage_percent": round(cpu, 2),
                "memory_usage_percent": round(ram, 2),
                "disk_usage_percent": round(disk, 2),
            })

    combined_df = pd.DataFrame(records)

    # Limpiar NaT
    combined_df = combined_df.dropna(subset=["timestamp"])
    combined_df = combined_df.sort_values(["host_name", "timestamp"]).reset_index(drop=True)

    logger.info(
        "Datos demo: %d filas × %d columnas, %d hosts",
        len(combined_df), len(combined_df.columns), combined_df["host_name"].nunique()
    )

    # Mostrar muestra de datos
    logger.info("\n%s", combined_df.head(10).to_string())

    # ── Resumen por host ────────────────────────────────────────────────
    processor = DataProcessor(hosts=hosts)
    host_summary_df = processor.get_summary_by_host(combined_df)

    # ── Detección de anomalías ──────────────────────────────────────────
    anomaly_config = AnomalyConfig.from_config(cfg)
    detector = AnomalyDetector(config=anomaly_config)
    anomalies_df = detector.detect_all(combined_df)
    summary_df = detector.summary(anomalies_df)
    top_offenders_df = detector.top_offenders(
        anomalies_df, n=cfg.get("report", {}).get("top_n", 5)
    )

    logger.info("\n--- Resumen de Anomalías ---")
    if not summary_df.empty:
        logger.info("\n%s", summary_df.to_string())
    else:
        logger.info("Sin anomalías detectadas.")

    logger.info("\n--- Top Offenders ---")
    if not top_offenders_df.empty:
        logger.info("\n%s", top_offenders_df.to_string())

    # ── Reportes ────────────────────────────────────────────────────────
    time_range_str = (
        f"{combined_df['timestamp'].min().strftime('%Y-%m-%d %H:%M')} → "
        f"{combined_df['timestamp'].max().strftime('%Y-%m-%d %H:%M')}"
    )
    report_cfg = cfg.get("report", {})
    reporter = ReportGenerator(
        output_dir=report_cfg.get("output_dir", "reports"),
        formats=report_cfg.get("formats", ["csv", "html", "json"]),
    )
    report_paths = reporter.generate(
        combined_df=combined_df,
        anomalies_df=anomalies_df,
        summary_df=summary_df,
        top_offenders_df=top_offenders_df,
        host_summary_df=host_summary_df,
        time_range_str=time_range_str + " [DEMO]",
    )

    # ── Visualizaciones ─────────────────────────────────────────────────
    plot_paths: Dict[str, str] = {}
    viz_cfg = cfg.get("visualization", {})
    if viz_cfg.get("enabled", True):
        visualizer = Visualizer(
            output_dir=viz_cfg.get("output_dir", "reports/plots"),
            dpi=viz_cfg.get("dpi", 150),
            figsize=tuple(viz_cfg.get("figsize", [16, 6])),
            style=viz_cfg.get("style", "seaborn-v0_8-darkgrid"),
        )
        plot_paths = visualizer.generate_all(
            combined_df=combined_df,
            anomalies_df=anomalies_df,
            plots=viz_cfg.get("plots"),
        )

    return {
        "combined_df": combined_df,
        "anomalies_df": anomalies_df,
        "summary_df": summary_df,
        "top_offenders_df": top_offenders_df,
        "host_summary_df": host_summary_df,
        "report_paths": report_paths,
        "plot_paths": plot_paths,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Monitor de Rendimiento de PCs con Prometheus + Pandas",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py
  python main.py --config my_config.yaml --hours 2 --step 30s
  python main.py --prometheus-url http://192.168.1.10:9090
  python main.py --no-plots
  python main.py --watch --interval 300
        """,
    )
    parser.add_argument(
        "--config", "-c",
        default=DEFAULT_CONFIG_PATH,
        help=f"Ruta al archivo de configuración YAML (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        help="Horas hacia atrás a consultar (override de config.yaml)",
    )
    parser.add_argument(
        "--step",
        type=str,
        default=None,
        help="Resolución de los datos, ej: 30s, 1m, 5m (override de config.yaml)",
    )
    parser.add_argument(
        "--prometheus-url",
        type=str,
        default=None,
        help="URL de Prometheus (override de config.yaml)",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Deshabilitar generación de visualizaciones",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Modo continuo: ejecutar el pipeline repetidamente",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=300,
        help="Intervalo en segundos entre ejecuciones en modo --watch (default: 300)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    print(BANNER)
    args = parse_args()

    # Cargar configuración
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)

    # Setup logging
    setup_logging(cfg)
    logger = logging.getLogger("main")
    logger.info("Iniciando Monitor de Rendimiento v1.0.0")
    logger.info("Config: %s | Hosts: %d", args.config, len(cfg["hosts"]))

    if args.watch:
        logger.info("Modo WATCH activado — intervalo: %ds", args.interval)
        iteration = 0
        while True:
            iteration += 1
            logger.info("── Iteración %d ─────────────────────────────────────", iteration)
            try:
                results = run_pipeline(cfg)
                anomalies = results.get("anomalies_df")
                if anomalies is not None:
                    logger.info(
                        "Iteración %d completada. Anomalías: %d",
                        iteration, len(anomalies)
                    )
            except KeyboardInterrupt:
                logger.info("Monitor detenido por el usuario.")
                break
            except Exception as exc:
                logger.error("Error en iteración %d: %s", iteration, exc, exc_info=True)

            logger.info("Próxima ejecución en %ds. (Ctrl+C para detener)", args.interval)
            try:
                time.sleep(args.interval)
            except KeyboardInterrupt:
                logger.info("Monitor detenido por el usuario.")
                break
    else:
        results = run_pipeline(cfg)
        reports = results.get("report_paths", {})
        if reports:
            print("\n✓ Reportes generados:")
            for fmt, path in reports.items():
                print(f"  [{fmt.upper()}] {path}")
        plots = results.get("plot_paths", {})
        if plots:
            print("\n✓ Visualizaciones generadas:")
            for name, path in plots.items():
                print(f"  [{name}] {path}")
        print()


if __name__ == "__main__":
    main()
