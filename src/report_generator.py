"""
report_generator.py
===================
Genera reportes automáticos en múltiples formatos a partir de los
DataFrames procesados y las anomalías detectadas.

Formatos soportados:
  - CSV   : Datos crudos y anomalías exportadas como CSV
  - JSON  : Reporte estructurado con metadatos, resumen y anomalías
  - HTML  : Reporte visual con tablas coloreadas por severidad

El HTML se genera con Jinja2 y no requiere dependencias externas pesadas.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Plantilla HTML embebida (Jinja2)
# ---------------------------------------------------------------------------

_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Reporte de Rendimiento - {{ report_date }}</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', Arial, sans-serif; background: #0f172a; color: #e2e8f0; padding: 24px; }
    h1  { font-size: 1.8rem; color: #60a5fa; margin-bottom: 8px; }
    h2  { font-size: 1.2rem; color: #94a3b8; margin: 24px 0 12px; border-bottom: 1px solid #1e3a5f; padding-bottom: 6px; }
    .meta  { font-size: 0.85rem; color: #64748b; margin-bottom: 24px; }
    .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-bottom: 24px; }
    .stat-card { background: #1e293b; border-radius: 8px; padding: 16px; border-left: 4px solid #3b82f6; }
    .stat-card .label  { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }
    .stat-card .value  { font-size: 1.8rem; font-weight: 700; color: #f1f5f9; margin-top: 4px; }
    table  { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-bottom: 24px; }
    th     { background: #1e3a5f; color: #93c5fd; padding: 10px 12px; text-align: left; font-weight: 600; }
    td     { padding: 8px 12px; border-bottom: 1px solid #1e293b; }
    tr:nth-child(even) td { background: #1a2640; }
    tr:hover td { background: #1e3a5f; }
    .sev-crítica   { color: #f87171; font-weight: 700; }
    .sev-moderada  { color: #fb923c; font-weight: 600; }
    .sev-leve      { color: #facc15; }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 9999px; font-size: 0.75rem; font-weight: 700; }
    .badge-red    { background: #7f1d1d; color: #fca5a5; }
    .badge-orange { background: #7c2d12; color: #fdba74; }
    .badge-yellow { background: #713f12; color: #fde047; }
    .badge-blue   { background: #1e3a8a; color: #93c5fd; }
    .section { background: #111827; border-radius: 10px; padding: 20px; margin-bottom: 20px; }
    footer { font-size: 0.75rem; color: #475569; text-align: center; margin-top: 32px; }
  </style>
</head>
<body>
  <h1>&#128200; Monitor de Rendimiento - Reporte Automático</h1>
  <div class="meta">
    Generado: <strong>{{ report_date }}</strong> &nbsp;|&nbsp;
    Rango analizado: <strong>{{ time_range }}</strong> &nbsp;|&nbsp;
    Hosts monitoreados: <strong>{{ host_count }}</strong>
  </div>

  <!-- KPIs -->
  <div class="stats-grid">
    <div class="stat-card"><div class="label">Total Anomalías</div><div class="value">{{ total_anomalies }}</div></div>
    <div class="stat-card"><div class="label">Anomalías Críticas</div><div class="value" style="color:#f87171">{{ critical_count }}</div></div>
    <div class="stat-card"><div class="label">CPU Máx. (%)</div><div class="value">{{ max_cpu }}</div></div>
    <div class="stat-card"><div class="label">RAM Máx. (%)</div><div class="value">{{ max_ram }}</div></div>
    <div class="stat-card"><div class="label">Disco Máx. (%)</div><div class="value">{{ max_disk }}</div></div>
  </div>

  <!-- Top Offenders -->
  {% if top_offenders %}
  <div class="section">
    <h2>&#128680; Top Hosts con Más Anomalías</h2>
    <table>
      <tr><th>#</th><th>Host</th><th>Total Anomalías</th></tr>
      {% for row in top_offenders %}
      <tr>
        <td>{{ loop.index }}</td>
        <td>{{ row.host_name }}</td>
        <td><span class="badge badge-red">{{ row.total_anomalies }}</span></td>
      </tr>
      {% endfor %}
    </table>
  </div>
  {% endif %}

  <!-- Resumen por Host y Métrica -->
  {% if summary_rows %}
  <div class="section">
    <h2>&#128202; Resumen de Anomalías por Host y Métrica</h2>
    <table>
      <tr>
        <th>Host</th><th>Métrica</th><th>Total</th>
        <th>Críticas</th><th>Moderadas</th><th>Leves</th>
        <th>Valor Promedio</th><th>Valor Máx.</th>
        <th>Primera Vez</th><th>Última Vez</th>
      </tr>
      {% for row in summary_rows %}
      <tr>
        <td>{{ row.host_name }}</td>
        <td><code>{{ row.metric }}</code></td>
        <td><strong>{{ row.total_anomalies }}</strong></td>
        <td class="sev-crítica">{{ row.get('crítica', 0) | int }}</td>
        <td class="sev-moderada">{{ row.get('moderada', 0) | int }}</td>
        <td class="sev-leve">{{ row.get('leve', 0) | int }}</td>
        <td>{{ row.avg_value }}</td>
        <td>{{ row.max_value }}</td>
        <td>{{ row.first_seen }}</td>
        <td>{{ row.last_seen }}</td>
      </tr>
      {% endfor %}
    </table>
  </div>
  {% endif %}

  <!-- Detalle de Anomalías -->
  {% if anomaly_rows %}
  <div class="section">
    <h2>&#9888;&#65039; Detalle de Anomalías Detectadas</h2>
    <table>
      <tr>
        <th>Timestamp</th><th>Host</th><th>Métrica</th>
        <th>Valor</th><th>Método</th><th>Umbral</th><th>Severidad</th>
      </tr>
      {% for row in anomaly_rows %}
      <tr>
        <td>{{ row.timestamp }}</td>
        <td>{{ row.host_name }}</td>
        <td><code>{{ row.metric }}</code></td>
        <td><strong>{{ row.value }}</strong></td>
        <td><span class="badge badge-blue">{{ row.method }}</span></td>
        <td>{{ row.threshold_used }}</td>
        <td class="sev-{{ row.severity }}">{{ row.severity }}</td>
      </tr>
      {% endfor %}
    </table>
  </div>
  {% endif %}

  <!-- Resumen estadístico por host -->
  {% if host_summary_rows %}
  <div class="section">
    <h2>&#128187; Métricas Agregadas por Host</h2>
    <table>
      <tr>
        {% for col in host_summary_cols %}<th>{{ col }}</th>{% endfor %}
      </tr>
      {% for row in host_summary_rows %}
      <tr>
        {% for col in host_summary_cols %}<td>{{ row.get(col, '') }}</td>{% endfor %}
      </tr>
      {% endfor %}
    </table>
  </div>
  {% endif %}

  <footer>Generado por Monitor de Rendimiento v1.0.0 &mdash; Prometheus + Pandas</footer>
</body>
</html>
"""


class ReportGenerator:
    """
    Genera reportes (CSV, JSON, HTML) a partir de DataFrames de métricas y anomalías.

    Ejemplo de uso:
    ---------------
    >>> rg = ReportGenerator(output_dir="reports", formats=["csv", "html", "json"])
    >>> rg.generate(
    ...     combined_df=combined,
    ...     anomalies_df=anomalies,
    ...     summary_df=summary,
    ...     top_offenders_df=top,
    ...     host_summary_df=host_stats,
    ...     time_range_str="2026-03-12 09:00 → 10:00",
    ... )
    """

    def __init__(
        self,
        output_dir: str = "reports",
        formats: Optional[List[str]] = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.formats = [f.lower() for f in (formats or ["csv", "html", "json"])]
        logger.info("ReportGenerator → output: %s | formatos: %s", self.output_dir, self.formats)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def generate(
        self,
        combined_df: pd.DataFrame,
        anomalies_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        top_offenders_df: pd.DataFrame,
        host_summary_df: pd.DataFrame,
        time_range_str: str = "",
    ) -> Dict[str, str]:
        """
        Genera todos los reportes configurados y retorna un dict con las rutas.

        Retorna
        -------
        Dict: {format: filepath_str}
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        paths: Dict[str, str] = {}

        for fmt in self.formats:
            try:
                if fmt == "csv":
                    paths["csv"] = self._save_csv(combined_df, anomalies_df, timestamp)
                elif fmt == "json":
                    paths["json"] = self._save_json(
                        combined_df, anomalies_df, summary_df,
                        top_offenders_df, host_summary_df,
                        time_range_str, timestamp
                    )
                elif fmt == "html":
                    paths["html"] = self._save_html(
                        anomalies_df, summary_df, top_offenders_df,
                        host_summary_df, time_range_str, timestamp
                    )
                else:
                    logger.warning("Formato desconocido: '%s'", fmt)
            except Exception as exc:
                logger.error("Error generando reporte '%s': %s", fmt, exc, exc_info=True)

        self._print_console_summary(anomalies_df, top_offenders_df)
        return paths

    # ------------------------------------------------------------------
    # Generadores de formato
    # ------------------------------------------------------------------

    def _save_csv(
        self,
        combined_df: pd.DataFrame,
        anomalies_df: pd.DataFrame,
        timestamp: str,
    ) -> str:
        """Exporta datos combinados y anomalías a CSV separados."""
        base = self.output_dir / timestamp
        base.mkdir(parents=True, exist_ok=True)

        metrics_path = base / "metrics.csv"
        anomaly_path = base / "anomalies.csv"

        if not combined_df.empty:
            combined_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
        if not anomalies_df.empty:
            anomalies_df.to_csv(anomaly_path, index=False, encoding="utf-8-sig")

        logger.info("CSV exportado → %s", base)
        return str(base)

    def _save_json(
        self,
        combined_df: pd.DataFrame,
        anomalies_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        top_offenders_df: pd.DataFrame,
        host_summary_df: pd.DataFrame,
        time_range_str: str,
        timestamp: str,
    ) -> str:
        """Exporta un JSON estructurado con metadata, resumen y anomalías."""
        report = {
            "metadata": {
                "generated_at": datetime.now(tz=timezone.utc).isoformat(),
                "time_range": time_range_str,
                "host_count": int(combined_df["host_name"].nunique()) if not combined_df.empty else 0,
                "total_data_points": len(combined_df),
                "total_anomalies": len(anomalies_df),
            },
            "summary": json.loads(summary_df.to_json(orient="records", date_format="iso"))
            if not summary_df.empty else [],
            "top_offenders": json.loads(top_offenders_df.to_json(orient="records"))
            if not top_offenders_df.empty else [],
            "host_statistics": json.loads(host_summary_df.reset_index().to_json(orient="records", date_format="iso"))
            if not host_summary_df.empty else [],
            "anomalies": json.loads(anomalies_df.to_json(orient="records", date_format="iso"))
            if not anomalies_df.empty else [],
        }

        path = self.output_dir / f"report_{timestamp}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, default=str)

        logger.info("JSON exportado → %s", path)
        return str(path)

    def _save_html(
        self,
        anomalies_df: pd.DataFrame,
        summary_df: pd.DataFrame,
        top_offenders_df: pd.DataFrame,
        host_summary_df: pd.DataFrame,
        time_range_str: str,
        timestamp: str,
    ) -> str:
        """Renderiza el template HTML con Jinja2 y lo guarda."""
        try:
            from jinja2 import Environment, BaseLoader
        except ImportError:
            logger.error("Jinja2 no instalado. Ejecute: pip install jinja2")
            return ""

        env = Environment(loader=BaseLoader())  # type: ignore[arg-type]
        template = env.from_string(_HTML_TEMPLATE)

        # Agregar el método .get() a los registros para la plantilla
        def _rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
            return df.to_dict(orient="records") if not df.empty else []

        # Calcular KPIs
        total_anomalies = len(anomalies_df)
        critical_count = int((anomalies_df["severity"] == "crítica").sum()) if not anomalies_df.empty else 0
        max_cpu = max_ram = max_disk = "N/A"
        if not anomalies_df.empty:
            for metric, var_name in [
                ("cpu_usage_percent", "max_cpu"),
                ("memory_usage_percent", "max_ram"),
                ("disk_usage_percent", "max_disk"),
            ]:
                subset = anomalies_df[anomalies_df["metric"] == metric]["value"]
                if not subset.empty:
                    locals()[var_name]  # just reference
                    if var_name == "max_cpu":
                        max_cpu = f"{subset.max():.1f}%"
                    elif var_name == "max_ram":
                        max_ram = f"{subset.max():.1f}%"
                    else:
                        max_disk = f"{subset.max():.1f}%"

        # host_summary puede ser multi-nivel si viene de describe()
        hs_reset = host_summary_df.reset_index() if not host_summary_df.empty else pd.DataFrame()

        rendered = template.render(
            report_date=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            time_range=time_range_str,
            host_count=int(anomalies_df["host_name"].nunique()) if not anomalies_df.empty else 0,
            total_anomalies=total_anomalies,
            critical_count=critical_count,
            max_cpu=max_cpu,
            max_ram=max_ram,
            max_disk=max_disk,
            top_offenders=_rows(top_offenders_df),
            summary_rows=_rows(summary_df),
            anomaly_rows=_rows(anomalies_df.head(500)),  # limitar a 500 filas en HTML
            host_summary_cols=list(hs_reset.columns),
            host_summary_rows=_rows(hs_reset),
        )

        path = self.output_dir / f"report_{timestamp}.html"
        with open(path, "w", encoding="utf-8") as f:
            f.write(rendered)

        logger.info("HTML exportado → %s", path)
        return str(path)

    # ------------------------------------------------------------------
    # Salida a consola / terminal
    # ------------------------------------------------------------------

    @staticmethod
    def _print_console_summary(
        anomalies_df: pd.DataFrame,
        top_offenders_df: pd.DataFrame,
    ) -> None:
        """Imprime un resumen compacto en la terminal con rich si está disponible."""
        try:
            from rich.console import Console
            from rich.table import Table
            from rich import print as rprint

            console = Console()
            console.rule("[bold blue]Resumen de Anomalías Detectadas[/bold blue]")

            if anomalies_df.empty:
                console.print("[green]✓ No se detectaron anomalías.[/green]")
                return

            total = len(anomalies_df)
            critical = int((anomalies_df["severity"] == "crítica").sum())
            moderate = int((anomalies_df["severity"] == "moderada").sum())
            mild = int((anomalies_df["severity"] == "leve").sum())

            console.print(
                f"\n[bold]Total:[/bold] {total} anomalías  "
                f"[red]Críticas: {critical}[/red]  "
                f"[orange1]Moderadas: {moderate}[/orange1]  "
                f"[yellow]Leves: {mild}[/yellow]\n"
            )

            if not top_offenders_df.empty:
                table = Table(title="Top Hosts con Más Anomalías", border_style="blue")
                table.add_column("#", style="dim")
                table.add_column("Host", style="cyan", no_wrap=True)
                table.add_column("Anomalías", justify="right", style="red")

                for i, row in top_offenders_df.iterrows():
                    table.add_row(
                        str(i + 1),
                        str(row["host_name"]),
                        str(row["total_anomalies"]),
                    )
                console.print(table)

        except ImportError:
            # Fallback sin rich
            print("\n" + "=" * 60)
            print("RESUMEN DE ANOMALÍAS DETECTADAS")
            print("=" * 60)
            if anomalies_df.empty:
                print("✓ No se detectaron anomalías.")
                return
            print(f"Total: {len(anomalies_df)}")
            sev = anomalies_df["severity"].value_counts()
            for s, c in sev.items():
                print(f"  {s}: {c}")
            if not top_offenders_df.empty:
                print("\nTop Hosts:")
                print(top_offenders_df.to_string(index=False))
            print("=" * 60)
