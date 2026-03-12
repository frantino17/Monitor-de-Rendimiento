"""
visualizer.py
=============
Crea visualizaciones de métricas y anomalías usando matplotlib/seaborn.

Gráficos disponibles:
  1. cpu_timeline       : Series temporales de CPU por host
  2. memory_timeline    : Series temporales de RAM por host
  3. disk_timeline      : Series temporales de Disco por host
  4. anomaly_heatmap    : Heatmap de densidad de anomalías (host × hora)
  5. boxplot_comparison : Comparativa de distribuciones por host
  6. method_breakdown   : Barras de anomalías por método de detección
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Colores por severidad
_SEVERITY_COLORS = {
    "crítica": "#ef4444",
    "moderada": "#f97316",
    "leve": "#eab308",
}

_METRIC_LABELS = {
    "cpu_usage_percent": "CPU (%)",
    "memory_usage_percent": "RAM (%)",
    "disk_usage_percent": "Disco (%)",
    "disk_free_bytes": "Disco libre (bytes)",
    "memory_free_bytes": "RAM libre (bytes)",
}


class Visualizer:
    """
    Genera y guarda visualizaciones de rendimiento.

    Ejemplo de uso:
    ---------------
    >>> viz = Visualizer(output_dir="reports/plots", dpi=150)
    >>> viz.plot_metric_timeline(combined_df, metric="cpu_usage_percent")
    >>> viz.plot_anomaly_heatmap(anomalies_df)
    >>> viz.plot_boxplot_comparison(combined_df)
    >>> viz.generate_all(combined_df, anomalies_df, plots=["cpu_timeline", "anomaly_heatmap"])
    """

    def __init__(
        self,
        output_dir: str = "reports/plots",
        dpi: int = 150,
        figsize: tuple = (16, 6),
        style: str = "seaborn-v0_8-darkgrid",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.figsize = figsize
        self._style = style
        logger.info("Visualizer → output: %s | dpi: %d", self.output_dir, dpi)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def generate_all(
        self,
        combined_df: pd.DataFrame,
        anomalies_df: pd.DataFrame,
        plots: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        """
        Genera todos los gráficos configurados y retorna rutas de los archivos.

        Parámetros
        ----------
        plots : Lista de nombres de gráficos a generar. Si None, genera todos.

        Retorna
        -------
        Dict: {plot_name: filepath}
        """
        if plots is None:
            plots = [
                "cpu_timeline", "memory_timeline", "disk_timeline",
                "anomaly_heatmap", "boxplot_comparison", "method_breakdown",
            ]

        paths: Dict[str, str] = {}
        metric_map = {
            "cpu_timeline": "cpu_usage_percent",
            "memory_timeline": "memory_usage_percent",
            "disk_timeline": "disk_usage_percent",
        }

        for plot_name in plots:
            try:
                if plot_name in metric_map:
                    metric = metric_map[plot_name]
                    if metric in combined_df.columns:
                        path = self.plot_metric_timeline(combined_df, metric, anomalies_df)
                        if path:
                            paths[plot_name] = path
                    else:
                        logger.debug("Métrica '%s' no disponible, omitiendo '%s'", metric, plot_name)

                elif plot_name == "anomaly_heatmap":
                    path = self.plot_anomaly_heatmap(anomalies_df)
                    if path:
                        paths[plot_name] = path

                elif plot_name == "boxplot_comparison":
                    path = self.plot_boxplot_comparison(combined_df)
                    if path:
                        paths[plot_name] = path

                elif plot_name == "method_breakdown":
                    path = self.plot_method_breakdown(anomalies_df)
                    if path:
                        paths[plot_name] = path

            except Exception as exc:
                logger.error("Error generando '%s': %s", plot_name, exc, exc_info=True)

        logger.info("Visualizaciones generadas: %d archivos", len(paths))
        return paths

    def plot_metric_timeline(
        self,
        df: pd.DataFrame,
        metric: str,
        anomalies_df: Optional[pd.DataFrame] = None,
        filename: Optional[str] = None,
    ) -> str:
        """
        Grafica la evolución temporal de una métrica para todos los hosts.
        Superpone marcadores de anomalías si se proporciona anomalies_df.

        Retorna la ruta del archivo PNG guardado.
        """
        mpl, plt, sns = self._import_libs()
        if plt is None:
            return ""

        with mpl.style.context(self._safe_style):
            fig, ax = plt.subplots(figsize=self.figsize)
            label = _METRIC_LABELS.get(metric, metric)

            hosts = df["host_name"].unique()
            palette = self._get_color_palette(len(hosts), sns)

            for i, host in enumerate(sorted(hosts)):
                host_data = df[df["host_name"] == host].sort_values("timestamp")
                if host_data[metric].isna().all():
                    continue
                ax.plot(
                    host_data["timestamp"],
                    host_data[metric],
                    label=host,
                    linewidth=1.6,
                    alpha=0.85,
                    color=palette[i] if palette else None,
                )

            # Superponer anomalías como puntos
            if anomalies_df is not None and not anomalies_df.empty:
                metric_anomalies = anomalies_df[anomalies_df["metric"] == metric]
                for severity, color in _SEVERITY_COLORS.items():
                    subset = metric_anomalies[metric_anomalies["severity"] == severity]
                    if not subset.empty:
                        ax.scatter(
                            subset["timestamp"],
                            subset["value"],
                            color=color,
                            s=60,
                            zorder=5,
                            marker="^",
                            label=f"Anomalía {severity}",
                            alpha=0.9,
                        )

            ax.set_title(f"{label} — Series Temporales por Host", fontsize=14, pad=12)
            ax.set_xlabel("Timestamp")
            ax.set_ylabel(label)
            ax.legend(loc="upper left", fontsize=8, ncol=2)
            ax.tick_params(axis="x", rotation=30)
            plt.tight_layout()

            path = self.output_dir / (filename or f"{metric}_timeline.png")
            fig.savefig(path, dpi=self.dpi)
            plt.close(fig)
            logger.info("Timeline guardado: %s", path)
            return str(path)

    def plot_anomaly_heatmap(
        self,
        anomalies_df: pd.DataFrame,
        filename: str = "anomaly_heatmap.png",
    ) -> str:
        """
        Heatmap de anomalías: eje Y = host, eje X = hora del día.
        Intensidad = número de anomalías en esa hora.
        """
        mpl, plt, sns = self._import_libs()
        if plt is None or anomalies_df.empty:
            return ""

        df = anomalies_df.copy()
        df["hour"] = pd.to_datetime(df["timestamp"]).dt.hour

        pivot = (
            df.groupby(["host_name", "hour"])
            .size()
            .unstack(fill_value=0)
        )
        # Asegurar todas las horas (0-23)
        pivot = pivot.reindex(columns=range(24), fill_value=0)

        with mpl.style.context(self._safe_style):
            height = max(4, len(pivot) * 0.6)
            fig, ax = plt.subplots(figsize=(16, height))

            if sns:
                sns.heatmap(
                    pivot,
                    ax=ax,
                    cmap="YlOrRd",
                    annot=True,
                    fmt="d",
                    linewidths=0.3,
                    cbar_kws={"label": "Nº Anomalías"},
                )
            else:
                im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
                plt.colorbar(im, ax=ax, label="Nº Anomalías")
                ax.set_yticks(range(len(pivot.index)))
                ax.set_yticklabels(pivot.index)
                ax.set_xticks(range(24))

            ax.set_title("Heatmap de Anomalías por Host y Hora del Día", fontsize=14, pad=12)
            ax.set_xlabel("Hora del Día")
            ax.set_ylabel("Host")
            plt.tight_layout()

            path = self.output_dir / filename
            fig.savefig(path, dpi=self.dpi)
            plt.close(fig)
            logger.info("Heatmap guardado: %s", path)
            return str(path)

    def plot_boxplot_comparison(
        self,
        df: pd.DataFrame,
        filename: str = "boxplot_comparison.png",
    ) -> str:
        """
        Boxplots comparando distribuciones de CPU, RAM y Disco entre hosts.
        """
        mpl, plt, sns = self._import_libs()
        if plt is None or df.empty:
            return ""

        metrics = [m for m in ["cpu_usage_percent", "memory_usage_percent", "disk_usage_percent"]
                   if m in df.columns]
        if not metrics:
            return ""

        with mpl.style.context(self._safe_style):
            fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 7))
            if len(metrics) == 1:
                axes = [axes]

            for ax, metric in zip(axes, metrics):
                label = _METRIC_LABELS.get(metric, metric)
                if sns:
                    sns.boxplot(
                        data=df,
                        x="host_name",
                        y=metric,
                        hue="host_name",
                        ax=ax,
                        palette="Set2",
                        width=0.6,
                        legend=False,
                    )
                    sns.stripplot(
                        data=df,
                        x="host_name",
                        y=metric,
                        ax=ax,
                        color="white",
                        size=2,
                        alpha=0.3,
                    )
                else:
                    hosts = sorted(df["host_name"].unique())
                    data_by_host = [df[df["host_name"] == h][metric].dropna().values for h in hosts]
                    ax.boxplot(data_by_host, labels=hosts)

                ax.set_title(f"Distribución de {label}", fontsize=12)
                ax.set_xlabel("Host")
                ax.set_ylabel(label)
                ax.tick_params(axis="x", rotation=45)

            plt.suptitle("Comparativa de Métricas por Host", fontsize=14, y=1.02)
            plt.tight_layout()

            path = self.output_dir / filename
            fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
            plt.close(fig)
            logger.info("Boxplot guardado: %s", path)
            return str(path)

    def plot_method_breakdown(
        self,
        anomalies_df: pd.DataFrame,
        filename: str = "method_breakdown.png",
    ) -> str:
        """
        Gráfico de barras apiladas: anomalías por método y severidad.
        """
        mpl, plt, sns = self._import_libs()
        if plt is None or anomalies_df.empty:
            return ""

        pivot = (
            anomalies_df.groupby(["method", "severity"])
            .size()
            .unstack(fill_value=0)
        )

        with mpl.style.context(self._safe_style):
            fig, ax = plt.subplots(figsize=(10, 6))

            colors = [_SEVERITY_COLORS.get(c, "#64748b") for c in pivot.columns]
            pivot.plot(kind="bar", ax=ax, stacked=True, color=colors, edgecolor="none")

            ax.set_title("Anomalías Detectadas por Método y Severidad", fontsize=14, pad=12)
            ax.set_xlabel("Método de Detección")
            ax.set_ylabel("Número de Anomalías")
            ax.legend(title="Severidad", loc="upper right")
            ax.tick_params(axis="x", rotation=0)

            # Anotaciones de total por barra
            for rect in ax.patches:
                height = rect.get_height()
                if height > 0:
                    ax.text(
                        rect.get_x() + rect.get_width() / 2.0,
                        rect.get_y() + height / 2.0,
                        f"{int(height)}",
                        ha="center", va="center",
                        fontsize=9, color="white", fontweight="bold",
                    )

            plt.tight_layout()
            path = self.output_dir / filename
            fig.savefig(path, dpi=self.dpi)
            plt.close(fig)
            logger.info("Method breakdown guardado: %s", path)
            return str(path)

    # ------------------------------------------------------------------
    # Privados
    # ------------------------------------------------------------------

    @staticmethod
    def _import_libs():
        """Importa matplotlib y seaborn de manera lazy (opcional)."""
        try:
            import matplotlib as mpl
            import matplotlib.pyplot as plt
            try:
                import seaborn as sns
            except ImportError:
                sns = None
            return mpl, plt, sns
        except ImportError:
            logger.error("matplotlib no instalado. Ejecute: pip install matplotlib seaborn")
            return None, None, None

    @property
    def _safe_style(self) -> str:
        """Retorna un estilo seguro (fallback si el estilo no existe)."""
        try:
            import matplotlib.pyplot as plt
            if self._style in plt.style.available:
                return self._style
        except Exception:
            pass
        return "default"

    @staticmethod
    def _get_color_palette(n: int, sns) -> Optional[list]:
        """Obtiene una paleta de colores de seaborn o retorna None."""
        if sns is None:
            return None
        try:
            return sns.color_palette("tab10", n_colors=n).as_hex()
        except Exception:
            return None
