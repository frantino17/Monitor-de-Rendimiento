"""
anomaly_detector.py
===================
Detecta anomalías en series temporales de métricas usando tres métodos:

  1. Z-Score            : Desviación estadística del promedio global
  2. Rolling Mean ± σ   : Ventana móvil - detecta cambios repentinos locales
  3. IQR                : Rango intercuartílico - robusto ante distribuciones no normales

Para cada anomalía detectada se registra:
  - host_name, instance, timestamp
  - métrica afectada y valor en el momento de la anomalía
  - método de detección
  - severidad (leve / moderada / crítica) basada en cuánto supera el umbral

Adicionalmente verifica umbrales absolutos configurables por el usuario
(ej: CPU > 90%, RAM > 85%) como detección de 'threshold breach'.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Estructuras de datos
# ---------------------------------------------------------------------------

@dataclass
class AnomalyConfig:
    """Parámetros de configuración para todos los métodos de detección."""
    zscore_threshold: float = 3.0
    rolling_window: int = 10
    rolling_sigma: float = 2.5
    iqr_multiplier: float = 1.5
    # Umbrales absolutos por métrica (None = sin límite)
    thresholds: Dict[str, Optional[float]] = field(default_factory=lambda: {
        "cpu_usage_percent": 90.0,
        "memory_usage_percent": 85.0,
        "disk_usage_percent": 90.0,
    })

    @classmethod
    def from_config(cls, cfg: dict) -> "AnomalyConfig":
        """Construye AnomalyConfig desde el dict de configuración YAML."""
        anomaly_cfg = cfg.get("anomaly", {})
        return cls(
            zscore_threshold=anomaly_cfg.get("zscore", {}).get("threshold", 3.0),
            rolling_window=anomaly_cfg.get("rolling", {}).get("window", 10),
            rolling_sigma=anomaly_cfg.get("rolling", {}).get("sigma_multiplier", 2.5),
            iqr_multiplier=anomaly_cfg.get("iqr", {}).get("multiplier", 1.5),
            thresholds=anomaly_cfg.get("thresholds", {
                "cpu_usage_percent": 90.0,
                "memory_usage_percent": 85.0,
                "disk_usage_percent": 90.0,
            }),
        )


def _severity(value: float, mean: float, std: float) -> str:
    """Clasifica la severidad de una anomalía."""
    if std == 0:
        return "crítica"
    ratio = abs(value - mean) / std
    if ratio >= 4.0:
        return "crítica"
    if ratio >= 3.0:
        return "moderada"
    return "leve"


# ---------------------------------------------------------------------------
# Clase principal
# ---------------------------------------------------------------------------

class AnomalyDetector:
    """
    Detecta anomalías en DataFrames de métricas de rendimiento.

    Ejemplo de uso:
    ---------------
    >>> config = AnomalyConfig(zscore_threshold=3.0, rolling_window=10)
    >>> detector = AnomalyDetector(config)
    >>> anomalies_df = detector.detect_all(combined_df)
    >>> print(detector.summary(anomalies_df))
    """

    def __init__(self, config: Optional[AnomalyConfig] = None) -> None:
        self.config = config or AnomalyConfig()
        self._metric_cols: List[str] = []

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def detect_all(
        self,
        df: pd.DataFrame,
        methods: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Ejecuta todos los métodos de detección sobre el DataFrame.

        Parámetros
        ----------
        df      : DataFrame combinado con columnas de métricas
        methods : Subconjunto de métodos a usar. Si None, usa todos.
                  Opciones: ['zscore', 'rolling', 'iqr', 'threshold']

        Retorna
        -------
        DataFrame de anomalías detectadas con columnas:
          timestamp, host_name, instance, metric, value,
          method, threshold_used, severity
        """
        if df.empty:
            logger.warning("detect_all recibió DataFrame vacío.")
            return self._empty_anomaly_df()

        if methods is None:
            methods = ["zscore", "rolling", "iqr", "threshold"]

        self._metric_cols = self._get_metric_columns(df)
        if not self._metric_cols:
            logger.error("No se encontraron columnas métricas en el DataFrame.")
            return self._empty_anomaly_df()

        all_anomalies: List[pd.DataFrame] = []

        dispatcher = {
            "zscore": self.detect_zscore,
            "rolling": self.detect_rolling,
            "iqr": self.detect_iqr,
            "threshold": self.detect_threshold_breach,
        }

        for method in methods:
            if method not in dispatcher:
                logger.warning("Método de detección desconocido: '%s'", method)
                continue
            try:
                result = dispatcher[method](df)
                if not result.empty:
                    all_anomalies.append(result)
                    logger.info(
                        "Método '%s': %d anomalías detectadas", method, len(result)
                    )
            except Exception as exc:
                logger.error("Error en método '%s': %s", method, exc, exc_info=True)

        if not all_anomalies:
            logger.info("No se detectaron anomalías con los métodos: %s", methods)
            return self._empty_anomaly_df()

        combined = pd.concat(all_anomalies, ignore_index=True)

        # Eliminar duplicados exactos (mismo evento detectado por varios métodos)
        combined = combined.drop_duplicates(
            subset=["timestamp", "host_name", "metric", "method"]
        )
        combined = combined.sort_values(["host_name", "timestamp"]).reset_index(drop=True)

        logger.info(
            "Total anomalías únicas detectadas: %d en %d host(s)",
            len(combined),
            combined["host_name"].nunique(),
        )
        return combined

    def detect_zscore(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detección por Z-Score global por host y métrica.

        Un punto se considera anomalía si:
          |z| = |(x - μ) / σ| > zscore_threshold

        Más efectivo para detectar outliers globales respecto al historial.
        """
        records: List[dict] = []
        threshold = self.config.zscore_threshold

        for host, group in df.groupby("host_name"):
            for metric in self._metric_cols:
                series = group[metric].dropna()
                if len(series) < 4:
                    continue

                mean = series.mean()
                std = series.std()

                if std == 0:
                    continue

                z_scores = (series - mean) / std
                anomaly_mask = z_scores.abs() > threshold
                anomaly_indices = series[anomaly_mask].index

                for idx in anomaly_indices:
                    row = df.loc[idx]
                    records.append({
                        "timestamp": row["timestamp"],
                        "host_name": row["host_name"],
                        "instance": row.get("instance", ""),
                        "metric": metric,
                        "value": round(row[metric], 4),
                        "z_score": round(float(z_scores[idx]), 4),
                        "method": "zscore",
                        "threshold_used": threshold,
                        "severity": _severity(row[metric], mean, std),
                    })

        return pd.DataFrame(records) if records else self._empty_anomaly_df()

    def detect_rolling(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detección por Rolling Mean ± (sigma × std) móvil.

        Calcula la media y desviación estándar sobre una ventana temporal
        deslizante. Detecta cambios repentinos y tendencias locales.

        Un punto es anomalía si:
          x > rolling_mean + sigma × rolling_std
          x < rolling_mean - sigma × rolling_std
        """
        records: List[dict] = []
        window = self.config.rolling_window
        sigma = self.config.rolling_sigma

        for host, group in df.groupby("host_name"):
            group_sorted = group.sort_values("timestamp").reset_index()

            for metric in self._metric_cols:
                series = group_sorted[metric]
                if series.dropna().shape[0] < window:
                    continue

                rolling_mean = series.rolling(window=window, min_periods=max(1, window // 2)).mean()
                rolling_std = series.rolling(window=window, min_periods=max(1, window // 2)).std()

                upper = rolling_mean + sigma * rolling_std
                lower = rolling_mean - sigma * rolling_std

                anomaly_mask = (series > upper) | (series < lower)

                for i, is_anomaly in enumerate(anomaly_mask):
                    if is_anomaly and not pd.isna(series.iloc[i]):
                        row = group_sorted.iloc[i]
                        records.append({
                            "timestamp": row["timestamp"],
                            "host_name": row["host_name"],
                            "instance": row.get("instance", ""),
                            "metric": metric,
                            "value": round(float(series.iloc[i]), 4),
                            "rolling_mean": round(float(rolling_mean.iloc[i]), 4),
                            "rolling_std": round(float(rolling_std.iloc[i]) if not pd.isna(rolling_std.iloc[i]) else 0, 4),
                            "method": "rolling",
                            "threshold_used": sigma,
                            "severity": _severity(
                                float(series.iloc[i]),
                                float(rolling_mean.iloc[i]),
                                float(rolling_std.iloc[i]) if not pd.isna(rolling_std.iloc[i]) else 1.0,
                            ),
                        })

        return pd.DataFrame(records) if records else self._empty_anomaly_df()

    def detect_iqr(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detección por Rango Intercuartílico (IQR).

        Robusto ante distribuciones sesgadas y no normales.

        Límites:
          lower_fence = Q1 - multiplier × IQR
          upper_fence = Q3 + multiplier × IQR

        Un punto es anomalía si está fuera de los límites.
        """
        records: List[dict] = []
        multiplier = self.config.iqr_multiplier

        for host, group in df.groupby("host_name"):
            for metric in self._metric_cols:
                series = group[metric].dropna()
                if len(series) < 4:
                    continue

                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1

                if iqr == 0:
                    continue

                lower_fence = q1 - multiplier * iqr
                upper_fence = q3 + multiplier * iqr

                anomaly_mask = (series < lower_fence) | (series > upper_fence)
                anomaly_indices = series[anomaly_mask].index

                for idx in anomaly_indices:
                    row = df.loc[idx]
                    records.append({
                        "timestamp": row["timestamp"],
                        "host_name": row["host_name"],
                        "instance": row.get("instance", ""),
                        "metric": metric,
                        "value": round(row[metric], 4),
                        "iqr": round(iqr, 4),
                        "lower_fence": round(lower_fence, 4),
                        "upper_fence": round(upper_fence, 4),
                        "method": "iqr",
                        "threshold_used": multiplier,
                        "severity": "moderada" if (row[metric] > upper_fence * 1.2 or row[metric] < lower_fence * 0.8) else "leve",
                    })

        return pd.DataFrame(records) if records else self._empty_anomaly_df()

    def detect_threshold_breach(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detección por umbral absoluto configurado por el usuario.

        Marca como anomalía cualquier punto donde la métrica supere
        el umbral definido en AnomalyConfig.thresholds.

        Ejemplo: cpu_usage_percent > 90 → breach crítico
        """
        records: List[dict] = []

        for metric, limit in self.config.thresholds.items():
            if limit is None or metric not in df.columns:
                continue

            breaches = df[df[metric] > limit]

            for _, row in breaches.iterrows():
                pct_over = ((row[metric] - limit) / limit) * 100
                severity = "crítica" if pct_over > 10 else "moderada" if pct_over > 5 else "leve"
                records.append({
                    "timestamp": row["timestamp"],
                    "host_name": row["host_name"],
                    "instance": row.get("instance", ""),
                    "metric": metric,
                    "value": round(row[metric], 4),
                    "method": "threshold",
                    "threshold_used": limit,
                    "pct_over_threshold": round(pct_over, 2),
                    "severity": severity,
                })

        return pd.DataFrame(records) if records else self._empty_anomaly_df()

    def summary(self, anomalies_df: pd.DataFrame) -> pd.DataFrame:
        """
        Genera una tabla resumen de anomalías agrupadas por host y métrica.

        Columnas: host_name, metric, total_anomalies, critical, moderate, mild,
                  first_seen, last_seen
        """
        if anomalies_df.empty:
            return pd.DataFrame()

        def _count_severity(series: pd.Series, level: str) -> int:
            return int((series == level).sum())

        summary = anomalies_df.groupby(["host_name", "metric"]).agg(
            total_anomalies=("value", "count"),
            first_seen=("timestamp", "min"),
            last_seen=("timestamp", "max"),
            avg_value=("value", "mean"),
            max_value=("value", "max"),
        ).reset_index()

        # Contar por severidad
        sev_counts = (
            anomalies_df.groupby(["host_name", "metric", "severity"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        )
        sev_counts.columns.name = None

        for col in ["crítica", "moderada", "leve"]:
            if col not in sev_counts.columns:
                sev_counts[col] = 0

        summary = summary.merge(
            sev_counts[["host_name", "metric", "crítica", "moderada", "leve"]],
            on=["host_name", "metric"],
            how="left",
        )

        summary = summary.sort_values("total_anomalies", ascending=False).reset_index(drop=True)
        return summary.round({"avg_value": 2, "max_value": 2})

    def top_offenders(self, anomalies_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
        """Retorna los N hosts con más anomalías totales detectadas."""
        if anomalies_df.empty:
            return pd.DataFrame()

        return (
            anomalies_df.groupby("host_name")
            .size()
            .reset_index(name="total_anomalies")
            .sort_values("total_anomalies", ascending=False)
            .head(n)
        )

    # ------------------------------------------------------------------
    # Privados
    # ------------------------------------------------------------------

    @staticmethod
    def _get_metric_columns(df: pd.DataFrame) -> List[str]:
        metadata = {"timestamp", "instance", "host_name"}
        return [
            c for c in df.columns
            if c not in metadata and pd.api.types.is_numeric_dtype(df[c])
        ]

    @staticmethod
    def _empty_anomaly_df() -> pd.DataFrame:
        return pd.DataFrame(columns=[
            "timestamp", "host_name", "instance", "metric",
            "value", "method", "threshold_used", "severity",
        ])
