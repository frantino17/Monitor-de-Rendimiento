"""
data_processor.py
=================
Convierte las respuestas JSON crudas de Prometheus en DataFrames de Pandas
limpios y normalizados, listos para la detección de anomalías.

Responsabilidades:
  1. Parsear el formato de series de Prometheus  → DataFrame tabular
  2. Mapear instancias a nombres de host amigables
  3. Limpiar: tipos, NaN, duplicados, outliers de parseo
  4. Construir un DataFrame multi-métrica unificado (wide o long format)
  5. Exponer estadísticas de resumen por host
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class DataProcessor:
    """
    Transforma datos crudos de Prometheus en DataFrames análizables.

    Ejemplo de uso:
    ---------------
    >>> processor = DataProcessor(hosts_config)
    >>> df = processor.parse_metric_series(raw_series, metric_name="cpu_usage_percent")
    >>> combined = processor.build_combined_dataframe(all_metrics_dict)
    """

    def __init__(self, hosts: List[Dict[str, str]]) -> None:
        """
        Parámetros
        ----------
        hosts : Lista de dicts con {'name': str, 'instance': str}
                Define el mapeo instancia → nombre amigable
        """
        self.hosts = hosts
        # Lookup rápido: "192.168.1.101:9182" → "PC-Contabilidad-01"
        self._instance_to_name: Dict[str, str] = {
            h["instance"]: h["name"] for h in hosts
        }
        logger.info(
            "DataProcessor inicializado con %d host(s) configurados", len(hosts)
        )

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def parse_metric_series(
        self,
        series_list: List[Dict[str, Any]],
        metric_name: str,
    ) -> pd.DataFrame:
        """
        Convierte una lista de series Prometheus al formato DataFrame:

        | timestamp           | instance             | host_name         | cpu_usage_percent |
        |---------------------|----------------------|-------------------|-------------------|
        | 2026-03-12 10:00:00 | 192.168.1.101:9182   | PC-Contabilidad-01 | 34.5             |
        | 2026-03-12 10:01:00 | 192.168.1.101:9182   | PC-Contabilidad-01 | 41.2             |

        Parámetros
        ----------
        series_list : Resultado de PrometheusClient.query_range_metric()
        metric_name : Nombre de la columna de valor (ej: 'cpu_usage_percent')

        Retorna
        -------
        DataFrame con columnas: timestamp, instance, host_name, <metric_name>
        """
        if not series_list:
            logger.warning("parse_metric_series recibió lista vacía para '%s'", metric_name)
            return pd.DataFrame(columns=["timestamp", "instance", "host_name", metric_name])

        frames: List[pd.DataFrame] = []

        for series in series_list:
            instance = series.get("metric", {}).get("instance", "unknown")

            # Extraer lista de [timestamp_unix, "valor_string"]
            raw_values: List[List[Any]] = series.get("values", [])

            if not raw_values:
                logger.debug("Serie vacía para instancia '%s'", instance)
                continue

            df = pd.DataFrame(raw_values, columns=["_ts", metric_name])

            # Convertir timestamp Unix → datetime UTC
            df["timestamp"] = pd.to_datetime(df["_ts"], unit="s", utc=True)
            df["timestamp"] = df["timestamp"].dt.tz_convert("America/Bogota")  # ajustar TZ

            # Convertir valor: Prometheus lo entrega como string (puede ser "NaN")
            df[metric_name] = pd.to_numeric(df[metric_name], errors="coerce")

            # Agregar metadatos
            df["instance"] = instance
            df["host_name"] = self._instance_to_name.get(instance, instance)

            # Mantener sólo columnas relevantes y ordenar
            df = df[["timestamp", "instance", "host_name", metric_name]].copy()
            frames.append(df)

        if not frames:
            logger.warning("No se produjeron datos para la métrica '%s'", metric_name)
            return pd.DataFrame(columns=["timestamp", "instance", "host_name", metric_name])

        result = pd.concat(frames, ignore_index=True)
        result = self._clean_dataframe(result, metric_name)

        logger.info(
            "Métrica '%s': %d filas, %d host(s)",
            metric_name,
            len(result),
            result["host_name"].nunique(),
        )
        return result

    def build_combined_dataframe(
        self,
        all_metrics: Dict[str, List[Dict[str, Any]]],
    ) -> pd.DataFrame:
        """
        Construye un único DataFrame wide-format uniendo todas las métricas
        por (timestamp, instance).

        | timestamp | instance | host_name | cpu_usage_percent | memory_usage_percent | disk_usage_percent |
        |-----------|----------|-----------|-------------------|----------------------|--------------------|

        Parámetros
        ----------
        all_metrics : Dict retornado por PrometheusClient.query_all_metrics()

        Retorna
        -------
        DataFrame combinado
        """
        partial_dfs: Dict[str, pd.DataFrame] = {}

        for metric_name, series_list in all_metrics.items():
            df = self.parse_metric_series(series_list, metric_name)
            if not df.empty:
                partial_dfs[metric_name] = df

        if not partial_dfs:
            logger.error("No hay datos disponibles para construir el DataFrame combinado.")
            return pd.DataFrame()

        # Usar el primer DataFrame como base y hacer merge sucesivos
        base_metric = next(iter(partial_dfs))
        combined = partial_dfs[base_metric].copy()

        for metric_name, df in partial_dfs.items():
            if metric_name == base_metric:
                continue
            combined = pd.merge(
                combined,
                df[["timestamp", "instance", metric_name]],
                on=["timestamp", "instance"],
                how="outer",
            )

        # Ordenar y rellenar metadatos tras outer join
        combined = combined.sort_values(["host_name", "timestamp"]).reset_index(drop=True)
        combined["host_name"] = combined.groupby("instance")["host_name"].transform(
            lambda s: s.ffill().bfill()
        )

        logger.info(
            "DataFrame combinado: %d filas × %d columnas, %d host(s)",
            len(combined),
            len(combined.columns),
            combined["host_name"].nunique(),
        )
        return combined

    def get_summary_by_host(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Genera un DataFrame de resumen estadístico por host.

        Para cada host calcula: media, std, min, max, p95
        de cada métrica numérica disponible.

        Retorna
        -------
        DataFrame con host_name como índice y estadísticas como columnas
        """
        if df.empty:
            return pd.DataFrame()

        numeric_cols = self._get_metric_columns(df)
        if not numeric_cols:
            logger.warning("No se encontraron columnas numéricas para el resumen.")
            return pd.DataFrame()

        summary = (
            df.groupby("host_name")[numeric_cols]
            .agg(["mean", "std", "min", "max", lambda x: x.quantile(0.95)])
        )
        # Renombrar columna de percentil
        summary.columns = [
            f"{col}_{stat}" if stat != "<lambda_0>" else f"{col}_p95"
            for col, stat in summary.columns
        ]
        summary = summary.round(2)

        logger.info("Resumen generado para %d host(s)", len(summary))
        return summary

    def resample_to_frequency(
        self,
        df: pd.DataFrame,
        frequency: str = "5min",
        agg_func: str = "mean",
    ) -> pd.DataFrame:
        """
        Re-muestrea el DataFrame a una frecuencia regular por host.
        Útil cuando los datos de distintos hosts tienen timestamps no alineados.

        Parámetros
        ----------
        frequency : Frecuencia Pandas (ej: '1min', '5min', '15min', '1h')
        agg_func  : Función de agregación ('mean', 'max', 'median')

        Retorna
        -------
        DataFrame re-muestreado
        """
        if df.empty:
            return df

        numeric_cols = self._get_metric_columns(df)
        resampled_parts: List[pd.DataFrame] = []

        for host_name, group in df.groupby("host_name"):
            group = group.set_index("timestamp").sort_index()
            numeric_data = group[numeric_cols].resample(frequency).agg(agg_func)
            numeric_data["host_name"] = host_name
            numeric_data["instance"] = group["instance"].iloc[0]
            resampled_parts.append(numeric_data.reset_index())

        if not resampled_parts:
            return df

        result = pd.concat(resampled_parts, ignore_index=True)
        logger.info(
            "DataFrame re-muestreado a '%s': %d filas", frequency, len(result)
        )
        return result

    def pivot_for_comparison(
        self, df: pd.DataFrame, metric: str, fill_method: str = "ffill"
    ) -> pd.DataFrame:
        """
        Genera una tabla pivote con timestamps como índice y hosts como columnas.
        Ideal para comparar la misma métrica entre hosts.

        Retorna
        -------
        DataFrame pivotado: index=timestamp, columns=host_name, values=<metric>
        """
        if metric not in df.columns:
            raise ValueError(f"Métrica '{metric}' no encontrada en el DataFrame.")

        pivot = df.pivot_table(
            index="timestamp", columns="host_name", values=metric, aggfunc="mean"
        )
        if fill_method:
            pivot = pivot.fillna(method=fill_method)
        return pivot

    # ------------------------------------------------------------------
    # Métodos privados
    # ------------------------------------------------------------------

    def _clean_dataframe(self, df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
        """
        Limpieza estándar de un DataFrame de métrica:
        - Elimina duplicados exactos
        - Elimina filas donde el valor es NaN
        - Clampea valores numéricos al rango [0, 100] para porcentajes
        - Ordena por (host_name, timestamp)
        """
        initial_len = len(df)

        # 1. Eliminar filas completamente duplicadas
        df = df.drop_duplicates()

        # 2. Eliminar filas con valor nulo en la métrica
        df = df.dropna(subset=[metric_col])

        # 3. Para métricas de porcentaje, clampear a [0, 100]
        if "percent" in metric_col or "usage" in metric_col:
            df[metric_col] = df[metric_col].clip(lower=0.0, upper=100.0)

        # 4. Ordenar
        df = df.sort_values(["host_name", "timestamp"]).reset_index(drop=True)

        removed = initial_len - len(df)
        if removed > 0:
            logger.debug(
                "Limpieza de '%s': %d filas eliminadas (%d restantes)",
                metric_col, removed, len(df)
            )
        return df

    @staticmethod
    def _get_metric_columns(df: pd.DataFrame) -> List[str]:
        """Retorna columnas numéricas que no son metadatos."""
        metadata_cols = {"timestamp", "instance", "host_name"}
        return [
            col for col in df.columns
            if col not in metadata_cols and pd.api.types.is_numeric_dtype(df[col])
        ]
