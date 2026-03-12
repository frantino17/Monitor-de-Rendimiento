"""
prometheus_client.py
====================
Cliente HTTP para la API de Prometheus.
Ejecuta queries PromQL (instant y range) y retorna los resultados
como estructuras Python listas para ser procesadas por DataProcessor.

Métricas soportadas para Windows Exporter:
  - CPU:    windows_cpu_time_total
  - RAM:    windows_os_physical_memory_free_bytes / windows_cs_physical_memory_bytes
  - Disco:  windows_logical_disk_free_bytes / windows_logical_disk_size_bytes
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import requests

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Queries PromQL predefinidas para Windows Exporter
# ---------------------------------------------------------------------------

# Porcentaje de uso de CPU (promedio de todos los cores, excluye modo idle)
QUERY_CPU_USAGE = (
    "100 - (avg by (instance) "
    "(rate(windows_cpu_time_total{{mode='idle',instance=~'{instance_filter}'}}[{step}])) * 100)"
)

# Porcentaje de uso de RAM
QUERY_RAM_USAGE = (
    "100 - "
    "((windows_os_physical_memory_free_bytes{{instance=~'{instance_filter}'}} / "
    "windows_cs_physical_memory_bytes{{instance=~'{instance_filter}'}}) * 100)"
)

# Porcentaje de uso del disco C: (disco principal)
QUERY_DISK_USAGE = (
    "100 - "
    "((windows_logical_disk_free_bytes{{volume='C:',instance=~'{instance_filter}'}} / "
    "windows_logical_disk_size_bytes{{volume='C:',instance=~'{instance_filter}'}}) * 100)"
)

# Bytes libres en disco (métrica cruda útil para trending)
QUERY_DISK_FREE_BYTES = (
    "windows_logical_disk_free_bytes{{volume='C:',instance=~'{instance_filter}'}}"
)

# RAM libre en bytes (métrica cruda)
QUERY_RAM_FREE_BYTES = (
    "windows_os_physical_memory_free_bytes{{instance=~'{instance_filter}'}}"
)

# Latencia promedio de disco en milisegundos (lectura + escritura)
# Fuente: windows_physical_disk_read_write_latency_seconds_total
QUERY_DISK_LATENCY_MS = (
    "sum by (instance) "
    "(1000 * rate(windows_physical_disk_read_write_latency_seconds_total[{step}]) "
    "/ (rate(windows_physical_disk_reads_total[{step}]) "
    "+ rate(windows_physical_disk_writes_total[{step}])))"
    " * on(instance) group_left() "
    "(windows_physical_disk_reads_total{{instance=~'{instance_filter}'}} >= 0)"
)

# Versión simplificada sin filtro de instancia embebido (más compatible)
QUERY_DISK_LATENCY_MS_ALL = (
    "sum by (instance) "
    "("
    "  1000 * rate(windows_physical_disk_read_write_latency_seconds_total[{step}])"
    "  / ("
    "    rate(windows_physical_disk_reads_total[{step}])"
    "    + rate(windows_physical_disk_writes_total[{step}])"
    "  )"
    ")"
)

METRIC_QUERIES: Dict[str, str] = {
    "cpu_usage_percent": QUERY_CPU_USAGE,
    "memory_usage_percent": QUERY_RAM_USAGE,
    "disk_usage_percent": QUERY_DISK_USAGE,
    "disk_free_bytes": QUERY_DISK_FREE_BYTES,
    "memory_free_bytes": QUERY_RAM_FREE_BYTES,
    "disk_latency_ms": QUERY_DISK_LATENCY_MS_ALL,
}


class PrometheusError(Exception):
    """Excepción personalizada para errores de comunicación con Prometheus."""


class PrometheusClient:
    """
    Cliente para la API HTTP de Prometheus.

    Ejemplo de uso:
    --------------
    >>> client = PrometheusClient(url="http://localhost:9090", timeout=30)
    >>> raw = client.query_range_metric(
    ...     metric_name="cpu_usage_percent",
    ...     instance_filter="192.168.1.101:9182",
    ...     start=datetime.now() - timedelta(hours=1),
    ...     end=datetime.now(),
    ...     step="60s"
    ... )
    """

    def __init__(
        self,
        url: str,
        timeout: int = 30,
        verify_ssl: bool = False,
        auth: Optional[Tuple[str, str]] = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ) -> None:
        """
        Parámetros
        ----------
        url          : URL base de Prometheus (ej: http://localhost:9090)
        timeout      : Timeout de la request HTTP en segundos
        verify_ssl   : Verificar certificado SSL
        auth         : Tupla (usuario, contraseña) para autenticación básica
        max_retries  : Reintentos ante fallos de red
        retry_delay  : Segundos entre reintentos
        """
        self.base_url = url.rstrip("/")
        self.timeout = timeout
        self.verify_ssl = verify_ssl
        self.auth = auth
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        self._session = requests.Session()
        if auth:
            self._session.auth = auth
        self._session.verify = verify_ssl

        logger.info("PrometheusClient inicializado → %s", self.base_url)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------

    def check_health(self) -> bool:
        """Verifica que Prometheus esté accesible. Retorna True si OK."""
        try:
            resp = self._get("/-/healthy")
            ok = resp.status_code == 200
            logger.info("Prometheus health check: %s", "OK" if ok else "FAIL")
            return ok
        except PrometheusError:
            return False

    def query_instant(self, promql: str, timestamp: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Ejecuta una instant query en Prometheus.

        Parámetros
        ----------
        promql     : Expresión PromQL
        timestamp  : Momento exacto a consultar (default: ahora)

        Retorna
        -------
        Dict con la respuesta JSON de Prometheus
        """
        params: Dict[str, Any] = {"query": promql}
        if timestamp:
            params["time"] = timestamp.timestamp()

        logger.debug("Instant query: %s", promql)
        resp = self._get("/api/v1/query", params=params)
        return self._parse_response(resp)

    def query_range(
        self,
        promql: str,
        start: datetime,
        end: datetime,
        step: str = "60s",
    ) -> Dict[str, Any]:
        """
        Ejecuta una range query en Prometheus.

        Parámetros
        ----------
        promql : Expresión PromQL
        start  : Inicio del rango temporal
        end    : Fin del rango temporal
        step   : Resolución (ej: '15s', '60s', '5m')

        Retorna
        -------
        Dict con la respuesta JSON de Prometheus
        """
        params = {
            "query": promql,
            "start": start.timestamp(),
            "end": end.timestamp(),
            "step": step,
        }
        logger.debug("Range query [%s → %s | step=%s]: %s", start, end, step, promql)
        resp = self._get("/api/v1/query_range", params=params)
        return self._parse_response(resp)

    def query_range_metric(
        self,
        metric_name: str,
        instance_filter: str,
        start: datetime,
        end: datetime,
        step: str = "60s",
    ) -> List[Dict[str, Any]]:
        """
        Consulta una métrica predefinida de Windows Exporter.

        Parámetros
        ----------
        metric_name     : Clave en METRIC_QUERIES (ej: 'cpu_usage_percent')
        instance_filter : Regex con instancias, ej: '192.168.1.101:9182|192.168.1.102:9182'
        start, end      : Rango temporal
        step            : Resolución

        Retorna
        -------
        Lista de series: [{"metric": {...labels}, "values": [[ts, val], ...]}, ...]
        """
        if metric_name not in METRIC_QUERIES:
            raise ValueError(
                f"Métrica desconocida: '{metric_name}'. "
                f"Opciones: {list(METRIC_QUERIES.keys())}"
            )

        promql = METRIC_QUERIES[metric_name].format(
            instance_filter=instance_filter,
            step=step,
        )
        result = self.query_range(promql, start, end, step)
        series: List[Dict[str, Any]] = result.get("data", {}).get("result", [])
        logger.info(
            "Métrica '%s' → %d series obtenidas (%d puntos aprox.)",
            metric_name,
            len(series),
            len(series[0]["values"]) if series else 0,
        )
        return series

    def query_all_metrics(
        self,
        hosts: List[Dict[str, str]],
        start: datetime,
        end: datetime,
        step: str = "60s",
        metrics: Optional[List[str]] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        Consulta todas las métricas configuradas para todos los hosts.

        Parámetros
        ----------
        hosts   : Lista de dicts con 'name' e 'instance'
        start   : Inicio del rango temporal
        end     : Fin del rango temporal
        step    : Resolución de los datos
        metrics : Lista de métricas a consultar (default: todas)

        Retorna
        -------
        Dict: {metric_name: [series_list]}
        """
        if metrics is None:
            metrics = list(METRIC_QUERIES.keys())

        # Construir filtro de instancias (regex OR)
        instance_filter = "|".join(h["instance"] for h in hosts)
        logger.info(
            "Consultando %d métricas para %d hosts en rango [%s → %s]",
            len(metrics),
            len(hosts),
            start.strftime("%Y-%m-%d %H:%M"),
            end.strftime("%Y-%m-%d %H:%M"),
        )

        all_data: Dict[str, List[Dict[str, Any]]] = {}
        for metric in metrics:
            try:
                all_data[metric] = self.query_range_metric(
                    metric_name=metric,
                    instance_filter=instance_filter,
                    start=start,
                    end=end,
                    step=step,
                )
            except PrometheusError as exc:
                logger.error("Error al consultar '%s': %s", metric, exc)
                all_data[metric] = []

        return all_data

    def get_active_instances(self) -> List[str]:
        """
        Retorna la lista de instancias activas con Windows Exporter
        según las métricas actuales en Prometheus.
        """
        promql = "count by (instance) (windows_exporter_build_info)"
        result = self.query_instant(promql)
        instances = [
            r["metric"].get("instance", "unknown")
            for r in result.get("data", {}).get("result", [])
        ]
        logger.info("Instancias activas encontradas: %s", instances)
        return instances

    # ------------------------------------------------------------------
    # Métodos privados
    # ------------------------------------------------------------------

    def _get(self, path: str, params: Optional[Dict[str, Any]] = None) -> requests.Response:
        """Ejecuta un GET con reintentos ante fallos transitorios."""
        url = urljoin(self.base_url, path)
        last_exc: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._session.get(url, params=params, timeout=self.timeout)
                resp.raise_for_status()
                return resp
            except requests.exceptions.ConnectionError as exc:
                last_exc = exc
                logger.warning(
                    "Intento %d/%d fallido (ConnectionError): %s",
                    attempt, self.max_retries, exc
                )
            except requests.exceptions.Timeout as exc:
                last_exc = exc
                logger.warning(
                    "Intento %d/%d fallido (Timeout después de %ds)",
                    attempt, self.max_retries, self.timeout
                )
            except requests.exceptions.HTTPError as exc:
                raise PrometheusError(f"HTTP {exc.response.status_code}: {exc}") from exc

            if attempt < self.max_retries:
                time.sleep(self.retry_delay)

        raise PrometheusError(
            f"No se pudo conectar a Prometheus en {self.base_url} "
            f"después de {self.max_retries} intentos. Último error: {last_exc}"
        )

    @staticmethod
    def _parse_response(resp: requests.Response) -> Dict[str, Any]:
        """Parsea y valida la respuesta JSON de Prometheus."""
        try:
            data = resp.json()
        except ValueError as exc:
            raise PrometheusError(f"Respuesta no es JSON válido: {exc}") from exc

        if data.get("status") != "success":
            error_type = data.get("errorType", "unknown")
            error_msg = data.get("error", "sin detalles")
            raise PrometheusError(
                f"Prometheus retornó status='{data.get('status')}' "
                f"[{error_type}]: {error_msg}"
            )
        return data


# ---------------------------------------------------------------------------
# Helpers para construir rangos temporales desde la configuración
# ---------------------------------------------------------------------------

def build_time_range(offset_hours: float) -> Tuple[datetime, datetime]:
    """
    Construye un rango temporal (start, end) donde end=ahora y
    start=ahora - offset_hours.

    Ejemplo
    -------
    >>> start, end = build_time_range(offset_hours=1)
    """
    end = datetime.now(tz=timezone.utc)
    start = end - timedelta(hours=offset_hours)
    return start, end
