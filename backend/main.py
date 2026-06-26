from __future__ import annotations

import argparse
import asyncio
import functools
import json
import logging
import math
import os
import random
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

WHEELS_DIR = Path(__file__).resolve().parent / "wheels"
DASHBOARD_DIR = Path(__file__).resolve().parent.parent / "dashboard"
CONTACT_DIAMETER_MM = 21.4
CONTACT_AREA_M2 = math.pi * ((CONTACT_DIAMETER_MM / 1000) / 2) ** 2
STANDARD_GRAVITY_M_S2 = 9.80665
BAR_PER_KG = STANDARD_GRAVITY_M_S2 / CONTACT_AREA_M2 / 100000

FSR_CALIBRATION_POINTS_KG: tuple[tuple[float, float], ...] = (
    (0.00, 0.000),
    (124.60, 1.625),
    (232.80, 3.155),
    (391.40, 4.955),
    (464.73, 6.775),
    (602.15, 8.450),
    (649.35, 10.275),
    (698.90, 12.070),
    (720.52, 14.140),
    (761.38, 16.155),
    (815.22, 19.680),
    (834.46, 22.965),
)

# Calibracion del sensor Thinex (vulcanizacion): raw ADC (A1) -> temperatura (C).
# El Thinex es resistivo (puente de Wheatstone + amplificador MCP6002), no entrega
# grados por si solo: la curva se construye empiricamente por puntos (metodo
# multipunto, igual que el FSR) y se interpola linealmente por tramos.
#
# Puntos del barrido final de calibracion (informes_trabajo/
# thinex_sensor_calibration_data.txt): 9 niveles con la PT100 co-ubicada como
# patron, ~249 muestras promediadas por punto. La temperatura de referencia de
# cada punto NO es la consigna del banco, sino la media de la PT100 durante la
# ventana corregida con su recta de dos puntos (T = 1.0414*media - 3.53). La
# respuesta es lineal (~6.3 raw/C) en el grueso del rango y pierde sensibilidad
# cerca de 130 C (puntos densos en 110-130 C para captar esa no-linealidad).
THINEX_CALIBRATION_POINTS: tuple[tuple[float, float], ...] = (
    (196.2, 24.96),
    (289.7, 40.13),
    (414.1, 59.84),
    (539.8, 80.24),
    (667.5, 99.76),
    (725.6, 110.21),
    (778.3, 120.13),
    (800.1, 125.09),
    (817.6, 129.82),
)


def interpolate_piecewise(
    points: tuple[tuple[float, float], ...], x: Any, ndigits: int = 3
) -> Any:
    """Piecewise-linear interpolation of y over a table of (x, y) points.

    The points must be sorted by ascending x. Values outside the table range
    saturate to the corresponding endpoint instead of extrapolating. Returns
    None if ``x`` is not numeric or the table is empty.
    """
    if not points:
        return None
    try:
        x_value = float(x)
    except (TypeError, ValueError):
        return None

    if x_value <= points[0][0]:
        return points[0][1]
    if x_value >= points[-1][0]:
        return points[-1][1]

    for (x_low, y_low), (x_high, y_high) in zip(points, points[1:]):
        if x_low <= x_value <= x_high:
            x_span = x_high - x_low
            if x_span == 0:
                return y_low

            ratio = (x_value - x_low) / x_span
            return round(y_low + ratio * (y_high - y_low), ndigits)

    return None

for wheel_name in (
    "pyserial-3.5-py2.py3-none-any.whl",
    "async_timeout-5.0.1-py3-none-any.whl",
    "websockets-16.0-cp314-cp314-win_amd64.whl",
):
    wheel_path = WHEELS_DIR / wheel_name
    if wheel_path.exists():
        sys.path.insert(0, str(wheel_path))

import serial
import websockets
from websockets.exceptions import ConnectionClosed

from vulcanization import VulcanizationCycle

CYCLE_HISTORY_PATH = Path(__file__).resolve().parent / "cycle_history.json"
SIM_THERMAL_TAU_S = 180.0  # constante de tiempo del calentamiento simulado


@dataclass
class BridgeConfig:
    serial_port: str
    baudrate: int
    websocket_host: str
    websocket_port: int
    http_host: str
    http_port: int
    read_timeout: float
    reconnect_delay: float
    simulation_interval: float
    pt100_offset_c: float
    pt100_gain: float = 1.0


class SerialWebSocketBridge:
    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self.clients: set[Any] = set()
        self.latest_message: str | None = None
        self.http_server: ThreadingHTTPServer | None = None
        self.http_thread: threading.Thread | None = None
        self.cycle = VulcanizationCycle(history_path=CYCLE_HISTORY_PATH)
        self._sim_core_temp: float | None = None
        self._sim_last_t: float | None = None

    def estimate_load_kg(self, raw_pressure: Any) -> Any:
        """Convert the raw FSR ADC value to estimated load in kg."""
        return interpolate_piecewise(FSR_CALIBRATION_POINTS_KG, raw_pressure, ndigits=3)

    def calibrate_pressure(self, raw_pressure: Any) -> Any:
        """Convert the raw FSR ADC value to estimated pressure in bar."""
        load_kg = self.estimate_load_kg(raw_pressure)
        if load_kg is None:
            return None

        return round(load_kg * BAR_PER_KG, 3)

    def estimate_thinex_temp(self, raw_thinex: Any) -> Any:
        """Convert the raw Thinex ADC value (A1) to vulcanization temperature (C).

        Uses the multipoint calibration table, mirroring the FSR approach. The
        Thinex is resistive (Wheatstone bridge + MCP6002) and has no built-in
        temperature output, so the curve is fully empirical.
        """
        return interpolate_piecewise(THINEX_CALIBRATION_POINTS, raw_thinex, ndigits=2)

    @staticmethod
    def normalize_temperature(payload: dict[str, Any]) -> Any:
        """Return the PT100 temperature field emitted by the Arduino firmware."""
        for key in ("temp", "temperature", "pt100_temp", "pt100"):
            value = payload.get(key)
            if value is not None:
                return value

        return None

    def calibrate_temperature(self, raw_temperature: Any) -> Any:
        """Apply the PT100 calibration as a linear map (gain * raw + offset).

        A one-point calibration sets gain=1 and offset=reference-measured. A
        two-point calibration (e.g. ice point + boiling point) fits BOTH the
        gain (slope) and the offset, which corrects lead-resistance/tolerance
        errors across the range instead of only at a single anchor.
        """
        try:
            raw_value = float(raw_temperature)
        except (TypeError, ValueError):
            return None

        return round(self.config.pt100_gain * raw_value + self.config.pt100_offset_c, 2)

    @staticmethod
    def normalize_mold_detection(payload: dict[str, Any]) -> Any:
        """Return mold detection as 1 (mold present) or 0 (absent).

        Supports the LM393 firmware field ``molde`` (1 == detected) and the
        legacy ``contacto`` field driven by an INPUT_PULLUP switch (0 == detected).
        """
        molde = payload.get("molde")
        if molde is not None:
            try:
                return 1 if int(molde) == 1 else 0
            except (TypeError, ValueError):
                return None

        contacto = payload.get("contacto")
        if contacto is not None:
            try:
                return 1 if int(contacto) == 0 else 0
            except (TypeError, ValueError):
                return None

        return None

    def enrich_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        enriched = dict(payload)
        raw_pressure = enriched.get("presion_raw", enriched.get("pressure"))
        raw_temperature = self.normalize_temperature(enriched)
        calibrated_temperature = self.calibrate_temperature(raw_temperature)

        if raw_temperature is not None:
            enriched["temp_raw"] = raw_temperature
        if calibrated_temperature is not None:
            enriched["temp_calibrated"] = calibrated_temperature
            enriched["temp"] = calibrated_temperature

        # La temperatura de vulcanizacion puede venir ya calibrada (modo simulado)
        # o como raw ADC del Thinex que se convierte con la tabla de calibracion.
        thinex_temp = enriched.get("thinex_temp_calibrated")
        if thinex_temp is None:
            raw_thinex = enriched.get("thinex_raw")
            if raw_thinex is not None:
                thinex_temp = self.estimate_thinex_temp(raw_thinex)
        if thinex_temp is not None:
            enriched["thinex_temp_calibrated"] = thinex_temp
            enriched["temp_vulcanizado"] = thinex_temp

        enriched["mold_detected"] = self.normalize_mold_detection(enriched)
        enriched["load_kg"] = self.estimate_load_kg(raw_pressure)
        enriched["pressure_calibrated"] = self.calibrate_pressure(
            raw_pressure
        )
        enriched["cycle"] = self.cycle.update(thinex_temp)
        enriched["backend_timestamp"] = datetime.now(timezone.utc).isoformat()
        return enriched

    def generate_simulated_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "temp": round(random.uniform(21.5, 28.5), 1),
            "presion_raw": random.randint(380, 520),
            "molde": random.randint(0, 1),
            "nfc_uid": f"{random.randint(0, 0xFFFFFFFF):08X}",
        }
        sim_temp = self._simulate_vulcan_temp()
        if sim_temp is not None:
            # Con un ciclo activo, sintetiza una curva de calentamiento de primer
            # orden para poder probar la prediccion sin hardware (PROVISIONAL).
            payload["thinex_temp_calibrated"] = sim_temp
        else:
            payload["thinex_raw"] = random.randint(700, 770)
        return payload

    def _simulate_vulcan_temp(self) -> float | None:
        """Temperatura de nucleo simulada (primer orden hacia plate_c) si hay
        ciclo activo; None en caso contrario (PROVISIONAL, solo para pruebas)."""
        cycle = self.cycle
        if cycle.state not in ("heating", "curing") or cycle.plate_c is None:
            self._sim_core_temp = None
            self._sim_last_t = None
            return None
        now = time.monotonic()
        if self._sim_core_temp is None:
            self._sim_core_temp = cycle.current_c if cycle.current_c is not None else 25.0
            self._sim_last_t = now
        dt = now - self._sim_last_t
        self._sim_last_t = now
        self._sim_core_temp += (cycle.plate_c - self._sim_core_temp) * (
            1.0 - math.exp(-dt / SIM_THERMAL_TAU_S)
        )
        return round(self._sim_core_temp, 1)

    async def simulated_loop(self, duration: float) -> None:
        logging.warning(
            "Serial source unavailable. Emitting simulated data for %.1f seconds",
            duration,
        )
        deadline = asyncio.get_running_loop().time() + duration

        while asyncio.get_running_loop().time() < deadline:
            try:
                await self.broadcast(
                    self.enrich_payload(self.generate_simulated_payload())
                )
            except Exception:
                logging.exception("Unexpected error while broadcasting simulated data")

            await asyncio.sleep(self.config.simulation_interval)

    @staticmethod
    def extract_json_frame(raw_line: str) -> str | None:
        start = raw_line.find("{")
        end = raw_line.rfind("}")

        if start == -1 or end == -1 or end <= start:
            return None

        return raw_line[start : end + 1]

    @staticmethod
    def parse_legacy_fsr_line(raw_line: str) -> dict[str, Any] | None:
        pattern = (
            r"samples=(?P<samples>\d+)\s+"
            r"avg_raw=(?P<avg_raw>-?\d+(?:\.\d+)?)\s+"
            r"min=(?P<raw_min>\d+)\s+"
            r"max=(?P<raw_max>\d+)\s+"
            r"avg_voltage=(?P<voltage>-?\d+(?:\.\d+)?)"
        )
        match = re.search(pattern, raw_line)
        if match is None:
            return None

        return {
            "presion_raw": float(match.group("avg_raw")),
            "fsr_min": int(match.group("raw_min")),
            "fsr_max": int(match.group("raw_max")),
            "fsr_voltage": float(match.group("voltage")),
            "samples": int(match.group("samples")),
        }

    def parse_serial_payload(self, raw_line: str) -> dict[str, Any] | None:
        json_frame = self.extract_json_frame(raw_line)
        if json_frame is not None:
            payload = json.loads(json_frame)
            if not isinstance(payload, dict):
                logging.warning("Ignoring JSON payload that is not an object")
                return None

            return payload

        payload = self.parse_legacy_fsr_line(raw_line)
        if payload is not None:
            logging.info("Accepted legacy FSR serial line; update Arduino to JSON when possible")
            return payload

        logging.info("Ignoring serial line without telemetry: %s", raw_line)
        return None

    async def broadcast(self, payload: dict[str, Any]) -> None:
        message = json.dumps(payload, ensure_ascii=False)
        self.latest_message = message

        if not self.clients:
            return

        sockets = list(self.clients)
        send_results = await asyncio.gather(
            *(self._safe_send(socket, message) for socket in sockets),
            return_exceptions=False,
        )

        for socket, delivered in zip(sockets, send_results):
            if not delivered:
                self.clients.discard(socket)

    async def _safe_send(self, websocket: Any, message: str) -> bool:
        try:
            await websocket.send(message)
            return True
        except ConnectionClosed:
            return False
        except Exception as exc:
            logging.warning("WebSocket send failed: %s", exc)
            return False

    async def websocket_handler(self, websocket: Any, _path: str | None = None) -> None:
        self.clients.add(websocket)
        logging.info("Dashboard connected. Active clients: %s", len(self.clients))

        if self.latest_message is not None:
            await self._safe_send(websocket, self.latest_message)

        try:
            async for message in websocket:
                response = self.handle_client_message(message)
                if response is not None:
                    await self._safe_send(
                        websocket, json.dumps(response, ensure_ascii=False)
                    )
        except ConnectionClosed:
            pass
        finally:
            self.clients.discard(websocket)
            logging.info("Dashboard disconnected. Active clients: %s", len(self.clients))

    def handle_client_message(self, message: Any) -> dict[str, Any] | None:
        """Procesa un comando JSON del dashboard (control del ciclo de vulcanizacion).

        Devuelve una respuesta (ack / error / historico) dirigida solo al cliente
        que la envio; el estado del ciclo viaja ademas en cada telemetria normal.
        """
        try:
            data = json.loads(message)
        except (json.JSONDecodeError, TypeError):
            return None
        if not isinstance(data, dict) or "type" not in data:
            return None
        return self.cycle.handle_command(data)

    async def serial_loop(self) -> None:
        while True:
            port = None
            should_simulate = False
            try:
                logging.info(
                    "Opening serial port %s @ %s baud",
                    self.config.serial_port,
                    self.config.baudrate,
                )
                port = serial.Serial(
                    self.config.serial_port,
                    self.config.baudrate,
                    timeout=self.config.read_timeout,
                )
                logging.info("Serial port opened successfully")

                while True:
                    try:
                        raw_bytes = port.readline()
                        if not raw_bytes:
                            await asyncio.sleep(0)
                            continue

                        raw_line = raw_bytes.decode("utf-8", errors="ignore").strip()
                        if not raw_line:
                            continue

                        payload = self.parse_serial_payload(raw_line)
                        if payload is None:
                            continue

                        await self.broadcast(self.enrich_payload(payload))
                        await asyncio.sleep(0)
                    except json.JSONDecodeError as exc:
                        logging.warning("Malformed JSON skipped: %s", exc)
                    except serial.SerialException as exc:
                        logging.error("Serial read error: %s", exc)
                        should_simulate = True
                        break
                    except Exception:
                        logging.exception("Unexpected error while processing serial data")
            except serial.SerialException as exc:
                logging.error("Unable to open serial port %s: %s", self.config.serial_port, exc)
                should_simulate = True
            except Exception:
                logging.exception("Unexpected error in the serial bridge")
                should_simulate = True
            finally:
                if port is not None and port.is_open:
                    port.close()
                    logging.info("Serial port closed")

            if should_simulate:
                await self.simulated_loop(self.config.reconnect_delay)
            else:
                logging.info(
                    "Retrying serial connection in %.1f seconds",
                    self.config.reconnect_delay,
                )
                await asyncio.sleep(self.config.reconnect_delay)

    async def run(self) -> None:
        self.start_dashboard_server()
        logging.info(
            "Starting WebSocket server on ws://%s:%s",
            self.config.websocket_host,
            self.config.websocket_port,
        )
        async with websockets.serve(
            self.websocket_handler,
            self.config.websocket_host,
            self.config.websocket_port,
        ):
            await self.serial_loop()

    def start_dashboard_server(self) -> None:
        if not DASHBOARD_DIR.exists():
            logging.warning("Dashboard directory not found: %s", DASHBOARD_DIR)
            return

        if self.http_server is not None:
            return

        handler = functools.partial(
            SimpleHTTPRequestHandler,
            directory=str(DASHBOARD_DIR),
        )
        try:
            self.http_server = ThreadingHTTPServer(
                (self.config.http_host, self.config.http_port),
                handler,
            )
        except OSError as exc:
            logging.warning("Unable to start dashboard HTTP server: %s", exc)
            self.http_server = None
            return

        self.http_thread = threading.Thread(
            target=self.http_server.serve_forever,
            name="dashboard-http-server",
            daemon=True,
        )
        self.http_thread.start()
        logging.info(
            "Dashboard available at http://%s:%s",
            self.config.http_host,
            self.config.http_port,
        )


def parse_optional_float_env(name: str) -> float | None:
    value = os.getenv(name)
    if value is None or value == "":
        return None

    return float(value)


def resolve_pt100_calibration(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> tuple[float, float]:
    """Resolve the PT100 calibration as (gain, offset) for T = gain*raw + offset.

    Priority:
      1. Direct offset (--pt100-offset / PT100_OFFSET_C): gain=1.
      2. Two-point (low + high reference/measured pairs): fits gain AND offset.
      3. One-point (--pt100-reference / --pt100-measured): gain=1, offset=ref-meas.
      4. Nothing: identity (gain=1, offset=0).
    """
    try:
        offset = (
            args.pt100_offset
            if args.pt100_offset is not None
            else parse_optional_float_env("PT100_OFFSET_C")
        )
        if offset is not None:
            return 1.0, offset

        ref_low = (
            args.pt100_ref_low
            if args.pt100_ref_low is not None
            else parse_optional_float_env("PT100_REF_LOW_C")
        )
        meas_low = (
            args.pt100_meas_low
            if args.pt100_meas_low is not None
            else parse_optional_float_env("PT100_MEAS_LOW_C")
        )
        ref_high = (
            args.pt100_ref_high
            if args.pt100_ref_high is not None
            else parse_optional_float_env("PT100_REF_HIGH_C")
        )
        meas_high = (
            args.pt100_meas_high
            if args.pt100_meas_high is not None
            else parse_optional_float_env("PT100_MEAS_HIGH_C")
        )

        reference = (
            args.pt100_reference
            if args.pt100_reference is not None
            else parse_optional_float_env("PT100_REFERENCE_C")
        )
        measured = (
            args.pt100_measured
            if args.pt100_measured is not None
            else parse_optional_float_env("PT100_MEASURED_C")
        )
    except ValueError as exc:
        parser.error(f"Invalid PT100 calibration value: {exc}")

    two_point = (ref_low, meas_low, ref_high, meas_high)
    if any(value is not None for value in two_point):
        if any(value is None for value in two_point):
            parser.error(
                "PT100 two-point calibration needs all four values: "
                "--pt100-ref-low, --pt100-meas-low, --pt100-ref-high, "
                "--pt100-meas-high"
            )
        if meas_high == meas_low:
            parser.error(
                "PT100 two-point calibration needs distinct measured values "
                "at the two points"
            )
        gain = (ref_high - ref_low) / (meas_high - meas_low)
        offset = ref_low - gain * meas_low
        return gain, offset

    if reference is None and measured is None:
        return 1.0, 0.0
    if reference is None or measured is None:
        parser.error(
            "PT100 one-point calibration needs both reference and measured "
            "temperatures, or a direct offset"
        )

    return 1.0, reference - measured


def build_config() -> BridgeConfig:
    parser = argparse.ArgumentParser(
        description="Serial to WebSocket bridge for industrial calibration"
    )
    parser.add_argument(
        "--serial-port",
        default=os.getenv("SERIAL_PORT", "COM3"),
        help="Serial port where the Arduino is connected",
    )
    parser.add_argument(
        "--baudrate",
        type=int,
        default=int(os.getenv("SERIAL_BAUDRATE", "115200")),
        help="Serial baudrate",
    )
    parser.add_argument(
        "--ws-host",
        default=os.getenv("WS_HOST", "127.0.0.1"),
        help="Local WebSocket host",
    )
    parser.add_argument(
        "--ws-port",
        type=int,
        default=int(os.getenv("WS_PORT", "8765")),
        help="Local WebSocket port",
    )
    parser.add_argument(
        "--http-host",
        default=os.getenv("HTTP_HOST", "127.0.0.1"),
        help="Local HTTP host for the dashboard",
    )
    parser.add_argument(
        "--http-port",
        type=int,
        default=int(os.getenv("HTTP_PORT", "8000")),
        help="Local HTTP port for the dashboard",
    )
    parser.add_argument(
        "--read-timeout",
        type=float,
        default=float(os.getenv("SERIAL_READ_TIMEOUT", "1.0")),
        help="Serial read timeout in seconds",
    )
    parser.add_argument(
        "--reconnect-delay",
        type=float,
        default=float(os.getenv("SERIAL_RECONNECT_DELAY", "2.0")),
        help="Seconds to wait before retrying the serial connection",
    )
    parser.add_argument(
        "--simulation-interval",
        type=float,
        default=float(os.getenv("SIMULATION_INTERVAL", "0.2")),
        help="Seconds between simulated samples when serial is unavailable",
    )
    parser.add_argument(
        "--pt100-offset",
        type=float,
        default=None,
        help=(
            "PT100 one-point calibration offset in degrees Celsius. "
            "Equivalent to reference temperature minus measured temperature."
        ),
    )
    parser.add_argument(
        "--pt100-reference",
        type=float,
        default=None,
        help="Known reference temperature for one-point PT100 calibration",
    )
    parser.add_argument(
        "--pt100-measured",
        type=float,
        default=None,
        help="PT100 temperature read at the reference point",
    )
    parser.add_argument(
        "--pt100-ref-low",
        type=float,
        default=None,
        help="Reference temperature of the LOW point (e.g. 0.0 ice point)",
    )
    parser.add_argument(
        "--pt100-meas-low",
        type=float,
        default=None,
        help="PT100 temperature read at the LOW point",
    )
    parser.add_argument(
        "--pt100-ref-high",
        type=float,
        default=None,
        help=(
            "Reference temperature of the HIGH point (e.g. 99.4 boiling point "
            "corrected for local altitude/pressure)"
        ),
    )
    parser.add_argument(
        "--pt100-meas-high",
        type=float,
        default=None,
        help="PT100 temperature read at the HIGH point",
    )

    args = parser.parse_args()
    pt100_gain, pt100_offset_c = resolve_pt100_calibration(args, parser)
    return BridgeConfig(
        serial_port=args.serial_port,
        baudrate=args.baudrate,
        websocket_host=args.ws_host,
        websocket_port=args.ws_port,
        http_host=args.http_host,
        http_port=args.http_port,
        read_timeout=args.read_timeout,
        reconnect_delay=args.reconnect_delay,
        simulation_interval=args.simulation_interval,
        pt100_offset_c=pt100_offset_c,
        pt100_gain=pt100_gain,
    )


async def async_main() -> None:
    bridge = SerialWebSocketBridge(build_config())
    await bridge.run()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    try:
        asyncio.run(async_main())
    except KeyboardInterrupt:
        logging.info("Bridge stopped by user")
