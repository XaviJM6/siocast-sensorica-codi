"""Controlador del cicle de vulcanitzacio per al banc SIOpress.

Inspirat en l'app MEATER: es fixa una temperatura objectiu del motlle, es
monitoritza el sensor Thinex i es prediu el temps de vulcanitzacio. La prediccio
de l'escalfament fa servir un model termic de PRIMER ORDRE ancorat a la
temperatura coneguda de les plaques (font de calor):

    T(t) = T_placa - (T_placa - T0) * exp(-(t - t0) / tau)

Com que T_placa la introdueix l'usuari, n'hi ha prou amb estimar tau per
regressio lineal de ln(T_placa - T) enfront del temps (pendent = -1/tau) i
aillar el temps fins a l'objectiu. Un cop assolit es compta un curat (dwell) en
minuts definit per l'usuari.

Nomes fa servir la biblioteca estandard per poder provar-se de manera aillada.
"""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from thermal_twin import ThermalTwin

# --- Parametres ajustables ---------------------------------------------------
TARGET_REACHED_HOLD_S = 5.0     # la temp s'ha de mantenir >= objectiu aquest temps
CURE_TOLERANCE_C = 2.0          # el curat es pausa si cau per sota d'objectiu - tol
OVER_TEMP_C = 128.0             # alerta de seguretat prop del maxim del Thinex (130 C)
PREDICT_WINDOW_S = 60.0         # finestra rodant per estimar tau
MIN_SAMPLES_FOR_ETA = 8         # mostres minimes abans de predir
ETA_EMA_ALPHA = 0.3            # suavitzat exponencial de l'ETA
TRACE_MIN_GAP_S = 2.0          # cadencia minima de mostreig del grafic desat
TRACE_MAX_POINTS = 600         # limit de punts del grafic desat per cicle

_ACTIVE_STATES = ("heating", "curing")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class VulcanizationCycle:
    """Maquina d'estats d'un cicle: idle -> heating -> curing -> done.

    Tots els metodes s'invoquen dins d'un unic event loop async, de manera que
    l'estat es muta sense locks. El rellotge es injectable per poder fer tests.
    """

    STATES = ("idle", "heating", "curing", "done", "aborted")

    # Metadades del cicle introduides per l'usuari al dashboard. Les coordenades
    # i dimensions SI intervenen ara en la prediccio (model termic 3D); tot es
    # desa a mes a l'historic per a la traçabilitat.
    METADATA_KEYS = (
        "nombre",
        "peso_silicona_g",
        "lote_silicona",
        "sensor_x_mm",
        "sensor_y_mm",
        "sensor_z_mm",
        "lx_mm",
        "ly_mm",
        "lz_mm",
        "alpha",
        "presion_bar",
    )

    # Claus de geometria/material que habiliten el model termic 3D (Metodologia A).
    GEOMETRY_KEYS = (
        "lx_mm", "ly_mm", "lz_mm", "sensor_x_mm", "sensor_y_mm", "sensor_z_mm",
    )

    def __init__(
        self,
        history_path: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self.history_path = history_path
        self.history: list[dict[str, Any]] = []
        if history_path is not None:
            self._load_history()
        self.metadata: dict[str, Any] = {}
        # Config (persisteix entre start/reset fins a reconfigurar)
        self.target_c: float | None = None
        self.plate_c: float | None = None
        self.cure_minutes: float | None = None
        self.geometry: dict[str, float] | None = None
        self.error: str | None = None
        self._reset_runtime()
        self.state = "idle"

    # -- Configuracio / comandes ---------------------------------------------
    def configure(
        self,
        target_c: Any,
        plate_c: Any,
        cure_minutes: Any,
        geometry: dict[str, Any] | None = None,
    ) -> bool:
        try:
            target_c = float(target_c)
            plate_c = float(plate_c)
            cure_minutes = float(cure_minutes)
        except (TypeError, ValueError):
            self.error = "Valors de configuració no numèrics"
            return False
        if cure_minutes < 0:
            self.error = "El temps de curat no pot ser negatiu"
            return False
        parsed_geometry = self._parse_geometry(geometry)
        if parsed_geometry is False:  # geometria present pero invalida
            return False
        self.target_c = target_c
        self.plate_c = plate_c
        self.cure_minutes = cure_minutes
        self.geometry = parsed_geometry or None
        self.error = None
        return True

    def _parse_geometry(self, geometry: dict[str, Any] | None) -> dict[str, float] | None | bool:
        """Valida la geometria del model. Retorna el dict parsejat, None si no
        s'aporta geometria (model desactivat, s'usa el fallback), o False si
        s'aporta pero es invalida (i fixa self.error)."""
        if not geometry or not any(geometry.get(k) is not None for k in self.GEOMETRY_KEYS):
            return None
        try:
            parsed = {k: float(geometry[k]) for k in self.GEOMETRY_KEYS}
        except (TypeError, ValueError, KeyError):
            self.error = "Geometria del model incompleta o no numèrica"
            return False
        if any(parsed[k] <= 0 for k in ("lx_mm", "ly_mm", "lz_mm")):
            self.error = "Les dimensions del motlle han de ser positives"
            return False
        alpha = geometry.get("alpha")
        if alpha is not None:
            try:
                alpha_val = float(alpha)
                if alpha_val <= 0:
                    raise ValueError
                parsed["alpha"] = alpha_val
            except (TypeError, ValueError):
                self.error = "La difusivitat (alpha) ha de ser un nombre positiu"
                return False
        return parsed

    def start(self) -> bool:
        if self.target_c is None or self.plate_c is None or self.cure_minutes is None:
            self.error = "Configura el cicle abans d'iniciar-lo"
            return False
        self._reset_runtime()
        self._build_twin()
        self.state = "heating"
        self.started_at = self._clock()
        self.started_iso = _now_iso()
        self.error = None
        return True

    def _build_twin(self) -> None:
        """Instancia el model termic 3D si hi ha geometria; si no, queda None i el
        cicle usa el fallback de primer ordre."""
        self.twin = None
        self._twin_last_t = None
        if not self.geometry:
            return
        try:
            kwargs = dict(
                lx_mm=self.geometry["lx_mm"],
                ly_mm=self.geometry["ly_mm"],
                lz_mm=self.geometry["lz_mm"],
                sensor_x_mm=self.geometry["sensor_x_mm"],
                sensor_y_mm=self.geometry["sensor_y_mm"],
                sensor_z_mm=self.geometry["sensor_z_mm"],
            )
            if "alpha" in self.geometry:
                kwargs["alpha"] = self.geometry["alpha"]
            self.twin = ThermalTwin(**kwargs)
        except Exception:
            # Geometria degenerada: cau al fallback de primer ordre.
            self.twin = None

    def abort(self) -> None:
        if self.state in _ACTIVE_STATES:
            self.state = "aborted"

    def reset(self) -> None:
        self._reset_runtime()
        self.state = "idle"

    def manual_finish(self) -> bool:
        """Tanca el cicle a peticio de l'operari i el desa a l'historic."""
        if self.state in _ACTIVE_STATES:
            self.alerts["cure_complete"] = True
            self._finish()
            return True
        return False

    def handle_command(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Processa una comanda ja parsejada (dict). Retorna resposta opcional."""
        command = message.get("type")
        if command == "configure_cycle":
            self._capture_metadata(message)
            ok = self.configure(
                message.get("target_c"),
                message.get("plate_c"),
                message.get("cure_minutes"),
                geometry=self._geometry_from_message(message),
            )
            return {"cycle_ack": "configured"} if ok else {"cycle_error": self.error}
        if command == "start_cycle":
            self._capture_metadata(message)
            if all(k in message for k in ("target_c", "plate_c", "cure_minutes")):
                if not self.configure(
                    message["target_c"], message["plate_c"], message["cure_minutes"],
                    geometry=self._geometry_from_message(message),
                ):
                    return {"cycle_error": self.error}
            ok = self.start()
            return {"cycle_ack": "started"} if ok else {"cycle_error": self.error}
        if command == "finish_cycle":
            ok = self.manual_finish()
            return (
                {"cycle_ack": "finished"}
                if ok
                else {"cycle_error": "No hi ha cap cicle actiu per finalitzar"}
            )
        if command in ("stop_cycle", "abort_cycle"):
            self.abort()
            return {"cycle_ack": "stopped"}
        if command == "reset_cycle":
            self.reset()
            return {"cycle_ack": "reset"}
        if command == "get_history":
            return {"cycle_history": self.history}
        return {"cycle_error": f"Comanda desconeguda: {command}"}

    def _capture_metadata(self, message: dict[str, Any]) -> None:
        for key in self.METADATA_KEYS:
            if message.get(key) is not None:
                self.metadata[key] = message[key]

    @staticmethod
    def _geometry_from_message(message: dict[str, Any]) -> dict[str, Any] | None:
        """Extreu les claus de geometria/material de la comanda, si n'hi ha."""
        keys = (*VulcanizationCycle.GEOMETRY_KEYS, "alpha")
        geom = {k: message[k] for k in keys if message.get(k) is not None}
        return geom or None

    # -- Actualitzacio per telemetria ----------------------------------------
    def update(self, temp: Any, now: float | None = None) -> dict[str, Any]:
        now = self._clock() if now is None else now
        try:
            t = float(temp)  # temperatura MESURADA pel sensor (Thinex)
        except (TypeError, ValueError):
            t = None

        if t is not None:
            self.current_c = t
            if self.peak_c is None or t > self.peak_c:
                self.peak_c = t
            # L'alerta de sobre-temperatura protegeix el sensor (max Thinex ~130 C),
            # per la qual cosa s'avalua sobre la lectura del sensor, no sobre el centre.
            self.alerts["over_temp"] = t >= OVER_TEMP_C

        # Model termic 3D: estima la temperatura del CENTRE de la peça a partir
        # de la lectura del sensor. La temperatura que GOVERNA el cicle (fi de
        # vulcanitzacio) passa a ser la del centre; sense model, es la del sensor.
        ctrl = t
        if self.twin is not None and t is not None:
            dt = 0.0 if self._twin_last_t is None else max(0.0, now - self._twin_last_t)
            center, _ = self.twin.update(t, self.plate_c, dt)
            self._twin_last_t = now
            self.center_c = center
            ctrl = center

        if self.state in _ACTIVE_STATES and ctrl is not None:
            self._samples.append((now, ctrl))
            cutoff = now - PREDICT_WINDOW_S
            while len(self._samples) > 2 and self._samples[0][0] < cutoff:
                self._samples.pop(0)

            # Traça per al grafic del cicle (submostrejada): registra la temp de
            # control (centre si hi ha model) que es la que decideix el fi del cicle.
            if self.started_at is not None:
                elapsed = now - self.started_at
                if (
                    len(self._trace) < TRACE_MAX_POINTS
                    and (
                        self._trace_last_t is None
                        or elapsed - self._trace_last_t >= TRACE_MIN_GAP_S
                    )
                ):
                    self._trace.append([round(elapsed, 1), round(ctrl, 1)])
                    self._trace_last_t = elapsed

        if self.state == "heating":
            self._update_heating(now, ctrl)
        elif self.state == "curing":
            self._update_curing(now, ctrl)

        self._last_update = now
        return self.snapshot(now)

    def _predict_eta(self) -> float | None:
        """ETA fins que la temperatura de control assoleixi l'objectiu. Amb model
        termic 3D, projecta el centre; sense ell, usa el model de primer ordre."""
        if self.twin is not None:
            self._last_tau = None
            return self.twin.predict_eta_to_center_target(self.target_c, self.plate_c)
        self._last_tau = self._estimate_tau()
        return self._compute_eta(self._last_tau)

    def _update_heating(self, now: float, t: float | None) -> None:
        if t is None:
            return
        # Transicio a curat quan l'objectiu es mante un temps (anti-soroll).
        if t >= self.target_c:
            if self._target_hold_since is None:
                self._target_hold_since = now
            elif now - self._target_hold_since >= TARGET_REACHED_HOLD_S:
                self.alerts["target_reached"] = True
                self.state = "curing"
                self.cure_started_at = now
                self.cure_accumulated_s = 0.0
                self._cure_last = now
                return
        else:
            self._target_hold_since = None

        # Prediccio de l'ETA a l'objectiu (centre amb model, primer ordre si no).
        self._last_eta = self._predict_eta()

    def _update_curing(self, now: float, t: float | None) -> None:
        dt = now - (self._cure_last if self._cure_last is not None else now)
        self._cure_last = now
        if t is not None and t >= self.target_c - CURE_TOLERANCE_C:
            self.cure_accumulated_s += dt
            self.alerts["below_target"] = False
        else:
            self.alerts["below_target"] = True
        if self.cure_accumulated_s >= self.cure_minutes * 60.0:
            self.alerts["cure_complete"] = True
            self._finish()

    # -- Prediccio ------------------------------------------------------------
    def _estimate_tau(self) -> float | None:
        if self.plate_c is None:
            return None
        # Regressio lineal de y = ln(T_placa - T) enfront de x = t.
        xs: list[float] = []
        ys: list[float] = []
        for x, temp in self._samples:
            gap = self.plate_c - temp
            if gap > 0.5:  # evita log de valors ~0 o negatius prop de l'asimptota
                xs.append(x)
                ys.append(math.log(gap))
        if len(xs) < MIN_SAMPLES_FOR_ETA:
            return None
        n = len(xs)
        mean_x = sum(xs) / n
        mean_y = sum(ys) / n
        sxx = sum((x - mean_x) ** 2 for x in xs)
        if sxx == 0:
            return None
        sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
        slope = sxy / sxx  # = -1/tau
        if slope >= 0:  # no s'esta escalfant cap a la placa
            return None
        tau = -1.0 / slope
        return tau if tau > 0 else None

    def _compute_eta(self, tau: float | None) -> float | None:
        if tau is None or self.current_c is None:
            return None
        if self.current_c >= self.target_c:
            return 0.0
        if not (self.plate_c > self.current_c and self.plate_c > self.target_c):
            return None
        eta = tau * math.log(
            (self.plate_c - self.current_c) / (self.plate_c - self.target_c)
        )
        if eta < 0:
            eta = 0.0
        if self._eta_smoothed is None:
            self._eta_smoothed = eta
        else:
            self._eta_smoothed = (
                ETA_EMA_ALPHA * eta + (1 - ETA_EMA_ALPHA) * self._eta_smoothed
            )
        return self._eta_smoothed

    # -- Snapshot / historic --------------------------------------------------
    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        now = self._clock() if now is None else now
        elapsed = (now - self.started_at) if self.started_at is not None else None

        eta = self._last_eta if self.state == "heating" else None

        cure_remaining: float | None = None
        if self.state == "curing" and self.cure_minutes is not None:
            cure_remaining = max(0.0, self.cure_minutes * 60.0 - self.cure_accumulated_s)
        elif self.state == "heating" and self.cure_minutes is not None:
            cure_remaining = self.cure_minutes * 60.0

        total_remaining: float | None = None
        if self.state == "heating" and eta is not None and self.cure_minutes is not None:
            total_remaining = eta + self.cure_minutes * 60.0
        elif self.state == "curing":
            total_remaining = cure_remaining
        elif self.state == "done":
            total_remaining = 0.0

        predicted_end_iso: str | None = None
        if total_remaining is not None:
            predicted_end_iso = (
                datetime.now(timezone.utc) + timedelta(seconds=total_remaining)
            ).isoformat()

        return {
            "state": self.state,
            "target_c": self.target_c,
            "plate_c": self.plate_c,
            "cure_minutes": self.cure_minutes,
            "started_iso": self.started_iso,
            "elapsed_s": round(elapsed, 1) if elapsed is not None else None,
            "current_c": round(self.current_c, 1) if self.current_c is not None else None,
            "center_c": round(self.center_c, 1) if self.center_c is not None else None,
            "twin_active": self.twin is not None,
            "peak_c": round(self.peak_c, 1) if self.peak_c is not None else None,
            "eta_to_target_s": round(eta) if eta is not None else None,
            "cure_remaining_s": round(cure_remaining) if cure_remaining is not None else None,
            "predicted_total_remaining_s": (
                round(total_remaining) if total_remaining is not None else None
            ),
            "predicted_end_iso": predicted_end_iso,
            "tau_s": round(self._last_tau, 1) if self._last_tau is not None else None,
            "alerts": dict(self.alerts),
            "metadata": dict(self.metadata),
        }

    def _finish(self) -> None:
        self.state = "done"
        duration_s = (
            (self._clock() - self.started_at) if self.started_at is not None else None
        )
        record = {
            "id": len(self.history) + 1,
            "started_iso": self.started_iso,
            "ended_iso": _now_iso(),
            "target_c": self.target_c,
            "plate_c": self.plate_c,
            "cure_minutes": self.cure_minutes,
            "peak_c": round(self.peak_c, 1) if self.peak_c is not None else None,
            "duration_s": round(duration_s, 1) if duration_s is not None else None,
        }
        for key in self.METADATA_KEYS:
            record[key] = self.metadata.get(key)
        record["trace"] = list(self._trace)
        self.history.append(record)
        self._save_history()

    # -- Estat intern / persistencia -----------------------------------------
    def _reset_runtime(self) -> None:
        self.started_at: float | None = None
        self.started_iso: str | None = None
        self.cure_started_at: float | None = None
        self.cure_accumulated_s = 0.0
        self.current_c: float | None = None      # temperatura mesurada pel sensor
        self.center_c: float | None = None       # temperatura estimada del centre (model)
        self.peak_c: float | None = None
        self.twin: ThermalTwin | None = None
        self._twin_last_t: float | None = None
        self._target_hold_since: float | None = None
        self._cure_last: float | None = None
        self._samples: list[tuple[float, float]] = []
        self._trace: list[list[float]] = []
        self._trace_last_t: float | None = None
        self._eta_smoothed: float | None = None
        self._last_eta: float | None = None
        self._last_tau: float | None = None
        self._last_update: float | None = None
        self.alerts = {
            "target_reached": False,
            "cure_complete": False,
            "over_temp": False,
            "below_target": False,
        }

    def _load_history(self) -> None:
        try:
            if self.history_path.exists():
                data = json.loads(self.history_path.read_text(encoding="utf-8"))
                self.history = data if isinstance(data, list) else []
        except Exception:
            self.history = []

    def _save_history(self) -> None:
        if self.history_path is None:
            return
        try:
            self.history_path.write_text(
                json.dumps(self.history, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
