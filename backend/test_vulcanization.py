"""Tests del ciclo de vulcanizacion (VulcanizationCycle).

Se ejecutan con un reloj inyectado y una curva termica sintetica de primer orden,
sin hardware ni dependencias externas. Lanzar con:  python backend/test_vulcanization.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vulcanization import VulcanizationCycle  # noqa: E402
from thermal_twin import ThermalTwin  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def first_order_temp(t: float, t0: float, plate: float, tau: float) -> float:
    return plate - (plate - t0) * math.exp(-t / tau)


def test_eta_prediction_accuracy() -> None:
    """Con datos noiseless, la ETA debe coincidir con el tiempo real al objetivo."""
    clock = FakeClock()
    cycle = VulcanizationCycle(history_path=None, clock=clock)
    plate, target, t0, tau = 140.0, 120.0, 25.0, 100.0
    assert cycle.configure(target_c=target, plate_c=plate, cure_minutes=1.0)
    assert cycle.start()

    # tiempo real teorico hasta el objetivo
    t_target_true = tau * math.log((plate - t0) / (plate - target))

    dt = 2.0
    checked = False
    while clock.t < t_target_true - dt:
        clock.advance(dt)
        temp = first_order_temp(clock.t, t0, plate, tau)
        snap = cycle.update(temp)
        # comprueba la ETA en mitad del calentamiento, con suficientes muestras.
        # tau (estimador base) debe ser exacto con datos noiseless; la ETA mostrada
        # arrastra el retardo conocido del suavizado EMA (~(1-a)/a * paso ~ 5 s).
        if 40.0 <= clock.t <= 60.0 and snap["eta_to_target_s"] is not None:
            eta = snap["eta_to_target_s"]
            true_remaining = t_target_true - clock.t
            assert abs(snap["tau_s"] - tau) <= 1.0, f"tau {snap['tau_s']} vs {tau}"
            assert abs(eta - true_remaining) <= 8.0, (
                f"ETA {eta} vs real {true_remaining:.1f} en t={clock.t}"
            )
            checked = True
    assert checked, "no se llego a verificar la ETA en la ventana esperada"
    print("OK test_eta_prediction_accuracy")


def test_state_machine_and_history() -> None:
    """heating -> curing -> done, con cuenta de curado e historico."""
    clock = FakeClock()
    cycle = VulcanizationCycle(history_path=None, clock=clock)
    plate, target, t0, tau = 135.0, 120.0, 25.0, 60.0
    cure_minutes = 0.5  # 30 s de curado
    assert cycle.configure(target_c=target, plate_c=plate, cure_minutes=cure_minutes)
    assert cycle.start()
    assert cycle.state == "heating"

    dt = 1.0
    saw_curing = False
    guard = 0
    while cycle.state != "done" and guard < 100000:
        guard += 1
        clock.advance(dt)
        temp = first_order_temp(clock.t, t0, plate, tau)
        snap = cycle.update(temp)
        if cycle.state == "curing":
            saw_curing = True

    assert saw_curing, "nunca paso por curing"
    assert cycle.state == "done", f"estado final {cycle.state}"
    assert len(cycle.history) == 1
    rec = cycle.history[0]
    assert rec["target_c"] == target and rec["plate_c"] == plate
    assert rec["peak_c"] >= target
    assert rec["duration_s"] > cure_minutes * 60.0  # calentamiento + curado
    # la cuenta de curado debe ser ~ los minutos pedidos
    assert abs(cycle.cure_accumulated_s - cure_minutes * 60.0) <= 2.0
    print("OK test_state_machine_and_history")


def test_twin_governs_by_center() -> None:
    """Con geometria configurada, el gemelo gobierna el ciclo por el CENTRO: la
    transicion a curado ocurre cuando el centro (que va por detras del sensor)
    cruza el objetivo, no cuando lo cruza el sensor."""
    clock = FakeClock()
    cycle = VulcanizationCycle(history_path=None, clock=clock)
    geometry = {
        "lx_mm": 30.0, "ly_mm": 30.0, "lz_mm": 30.0,
        "sensor_x_mm": 7.5, "sensor_y_mm": 15.0, "sensor_z_mm": 15.0,
    }
    plate, target = 150.0, 120.0
    assert cycle.configure(target, plate, 0.2, geometry=geometry)
    assert cycle.start()
    assert cycle.twin is not None, "el gemelo no se construyo"

    # "Verdad" fisica: un gemelo independiente genera la lectura del sensor real.
    truth = ThermalTwin(
        geometry["lx_mm"], geometry["ly_mm"], geometry["lz_mm"],
        geometry["sensor_x_mm"], geometry["sensor_y_mm"], geometry["sensor_z_mm"],
    )
    truth.reset(25.0)
    beta_true = 4.0e-4

    dt = 2.0
    sensor_crossed_at = None
    center_crossed_at = None
    guard = 0
    while cycle.state != "done" and guard < 100000:
        guard += 1
        clock.advance(dt)
        truth.T = truth._advance(truth.T, dt, beta_true, plate)
        sensor_reading = truth.T[truth.sensor_idx]
        snap = cycle.update(sensor_reading)
        if sensor_crossed_at is None and sensor_reading >= target:
            sensor_crossed_at = clock.t
        if center_crossed_at is None and snap["center_c"] is not None and snap["center_c"] >= target:
            center_crossed_at = clock.t
        if cycle.state == "curing":
            assert snap["center_c"] >= target - 0.5  # el centro alcanzo el objetivo
            break

    assert cycle.twin is not None
    assert center_crossed_at is not None, "el centro nunca alcanzo el objetivo"
    assert sensor_crossed_at is not None
    # El centro va por DETRAS del sensor: cruza el objetivo mas tarde.
    assert center_crossed_at > sensor_crossed_at, (
        f"centro@{center_crossed_at} deberia ir por detras del sensor@{sensor_crossed_at}"
    )
    print(
        f"OK test_twin_governs_by_center (sensor cruzo@{sensor_crossed_at:.0f}s, "
        f"centro@{center_crossed_at:.0f}s)"
    )


def test_configure_validation() -> None:
    cycle = VulcanizationCycle(history_path=None, clock=FakeClock())
    assert not cycle.configure(target_c="x", plate_c=150, cure_minutes=10)  # no numerico
    assert cycle.error
    assert not cycle.configure(target_c=120, plate_c=150, cure_minutes=-1)  # curado negativo
    assert not cycle.start()  # sin configurar valido
    # La temperatura de placas es libre: plate<=target ahora se permite.
    assert cycle.configure(target_c=130, plate_c=120, cure_minutes=10)
    assert cycle.configure(target_c=120, plate_c=150, cure_minutes=10)
    assert cycle.start()
    print("OK test_configure_validation")


def test_commands_and_history_file(tmp_path: Path) -> None:
    history_file = tmp_path / "cycle_history.json"
    clock = FakeClock()
    cycle = VulcanizationCycle(history_path=history_file, clock=clock)
    # comando combinado configure+start
    resp = cycle.handle_command(
        {"type": "start_cycle", "target_c": 120, "plate_c": 135, "cure_minutes": 0.1}
    )
    assert resp == {"cycle_ack": "started"}
    assert cycle.state == "heating"
    # llevarlo a done
    dt = 1.0
    guard = 0
    while cycle.state != "done" and guard < 100000:
        guard += 1
        clock.advance(dt)
        cycle.update(first_order_temp(clock.t, 25.0, 135.0, 50.0))
    assert history_file.exists(), "no se persistio el historico"
    # un ciclo nuevo lee el historico previo del fichero
    cycle2 = VulcanizationCycle(history_path=history_file, clock=FakeClock())
    assert len(cycle2.history) == 1
    hist_resp = cycle2.handle_command({"type": "get_history"})
    assert hist_resp is not None and len(hist_resp["cycle_history"]) == 1
    print("OK test_commands_and_history_file")


if __name__ == "__main__":
    import tempfile

    test_eta_prediction_accuracy()
    test_state_machine_and_history()
    test_twin_governs_by_center()
    test_configure_validation()
    with tempfile.TemporaryDirectory() as d:
        test_commands_and_history_file(Path(d))
    print("\nTODOS LOS TESTS OK")
