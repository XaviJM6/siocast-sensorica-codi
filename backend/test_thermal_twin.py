"""Tests del gemelo digital termico (ThermalTwin).

Sin hardware ni dependencias externas. Lanzar con:
    python backend/test_thermal_twin.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thermal_twin import ThermalTwin, cube_center_theta  # noqa: E402


def _cube(side_mm: float, sensor, **kw) -> ThermalTwin:
    return ThermalTwin(
        side_mm, side_mm, side_mm,
        sensor[0], sensor[1], sensor[2],
        **kw,
    )


def test_steady_state_reaches_plate() -> None:
    """Con placa constante en todas las caras, toda la pieza tiende a la placa."""
    twin = _cube(30.0, (15.0, 15.0, 15.0), beta0=1.0e-3)
    twin.reset(25.0)
    twin.T = twin._advance(twin.T, 6000.0, twin.beta, 150.0)
    center = twin.center_temp
    assert center is not None
    assert center >= 25.0 + 0.9 * (150.0 - 25.0), f"centro {center:.1f} no se acerco a la placa"
    assert center <= 150.0 + 1e-6, f"centro {center:.1f} supero la placa (inestable)"
    print(f"OK test_steady_state_reaches_plate (centro={center:.1f} C)")


def test_center_lags_surface() -> None:
    """En transitorio, un nodo pegado a la cara debe ir mas caliente que el centro."""
    twin = _cube(40.0, (20.0, 20.0, 20.0), beta0=1.0e-3)
    twin.reset(25.0)
    twin.T = twin._advance(twin.T, 200.0, twin.beta, 150.0)
    nx, ny, nz = twin.grid_shape()
    surface = twin.node_temp(0, ny // 2, nz // 2)   # centro de una cara
    center = twin.node_temp(nx // 2, ny // 2, nz // 2)
    assert surface > center + 1.0, f"superficie {surface:.1f} no supera al centro {center:.1f}"
    assert center > 25.0, "el centro no se calento nada"
    print(f"OK test_center_lags_surface (cara={surface:.1f} C, centro={center:.1f} C)")


def test_dirichlet_limit_vs_analytic() -> None:
    """Con intercambio superficial muy alto, la BC de Robin ~ Dirichlet y el
    centro del cubo debe seguir la solucion analitica (producto de placas)."""
    side_mm = 30.0
    twin = _cube(side_mm, (15.0, 15.0, 15.0), beta0=5.0e-3, target_dx_mm=3.0)
    t0, plate = 25.0, 150.0
    twin.reset(t0)
    fo = 0.2
    half_l = (side_mm / 1000.0) / 2.0
    t_sim = fo * half_l ** 2 / twin.alpha
    twin.T = twin._advance(twin.T, t_sim, twin.beta, plate)

    center = twin.center_temp
    theta_num = (plate - center) / (plate - t0)
    theta_ana = cube_center_theta((fo, fo, fo))
    assert abs(theta_num - theta_ana) <= 0.1, (
        f"theta numerico {theta_num:.3f} vs analitico {theta_ana:.3f}"
    )
    print(f"OK test_dirichlet_limit_vs_analytic (theta num={theta_num:.3f}, ana={theta_ana:.3f})")


def test_inverse_and_eta_recovery() -> None:
    """Un gemelo 'verdad' con beta fija genera lecturas de sensor; un gemelo
    nuevo, alimentado con esas lecturas, debe recuperar el centro y predecir la
    ETA real (valida el ajuste inverso + la proyeccion)."""
    geom = dict(side_mm=30.0, sensor=(7.5, 15.0, 15.0))
    t0, plate, target = 25.0, 150.0, 120.0
    beta_true = 3.0e-4

    truth = _cube(**geom)
    truth.reset(t0)
    dt = 2.0
    readings: list[float] = []
    centers_truth: list[float] = []
    t_cross = None
    t = 0.0
    while t < 4000.0:
        truth.T = truth._advance(truth.T, dt, beta_true, plate)
        t += dt
        readings.append(truth.T[truth.sensor_idx])
        centers_truth.append(truth.center_temp)
        if centers_truth[-1] >= target:
            t_cross = t
            break
    assert t_cross is not None, "la verdad nunca alcanzo el objetivo"

    # Gemelo nuevo (beta por defecto, debe converger a beta_true por el inverso).
    est = _cube(**geom)
    cut = int(len(readings) * 0.5)  # predice a mitad de calentamiento
    eta_pred = None
    center_est = None
    for i in range(cut):
        center_est, _ = est.update(readings[i], plate, dt)
    eta_pred = est.predict_eta_to_center_target(target, plate)
    true_remaining = t_cross - cut * dt

    assert center_est is not None and abs(center_est - centers_truth[cut - 1]) <= 3.0, (
        f"centro estimado {center_est:.1f} vs verdad {centers_truth[cut - 1]:.1f}"
    )
    assert eta_pred is not None, "no se predijo ETA"
    rel = abs(eta_pred - true_remaining) / true_remaining
    assert rel <= 0.25, (
        f"ETA {eta_pred:.0f}s vs real {true_remaining:.0f}s (error {rel:.0%})"
    )
    print(
        f"OK test_inverse_and_eta_recovery (centro est={center_est:.1f} C, "
        f"ETA pred={eta_pred:.0f}s vs real={true_remaining:.0f}s, error {rel:.0%})"
    )


def test_unreachable_returns_none() -> None:
    """Si la placa no supera el objetivo, el centro nunca lo alcanza -> None."""
    twin = _cube(30.0, (15.0, 15.0, 15.0))
    twin.reset(25.0)
    twin.update(25.0, 110.0, 1.0)
    assert twin.predict_eta_to_center_target(120.0, 110.0) is None
    print("OK test_unreachable_returns_none")


if __name__ == "__main__":
    test_steady_state_reaches_plate()
    test_center_lags_surface()
    test_dirichlet_limit_vs_analytic()
    test_inverse_and_eta_recovery()
    test_unreachable_returns_none()
    print("\nTODOS LOS TESTS DEL GEMELO OK")
