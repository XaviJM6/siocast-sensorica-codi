"""Gemelo digital termico del molde de vulcanizacion (Metodologia A del informe
``reporte_prediccion_termica_cubo``).

Resuelve la conduccion de calor transitoria 3D dentro de la pieza de silicona

    dT/dt = alpha * laplaciano(T)

por DIFERENCIAS FINITAS EXPLICITAS (FDTD) sobre una malla regular del prisma
completo (Lx x Ly x Lz). Las caras en contacto con las placas intercambian calor
por una condicion de contorno de Robin (conveccion/contacto):

    flujo = h_eff * (T_placa - T_superficie)

El objetivo es, a partir de UN solo sensor (Thinex) en un punto fijo arbitrario,
estimar la temperatura del CENTRO geometrico de la pieza y predecir cuanto falta
para que ese centro alcance la temperatura objetivo (el resto del tiempo de
vulcanizacion -el curado- lo cuenta el ciclo).

Calibracion inversa (lo que pide el informe): el unico parametro libre es el
intercambio superficial, parametrizado como ``beta = h_eff / (rho * c)`` [m/s].
En cada lectura se ajusta ``beta`` por realimentacion para que el nodo del sensor
simulado siga al sensor real. El material entra solo por ``alpha = k/(rho*c)``.

Solo usa la libreria estandar para poder probarse de forma aislada (igual que
``vulcanization.py``).
"""

from __future__ import annotations

import math
from typing import Iterable

# --- Parametros por defecto ---------------------------------------------------
ALPHA_SILICONE_M2_S = 1.1e-7   # difusividad termica tipica de silicona (informe)
BETA0_M_S = 5.0e-4             # intercambio superficial inicial h_eff/(rho*c)
BETA_MIN_M_S = 1.0e-6
BETA_MAX_M_S = 5.0e-3
# El ajuste inverso de beta debe ser SUAVE: el sistema termico tiene mucha inercia
# (cambiar beta tarda en notarse en el sensor interior), asi que un control
# agresivo cada paso sobre-corrige y oscila. Se escala por dt (cadencia-independiente),
# se ignora el ruido sub-grado (banda muerta) y se acota el cambio por paso.
BETA_GAIN_PER_C_S = 0.004      # ganancia del inverso, por (grado * segundo)
BETA_DEADBAND_C = 0.4          # residuos menores no mueven beta (anti-deriva)
BETA_MAX_DLN_PER_STEP = 0.05   # |d(ln beta)| maximo por iteracion
TARGET_DX_MM = 5.0             # tamano de celda objetivo
MAX_NODES_PER_AXIS = 11        # tope de nodos por eje (coste acotado)
CFL_SAFETY = 0.5               # factor de seguridad del paso explicito (von Neumann)
PROJECTION_MAX_S = 48 * 3600.0  # tope de la proyeccion hacia el futuro


def _odd_node_count(length_m: float, target_dx_m: float) -> int:
    """Numero de nodos IMPAR (para que exista nodo central exacto) y acotado."""
    if length_m <= 0:
        return 3
    n = int(round(length_m / target_dx_m)) + 1
    n = max(3, min(MAX_NODES_PER_AXIS, n))
    if n % 2 == 0:
        n += 1
    return min(n, MAX_NODES_PER_AXIS if MAX_NODES_PER_AXIS % 2 == 1 else MAX_NODES_PER_AXIS - 1)


class ThermalTwin:
    """Gemelo digital FDTD del prisma de silicona.

    Coordenadas en milimetros referidas a una esquina (0..L); el centro
    geometrico es (Lx/2, Ly/2, Lz/2). El sensor se ubica en (x_s, y_s, z_s).
    """

    def __init__(
        self,
        lx_mm: float,
        ly_mm: float,
        lz_mm: float,
        sensor_x_mm: float,
        sensor_y_mm: float,
        sensor_z_mm: float,
        alpha: float = ALPHA_SILICONE_M2_S,
        beta0: float = BETA0_M_S,
        target_dx_mm: float = TARGET_DX_MM,
        beta_gain: float = BETA_GAIN_PER_C_S,
        beta_bounds: tuple[float, float] = (BETA_MIN_M_S, BETA_MAX_M_S),
    ) -> None:
        self.lx = lx_mm / 1000.0
        self.ly = ly_mm / 1000.0
        self.lz = lz_mm / 1000.0
        if min(self.lx, self.ly, self.lz) <= 0:
            raise ValueError("Las dimensiones del molde deben ser positivas")
        self.alpha = float(alpha)
        self.beta = float(beta0)
        self.beta_gain = float(beta_gain)
        self.beta_min, self.beta_max = beta_bounds

        dx_target = target_dx_mm / 1000.0
        self.nx = _odd_node_count(self.lx, dx_target)
        self.ny = _odd_node_count(self.ly, dx_target)
        self.nz = _odd_node_count(self.lz, dx_target)
        self.dx = self.lx / (self.nx - 1)
        self.dy = self.ly / (self.ny - 1)
        self.dz = self.lz / (self.nz - 1)

        self._build_topology()

        # Indices del centro (malla impar -> nodo central exacto) y del sensor.
        self.center_idx = self._node_index(self.nx // 2, self.ny // 2, self.nz // 2)
        self.sensor_idx = self._nearest_index(
            sensor_x_mm / 1000.0, sensor_y_mm / 1000.0, sensor_z_mm / 1000.0
        )

        self.t0: float | None = None
        self.T: list[float] = [0.0] * (self.nx * self.ny * self.nz)

    # -- Construccion de la malla --------------------------------------------
    def _node_index(self, i: int, j: int, k: int) -> int:
        return i + self.nx * (j + self.ny * k)

    def _nearest_index(self, x: float, y: float, z: float) -> int:
        i = min(self.nx - 1, max(0, int(round(x / self.dx))))
        j = min(self.ny - 1, max(0, int(round(y / self.dy))))
        k = min(self.nz - 1, max(0, int(round(z / self.dz))))
        return self._node_index(i, j, k)

    def _build_topology(self) -> None:
        """Precalcula, por nodo: vecinos con su coeficiente de conduccion (ya
        multiplicado por alpha) y la geometria de conveccion de las caras de
        contorno. Usa un balance por volumen finito (las celdas de borde valen
        medio paso), lo que trata caras/aristas/esquinas automaticamente.
        """
        nx, ny, nz = self.nx, self.ny, self.nz
        dx, dy, dz = self.dx, self.dy, self.dz
        n = nx * ny * nz

        self._nbrs: list[list[int]] = [[] for _ in range(n)]
        self._acond: list[list[float]] = [[] for _ in range(n)]  # alpha * A/(d*V)
        self._bgeom: list[float] = [0.0] * n                     # sum A/V de caras de borde
        self._sum_acond: list[float] = [0.0] * n                 # para estabilidad

        for k in range(nz):
            ez = dz if 0 < k < nz - 1 else dz / 2.0
            for j in range(ny):
                ey = dy if 0 < j < ny - 1 else dy / 2.0
                for i in range(nx):
                    ex = dx if 0 < i < nx - 1 else dx / 2.0
                    p = self._node_index(i, j, k)
                    vol = ex * ey * ez
                    # (vecino?, area perpendicular, distancia, hay borde en esa direccion)
                    dirs = (
                        (i - 1 >= 0, self._node_index(i - 1, j, k) if i > 0 else -1, ey * ez, dx, i == 0),
                        (i + 1 <= nx - 1, self._node_index(i + 1, j, k) if i < nx - 1 else -1, ey * ez, dx, i == nx - 1),
                        (j - 1 >= 0, self._node_index(i, j - 1, k) if j > 0 else -1, ex * ez, dy, j == 0),
                        (j + 1 <= ny - 1, self._node_index(i, j + 1, k) if j < ny - 1 else -1, ex * ez, dy, j == ny - 1),
                        (k - 1 >= 0, self._node_index(i, j, k - 1) if k > 0 else -1, ex * ey, dz, k == 0),
                        (k + 1 <= nz - 1, self._node_index(i, j, k + 1) if k < nz - 1 else -1, ex * ey, dz, k == nz - 1),
                    )
                    for has_nbr, nbr, area, dist, is_border in dirs:
                        if has_nbr:
                            coeff = self.alpha * area / (dist * vol)
                            self._nbrs[p].append(nbr)
                            self._acond[p].append(coeff)
                            self._sum_acond[p] += coeff
                        if is_border:
                            # Cara externa: intercambio convectivo con la placa.
                            self._bgeom[p] += area / vol

    # -- Ciclo de vida --------------------------------------------------------
    def reset(self, t0: float) -> None:
        """Inicializa toda la pieza a una temperatura uniforme ``t0``."""
        self.t0 = float(t0)
        self.T = [self.t0] * len(self.T)

    @property
    def initialized(self) -> bool:
        return self.t0 is not None

    # -- Integracion temporal -------------------------------------------------
    def _dt_max(self, beta: float) -> float:
        """Paso maximo estable (explicito) dado ``beta`` (alpha ya esta en acond)."""
        max_rate = 0.0
        for p in range(len(self.T)):
            rate = self._sum_acond[p] + beta * self._bgeom[p]
            if rate > max_rate:
                max_rate = rate
        if max_rate <= 0.0:
            return PROJECTION_MAX_S
        return CFL_SAFETY / max_rate

    def _step(self, T: list[float], out: list[float], dt: float, beta: float, t_plate: float) -> None:
        nbrs = self._nbrs
        acond = self._acond
        bgeom = self._bgeom
        for p in range(len(T)):
            tp = T[p]
            acc = 0.0
            np_ = nbrs[p]
            ac = acond[p]
            for idx in range(len(np_)):
                acc += ac[idx] * (T[np_[idx]] - tp)
            acc += beta * bgeom[p] * (t_plate - tp)
            out[p] = tp + dt * acc

    def _advance(self, T: list[float], total_dt: float, beta: float, t_plate: float) -> list[float]:
        """Avanza ``T`` un tiempo ``total_dt`` subdividiendo en pasos estables.

        Hace ping-pong entre ``T`` y un buffer auxiliar; devuelve el buffer que
        contiene el resultado final (el llamante reasigna su referencia).
        """
        if total_dt <= 0.0:
            return T
        dt_max = self._dt_max(beta)
        scratch = [0.0] * len(T)
        remaining = total_dt
        while remaining > 1e-12:
            dt = dt_max if remaining > dt_max else remaining
            self._step(T, scratch, dt, beta, t_plate)
            T, scratch = scratch, T
            remaining -= dt
        return T

    # -- API de uso -----------------------------------------------------------
    def update(self, measured_temp: float, t_plate: float, dt: float) -> tuple[float, float]:
        """Avanza el gemelo ``dt`` segundos, ajusta ``beta`` al sensor real y
        devuelve ``(temp_centro, temp_sensor_simulado)``.
        """
        if not self.initialized:
            self.reset(measured_temp)
        if dt > 0.0:
            self.T = self._advance(self.T, dt, self.beta, t_plate)
        sim_sensor = self.T[self.sensor_idx]
        # Ajuste inverso de beta: si el sensor real va por delante del simulado,
        # hace falta mas intercambio superficial (beta mayor), y viceversa. Suave
        # y escalado por dt para no oscilar; banda muerta para no derivar con ruido.
        err = measured_temp - sim_sensor
        if dt > 0.0 and abs(err) > BETA_DEADBAND_C:
            dln = self.beta_gain * err * dt
            dln = min(BETA_MAX_DLN_PER_STEP, max(-BETA_MAX_DLN_PER_STEP, dln))
            self.beta = min(self.beta_max, max(self.beta_min, self.beta * math.exp(dln)))
        return self.T[self.center_idx], sim_sensor

    @property
    def center_temp(self) -> float | None:
        return self.T[self.center_idx] if self.initialized else None

    def predict_eta_to_center_target(self, target_c: float, t_plate: float) -> float | None:
        """Segundos hasta que el CENTRO alcance ``target_c`` proyectando con la
        ``beta`` actual y ``t_plate`` constante. Devuelve 0 si ya se alcanzo y
        None si es inalcanzable (placa por debajo del objetivo)."""
        if not self.initialized:
            return None
        center = self.T[self.center_idx]
        if center >= target_c:
            return 0.0
        # En estado estacionario toda la pieza tiende a la placa: si la placa no
        # supera el objetivo, el centro nunca lo alcanzara.
        if t_plate <= target_c:
            return None
        T = list(self.T)
        dt_max = self._dt_max(self.beta)
        scratch = [0.0] * len(T)
        elapsed = 0.0
        while elapsed < PROJECTION_MAX_S:
            self._step(T, scratch, dt_max, self.beta, t_plate)
            T, scratch = scratch, T
            elapsed += dt_max
            if T[self.center_idx] >= target_c:
                return round(elapsed, 1)
        return None

    # -- Introspeccion (tests / depuracion) ----------------------------------
    def node_temp(self, i: int, j: int, k: int) -> float:
        return self.T[self._node_index(i, j, k)]

    def grid_shape(self) -> tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)


def slab_center_theta(fourier_number: float, n_terms: int = 50) -> float:
    """Temperatura adimensional del plano medio de una placa con superficies a
    temperatura fija (Dirichlet), por serie de Fourier. Util para validar el
    solver en el limite de conveccion fuerte. Fo = alpha*t/(L/2)^2.
    """
    if fourier_number <= 0:
        return 1.0
    theta = 0.0
    for n in range(n_terms):
        lam = (2 * n + 1) * math.pi / 2.0
        theta += (4.0 / ((2 * n + 1) * math.pi)) * ((-1) ** n) * math.exp(-(lam ** 2) * fourier_number)
    return theta


def cube_center_theta(fourier_numbers: Iterable[float]) -> float:
    """Centro de un prisma como producto de soluciones 1D (informe, seccion 3)."""
    theta = 1.0
    for fo in fourier_numbers:
        theta *= slab_center_theta(fo)
    return theta
