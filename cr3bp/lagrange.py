# this file is to dictate the lagrange points of the CR3BP system. It will define function that find
# the lagrange points of the system and return their positions in the rotating frame.

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath
from scipy.optimize import brentq # the solver

import dynamics as dyn

# at a lagrange point, the components of velocity and acceleration are zero

class lagrange_points:
    def __init__(self, body1, body2):
        # body 1 will be earth and body 2 will be moon
        self.body1 = body1
        self.body2 = body2

        # mass ratio of the smaller body: pi_2 = m2 / (m1 + m2)
        self.pi_2 = body2.mass / (body1.mass + body2.mass)

        # distance between the primaries in metres (positive), only needed if you
        # want to convert the nondimensional results back to SI
        self.r12 = body2.position[0] - body1.position[0]

        self.eq_points = self.equilateral_points()
        self.col_points = self.collinear_points()

    # L4 and L5: the equilateral points, in nondimensional units
    def equilateral_points(self):
        x = 0.5 - self.pi_2
        y = np.sqrt(3) / 2
        L4 = (x, y)
        L5 = (x, -y)
        return [L4, L5]

    # L1, L2, L3: the collinear points (on the x axis, so y = z = 0)
    def collinear_equation(self, xstar):
        """x-acceleration on the x axis at rest. Its roots are L1, L2, L3."""
        mu = self.pi_2
        first_term = xstar
        second_term = (1 - mu) / np.abs(xstar + mu) ** 3 * (xstar + mu)
        third_term = mu / np.abs(xstar - 1 + mu) ** 3 * (xstar - 1 + mu)
        return first_term - second_term - third_term

    def collinear_points(self):
        """
        The equation blows up at each primary (x = -mu and x = 1 - mu), so each root
        is bracketed away from those poles and found with brentq, which can't
        jump across a pole the way an unlucky Newton step can.
        """
        mu = self.pi_2
        eps = 1e-3
        L1 = brentq(self.collinear_equation, -mu + 0.5, 1 - mu - eps)   # between the primaries
        L2 = brentq(self.collinear_equation, 1 - mu + eps, 1.5)         # beyond the Moon
        L3 = brentq(self.collinear_equation, -1.5, -mu - eps)           # beyond the Earth
        return [(L1, 0.0), (L2, 0.0), (L3, 0.0)]

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------
    def all_points(self):
        # returns a dictionary of all the lagrange points
        L1, L2, L3 = self.col_points
        L4, L5 = self.eq_points
        return {"L1": L1, "L2": L2, "L3": L3, "L4": L4, "L5": L5}

    def acceleration_at(self, point):
        # acceleration check for a satellite at a lagrange point (should be zero or close to it)
        state = [point[0], point[1], 0.0, 0.0, 0.0, 0.0]
        return np.linalg.norm(dyn.equations_of_motion(state)[3:])

    def plot(self, ax):
        for name, (x, y) in self.all_points().items():
            ax.scatter([x], [y], c="red", s=25, zorder=6)
            ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)


# example: will only run when this file is executed directly
if __name__ == "__main__":
    from zero_v_curve import C_from_J, zero_velocity_curves, J_from_C

    lp = lagrange_points(dyn.earth, dyn.moon)

    print(f"{'point':<6}{'x':>10}{'y':>10}{'|accel|':>12}{'C':>9}")
    for name, (x, y) in lp.all_points().items():
        J = dyn.jacobi_constant(np.array([x, y, 0, 0, 0, 0.0]))
        print(f"{name:<6}{x:>10.5f}{y:>10.5f}{lp.acceleration_at((x, y)):>12.1e}{C_from_J(J):>9.4f}")

    # Draw the points on top of the zero-velocity curves
    fig, ax = plt.subplots(figsize=(7, 7))
    zero_velocity_curves(J_from_C(3.05)).plot(ax)
    lp.plot(ax)
    ax.legend(loc="upper right")
    plt.show()




