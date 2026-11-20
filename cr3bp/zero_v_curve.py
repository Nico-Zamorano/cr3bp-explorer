# This file will define the functions to find the zero velocity curves of the system.
# These function will then be used in run.py to visualize the zero velocity curves of the system.

import numpy as np
import matplotlib.pyplot as plt

import dynamics as dyn


# ---------------------------------------------------------------------------
# Converting between your J and the "standard" Jacobi constant C in textbooks
# ---------------------------------------------------------------------------
# The standard form is C = x^2 + y^2 + 2(1-mu)/r1 + 2 mu/r2 - v^2.
# Your J = 1/2 v^2 + U includes the constant 1/2 mu(1-mu) in its centrifugal term,
# so  C = -2J - mu(1-mu).

def C_from_J(J):
    return -2 * J - dyn.mu * (1 - dyn.mu)


def J_from_C(C):
    return -(C + dyn.mu * (1 - dyn.mu)) / 2


# ---------------------------------------------------------------------------
# Potential on a grid (vectorized: no loops)
# ---------------------------------------------------------------------------
def potential_on_grid(X, Y):
    # changes potential energy function to only take x and y inputs. allows it to be called on grid points
    with np.errstate(divide="ignore", invalid="ignore"):
        return dyn.potential_energy([X, Y, np.zeros_like(X)])


class zero_velocity_curves:
    def __init__(self, jacobi_constant, extent=1.6, n=800):
        self.jacobi_constant = jacobi_constant
        axis = np.linspace(-extent, extent, n)
        self.X, self.Y = np.meshgrid(axis, axis)
        self.U = potential_on_grid(self.X, self.Y)

    @classmethod
    def from_state(cls, state, **kwargs):
        # build velocity curves with given state and jacobi constant
        return cls(dyn.jacobi_constant(state), **kwargs)

    def forbidden_mask(self):
        # returns true wherever the satellite is forbidden to be (-KE)
        return self.U > self.jacobi_constant

    def plot(self, ax=None, show_primaries=True):
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))

        U = np.ma.masked_invalid(self.U)
        mask = self.forbidden_mask().astype(float)

        ax.contourf(self.X, self.Y, mask, levels=[0.5, 1.5], colors=["lightgray"])
        ax.contour(self.X, self.Y, U, levels=[self.jacobi_constant],
                   colors="black", linewidths=1.0)

        if show_primaries:
            ax.scatter([-dyn.mu], [0], c="deepskyblue", s=60, zorder=5, label="Earth")
            ax.scatter([1 - dyn.mu], [0], c="dimgray", s=25, zorder=5, label="Moon")

        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"J = {self.jacobi_constant:.4f}   (C = {C_from_J(self.jacobi_constant):.4f})")
        return ax



# Example: runs only when you execute this file directly
if __name__ == "__main__":
    # Standard Earth-Moon values: C_L1 ~ 3.188, C_L2 ~ 3.172, C_L3 ~ 3.012
    C_values = [3.19, 3.17, 3.01]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, C in zip(axes, C_values):
        zero_velocity_curves(J_from_C(C)).plot(ax)
    axes[0].legend(loc="upper right")
    fig.suptitle("Gray = forbidden region (U > J). Black = zero-velocity curve.")
    plt.tight_layout()
    plt.show()