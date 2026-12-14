# this file generates the zero velocity curve background for the website,
# built on the project's own modules instead of re-deriving the physics

# it exports a single SVG file, cr3bp_bg.svg, which is then used as a background image for the website

import numpy as np
import matplotlib.pyplot as plt

import dynamics as dyn
import zero_v_curve as zvc
import lagrange as lgr

# exaggerated mass parameter for clear visual balance across the screen
# (Use mu = 0.01215 for true Earth-Moon proportions)
MU = 0.08
dyn.mu = MU   # dynamics.py reads this value in every function, so everything below uses MU

# spatial grid in the rotating synodic frame
x = np.linspace(-1.7, 1.7, 1000)
y = np.linspace(-1.1, 1.1, 1000)
X, Y = np.meshgrid(x, y)

# potential on the grid from zero_v_curve; the website plot uses Omega = C / 2
U = zvc.potential_on_grid(X, Y)
Omega = zvc.C_from_J(U) / 2

# lagrange points from lagrange.py. Two bodies with masses (1 - MU) and MU give a mass ratio of MU
m1 = dyn.celestial_body("m1", 1 - MU, [0, 0, 0])
m2 = dyn.celestial_body("m2", MU, [1, 0, 0])
pts = lgr.lagrange_points(m1, m2).all_points()

L1_x, L2_x, L3_x = pts["L1"][0], pts["L2"][0], pts["L3"][0]
L4_x, L4_y = pts["L4"]
L5_x, L5_y = pts["L5"]

# calculate critical Omega values at L1, L2, L3 to ensure contour lines hit the pinch points
def get_omega(px, py=0.0):
    J_rest = dyn.jacobi_constant(np.array([px, py, 0.0, 0.0, 0.0, 0.0]))   # at rest, J = U
    return zvc.C_from_J(J_rest) / 2

omega_L1 = get_omega(L1_x)
omega_L2 = get_omega(L2_x)
omega_L3 = get_omega(L3_x)
omega_L4 = get_omega(L4_x, L4_y)

# create tightly spaced contour levels around the critical thresholds
levels = np.unique(np.concatenate([
    np.linspace(omega_L4 + 0.005, omega_L3 - 0.01, 6),
    [omega_L3, omega_L2, omega_L1],
    np.linspace(omega_L2 + 0.02, omega_L1 + 0.35, 10)
]))

# plot setup (borderless, transparent)
fig, ax = plt.subplots(figsize=(16, 10), dpi=300)
fig.patch.set_alpha(0.0)
ax.set_facecolor('none')

# draw Zero-Velocity Contours
ax.contour(X, Y, Omega, levels=levels, colors='#38bdf8', linewidths=0.8, alpha=0.22)

# highlight critical L1/L2 bottleneck contours slightly brighter
ax.contour(X, Y, Omega, levels=[omega_L2, omega_L1], colors='#7dd3fc', linewidths=1.2, alpha=0.35)

# plot Primaries (m1, m2)
ax.scatter([-dyn.mu, 1 - dyn.mu], [0, 0], s=[90, 35], color='#38bdf8', alpha=0.45, zorder=5)
ax.scatter([-dyn.mu, 1 - dyn.mu], [0, 0], s=[260, 110], color='#38bdf8', alpha=0.12, zorder=4)

# plot Lagrange Points (L1 - L5) as subtle crosshairs
L_pts_x = [L1_x, L2_x, L3_x, L4_x, L5_x]
L_pts_y = [0, 0, 0, L4_y, L5_y]
ax.scatter(L_pts_x, L_pts_y, marker='+', s=45, linewidths=0.9, color='#fbbf24', alpha=0.4, zorder=6)

# remove all axes, padding, and margins
ax.set_xlim(-1.65, 1.65)
ax.set_ylim(-1.05, 1.05)
ax.set_aspect('equal')
ax.axis('off')
plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

plt.savefig('cr3bp_bg.svg', format='svg', transparent=True, bbox_inches='tight', pad_inches=0)
print("Saved cr3bp_bg.svg")
