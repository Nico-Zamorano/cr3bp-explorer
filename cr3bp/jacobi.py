print("Hello Jacobi!")

# This file is more determining and checking the Jacobi constant of the 3 body system

# dynamics are imported from dynamics.py

from turtle import update

import dynamics as dyn
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# some constants, easier than writing dyn.G/c
G = 6.67430e-11  # gravitational constant in m^3 kg
c = 299792458  # speed of light in m/s

# planet definitions
earth = dyn.celestial_body("Earth", 5.972e24, [0, 0, 0])
moon = dyn.celestial_body("Moon", 7.348e22, [384400000, 0, 0])

mu = moon.mass / (earth.mass + moon.mass)

# define a spacecraft and its initial conditions
satellite = dyn.spacecraft("Satellite", 1000, [-100000000, 10000000, 0], [0, 0, 0])

# ------------------ jacobi calculations ------------------------

def k_energy(mass, speed):
    # returns kinetic energy
    return 0.5 * mass * speed**2

def speed(state):
    # returns the directionless speed of a current state
    return np.sqrt(state[3]**2 + state[4]**2 + state[5]**2)

def p_energy(idk):
    return 1 + 1


# animate trajectory

# initial conditions
state0 = satellite.state
state = list(state0)
print("Initial state:", state)
if state[3] and state [4] and state[5] == 0:
    print("Stars at Rest (Unrealstic)")
dt = 0.005
xsat, ysat = [dyn.m_to_units(state[0])], [dyn.m_to_units(state[1])]

# plotting
fig, ax = plt.subplots()
ax.set_xlim(-50, 50)
ax.set_ylim(-50, 50)
ax.set_facecolor("black")
ax.set_aspect('equal')
ax.scatter([0, dyn.m_to_units(384400000)], [0, 0], c='white', s=40, zorder=5)
line, = ax.plot(xsat, ysat, lw=1)

anim = FuncAnimation(fig, dyn.update, frames=2000, interval=20, blit=False)
plt.show()