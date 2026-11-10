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
earth = dyn.celestial_body("Earth", 5.972e24, [0, 0, 0]) # mass 1
moon = dyn.celestial_body("Moon", 7.348e22, [384400000, 0, 0]) # mass 2

mu = moon.mass / (earth.mass + moon.mass)

# define a spacecraft and its initial conditions (tertiary mass)
satellite = dyn.spacecraft("Satellite", 1000, [-100000000, 10000000, 0], [0, 0, 0])

# ------------------ jacobi calculations ------------------------

def k_energy(mass, speed):
    # returns kinetic energy
    return 0.5 * mass * speed**2

def speed(state):
    # returns the directionless speed of a current state
    return np.sqrt(state[3]**2 + state[4]**2 + state[5]**2)

def p_energy(x_position, y_position):
    mass_1 = earth.mass
    mass_2 = moon.mass
    pi = mass_2 / (mass_1 + mass_2)
    sigma = np.sqrt((x_position - earth.poisiton[0])**2 + (y_position - earth.position[1])**2)
    psi = np.sqrt((x_position - moon.position[0])**2 + (y_position - moon.position[1])**2)
    # returns potential energy
    term_1 = (1-pi)/sigma
    term_2 = pi/psi
    term_3 = 1/2 * ((1-pi)*sigma**2 + pi*psi**2)
    return -term_1 - term_2 - term_3

def jacobi_constant(state):
    # returns the jacobi constant of a current state
    x, y, z, vx, vy, vz = state
    speed_val = speed(state)
    potential_energy = p_energy(x, y)
    kinetic_energy = k_energy(satellite.mass, speed_val)
    return potential_energy + kinetic_energy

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
<<<<<<< HEAD

# jacobi constant check
if jacobi_constant(state) < 0:
    print("Jacobi Constant is negative, the satellite is bound to the system.")
elif jacobi_constant(state) > 0:
    print("Jacobi Constant is positive, the satellite is unbound to the system.")
else:
    print("Jacobi Constant is zero, the satellite is at the threshold of being bound or unbound.")

if jacobi_constant(state) != jacobi_constant(state0):
    print("Jacobi Constant has changed, the simulation is not conserving energy.")
=======
>>>>>>> c128e34de81ebdeb1cdf894549f31a03ec5837d7
