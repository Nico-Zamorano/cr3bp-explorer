# These will be the dynamic equations that describe the Circular Restricted 3 Body Problem (CR3BP)

# imports
from turtle import update

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# some constants
G = 6.67430e-11  # gravitational constant in m^3 kg
c = 299792458  # speed of light in m/s

# class definitions for celestial bodies and spacecraft
class celestial_body:
    def __init__(self, name, mass, position):
        self.name = name
        self.mass = mass
        self.position = position # a list of 3 elements representing the x, y, z coordinates of the body in meters

# planet definitions
earth = celestial_body("Earth", 5.972e24, [0, 0, 0])
moon = celestial_body("Moon", 7.348e22, [384400000, 0, 0])

mu = moon.mass / (earth.mass + moon.mass)

class spacecraft:
    def __init__(self, name, mass, position, velocity):
        self.name = name
        self.mass = mass
        self.position = position # a list of 3 elements representing the initial x, y, z coordinates of the spacecraft in meters
        self.velocity = velocity # a list of 3 elements representing the initial x, y, z components of the spacecraft's velocity in m/s
        self.state = position + velocity # a list of 6 elements representing the initial state of the spacecraft in the order [x, y, z, vx, vy, vz]

# define spacecraft and its initial conditions
satellite = spacecraft("Satellite", 1000, [-100000000, 10000000, 0], [0, 0, 0])

# -----------------------   equations of motion + solving method for the CR3BP -------------------------------

def equations_of_motion(state):
    x, y, z, vx, vy, vz = state

    # distances to the primary and secondary bodies
    r1 = np.sqrt((x + mu)**2 + y**2 + z**2)
    r2 = np.sqrt((x - 1 + mu)**2 + y**2 + z**2)

    # accelerations
    ax = 2 * vy + x - (1 - mu)*(x + mu)/r1**3 - mu*(x - 1 + mu)/r2**3
    ay = -2 * vx + y - (1 - mu)*y/r1**3 - mu*y/r2**3
    az = -(1 - mu) * z/r1**3 - mu*z/r2**3

    # return the derivatives
    return [vx, vy, vz, ax, ay, az]

# runge-kutta solving steps
def rk4_step(state, dt):
    k1 = np.array(equations_of_motion(state))
    k2 = np.array(equations_of_motion(np.array(state) + dt/2*k1))
    k3 = np.array(equations_of_motion(np.array(state) + dt/2*k2))
    k4 = np.array(equations_of_motion(np.array(state) + dt*k3))
    return list(np.array(state) + dt/6*(k1 + 2*k2 + 2*k3 + k4))

# ----------------------------------------------------------------------------------------------------------------

# animate trajectory

# animation distance conversions
# 1 unit in the simulation corresponds to 10^6 meters in reality
scale_factor = 1e7 # one hundred million meters per unit
def m_to_units(meters):
    return meters / scale_factor

# initial conditions
state0 = satellite.state
state = list(state0)
print("Initial state:", state)
dt = 0.005
xsat, ysat = [m_to_units(state[0])], [m_to_units(state[1])]

# plotting
fig, ax = plt.subplots()
ax.set_xlim(-50, 50)
ax.set_ylim(-50, 50)
ax.set_facecolor("black")
ax.set_aspect('equal')
ax.scatter([0, m_to_units(384400000)], [0, 0], c='white', s=40, zorder=5)
line, = ax.plot(xsat, ysat, lw=1)

def update(frame):
    global state
    for _ in range(5):           # 5 integration substeps per frame
        state = rk4_step(state, dt)
    xsat.append(m_to_units(state[0])); ysat.append(m_to_units(state[1]))
    line.set_data(xsat, ysat)
    return line,

anim = FuncAnimation(fig, update, frames=2000, interval=20, blit=False)
plt.show()
