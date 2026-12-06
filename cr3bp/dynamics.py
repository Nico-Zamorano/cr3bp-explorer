# These will be the dynamic equations that describe the Circular Restricted 3 Body Problem (CR3BP).
# It will also include any helper functions and classes involving mathematical calculations for the
# python files.

# imports
import numpy as np
from scipy.integrate import solve_ivp

# some constants
G = 6.67430e-11  # gravitational constant in m^3 kg
c = 299792458  # speed of light in m/s

# class definitions for celestial bodies and spacecraft
class celestial_body:
    def __init__(self, name, mass, position, radius=0.0):
        self.name = name
        self.mass = mass
        self.position = position # a list of 3 elements representing the x, y, z coordinates of the body in meters
        self.radius = radius # meters, optional, default is 0.0

# planet definitions
earth = celestial_body("Earth", 5.972e24, [0, 0, 0], radius=6.371e6)
moon = celestial_body("Moon", 7.348e22, [384400000, 0, 0], radius=1.737e6)

# convert to dimensionless units for the CR3BP
DIST = moon.position[0] - earth.position[0]                     # m
mu = moon.mass / (earth.mass + moon.mass)
TIME_UNIT = np.sqrt(DIST**3 / (G * (earth.mass + moon.mass)))   # s per time unit
VEL_UNIT = DIST / TIME_UNIT                                     # m/s per velocity unit
 
R_EARTH_ND = earth.radius / DIST
R_MOON_ND = moon.radius / DIST


class spacecraft:
    def __init__(self, name, mass, position, velocity):
        self.name = name
        self.mass = mass            # kg (the mass-specific equations don't need it)
        self.position = position    # [x, y, z] metres, measured from Earth
        self.velocity = velocity    # [vx, vy, vz] m/s, in the ROTATING frame
        self.state = list(position) + list(velocity)   # SI state, 6 elements
 
    def state_nd(self):
        # Nondimensional rotating-frame state for the 
        # spacecraft, measured from the barycentre of the Earth-Moon system
        s = np.array(self.state, dtype=float)
        r = s[:3] / DIST
        r[0] -= mu                  # shift origin from Earth to the barycentre
        v = s[3:] / VEL_UNIT
        return np.concatenate([r, v])

def earth_circular_orbit_state(position_m):
    # Nondimensional rotating-frame state for a prograde circular orbit about
    # Earth, starting at position_m (metres, measured from Earth, in the orbital plane).
    r = np.array(position_m, dtype=float) / DIST
    r[0] -= mu
    rel = r - np.array([-mu, 0.0, 0.0])                 # position relative to Earth
    v_circ = np.sqrt((1 - mu) / np.linalg.norm(rel))
    tangent = np.array([-rel[1], rel[0], 0.0]) / np.linalg.norm(rel)
    v_inertial = v_circ * tangent
    v_rot = v_inertial - np.array([-r[1], r[0], 0.0])   # subtract omega x r, omega = +z
    return np.concatenate([r, v_rot])


# -----------------------   equations of motion + solving method for the CR3BP -------------------------------

def distances(state):
    # Distnaces from the two primary bodies (Earth and Moon) to the spacecraft
    x, y, z = state[0], state[1], state[2]
    r1 = np.sqrt((x + mu) ** 2 + y**2 + z**2)
    r2 = np.sqrt((x - 1 + mu) ** 2 + y**2 + z**2)
    return r1, r2

def equations_of_motion(state):
    x, y, z, vx, vy, vz = state
    r1, r2 = distances(state)

    # accelerations in the rotating frame
    ax = 2 * vy + x - (1 - mu) * (x + mu) / r1**3 - mu * (x - 1 + mu) / r2**3
    ay = -2 * vx + y - (1 - mu) * y / r1**3 - mu * y / r2**3
    az = -(1 - mu) * z / r1**3 - mu * z / r2**3
 
    return np.array([vx, vy, vz, ax, ay, az])

# runge-kutta solving steps (notice it is 4th order)
def rk4_step(state, dt):
    state = np.asarray(state, dtype=float)
    k1 = equations_of_motion(state)
    k2 = equations_of_motion(state + dt / 2 * k1)
    k3 = equations_of_motion(state + dt / 2 * k2)
    k4 = equations_of_motion(state + dt * k3)
    return state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

# ------------------ jacobi calculations ------------------------

def kinetic_energy(state):
    # using rotating frame velocity
    return 0.5 * (state[3] ** 2 + state[4] ** 2 + state[5] ** 2)
 
 
def potential_energy(state):
    # returns potential energy of the tertiary mass
    x, y = state[0], state[1]
    r1, r2 = distances(state)
    centrifugal = 0.5 * (x**2 + y**2) + 0.5 * mu * (1 - mu)
    return -(1 - mu) / r1 - mu / r2 - centrifugal
 
 
def jacobi_constant(state):
    return kinetic_energy(state) + potential_energy(state)

# ------------------- solve_ivp method -----------------------

# use solve_ivp using the DOP853 method
def dop853_step(state, dt, rtol=1e-12, atol=1e-12):
    # advance one fixed step dt with SciPy's adaptive DOP853 integrator, so it can be
    # compared head-to-head with rk4_step 

    # inside the step it takes as many smaller
    # internal steps as it needs to meet rtol/atol.
    sol = solve_ivp(lambda t, y: equations_of_motion(y), (0.0, dt),
                    np.asarray(state, dtype=float),
                    method="DOP853", rtol=rtol, atol=atol)
    return sol.y[:, -1]

