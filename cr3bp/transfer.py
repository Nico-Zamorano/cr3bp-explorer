# this file applys the previous files to a real mission/goal, a transfer orbit.

# imports

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from matplotlib.animation import FuncAnimation, FFMpegWriter
import imageio_ffmpeg

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

import dynamics as dyn
import zero_v_curve as zvc
import lagrange as lgr

# --------------- adjustable settings -----------------

DT = 0.0025             # DOP853 step (nondimensional). Smaller = more accurate
SAMPLES_PER_FRAME = 2   # Number of simulated points to plot per frame of the animation
INTERVAL_MS = 20        # delay between frames (20 ms = 50 fps)
T_MAX = 60.0            # stop after this much simulated time
JACOBI_TOL = 1e-9       # relative drift that counts as "constant broke"
ESCAPE_RADIUS = 5.0     # stop if the satellite gets this far from the barycentre
N_ORBITS = 2            # Number of orbits before transfer
DV = 3154.2             # new velocty of sattelite after burn step (m/s)
T_POST = 9              # time to simulate after the burn (nondimensional)
FPS = 30                # video frame rate
HOLD_SECONDS = 3        # freeze on the final frame

# ---------------  Satellite and initial conditions  -------------------

# inital conditions will be altered by the circular orbit function which puts it in Low Earth Orbit (LEO)

initial_x = -6_571_000.0 # metres from Earth
initial_y = 0.0  # metres from Earth
initial_z = 0.0  # metres from Earth

initial_velocity_x = 0.0 # m/s
initial_velocity_y = 0.0 # m/s
initial_velocity_z = 0.0 # m/s 

satellite = dyn.spacecraft("Satellite", 1000, [initial_x, initial_y, initial_z], [initial_velocity_x, initial_velocity_y, initial_velocity_z])

# define initial orbit as LEO
state = dyn.earth_circular_orbit_state(satellite.position)

t = 0.0
J0 = dyn.jacobi_constant(state)
 
running = True
stop_reason = "window closed"
first_break_time = None

# collision helper functions
def hit_earth(t, y): return dyn.distances(y)[0] - dyn.R_EARTH_ND
def hit_moon(t, y):  return dyn.distances(y)[1] - dyn.R_MOON_ND
hit_earth.terminal = True
hit_moon.terminal = True


# define right hand side of the equation of motion equations
def rhs(t, y):
    return dyn.equations_of_motion(y)

def simulate():
    # pre compute the simulation so the update function can index over the results (running DOP853 by frame scheduling would brick fast)

    stop_reason = "time limit reached"

    # LEO phase: a whole number of orbits, so the burn lands on the side opposite of the moon
    period = 0.01413
    t_leo = N_ORBITS * period
    sol_LEO = solve_ivp(rhs, (0, t_leo), state, method="DOP853",
                        t_eval=np.linspace(0, t_leo, 400),
                        rtol=1e-12, atol=1e-12, events=[hit_earth, hit_moon])
    if sol_LEO.status == 1:          # collided or escaped during the coast
        running = False
        stop_reason = "collision or escape during LEO phase"

    # time of the instant when velocity is added
    t_burn = sol_LEO.t[-1]

    # state of the satellite just before the burn
    state_burn = sol_LEO.y[:, -1]

    # the burn: instantaneous impulse burn
    pos   = state_burn[:3]
    v_rot = state_burn[3:6]

    # turn rotational velocity into inertial velocity
    v_inertial = v_rot + np.array([-pos[1], pos[0], 0.0])  

    # find direction of motion of sattelite in order to add velocity tangent to orbit apth
    direction  = v_inertial / np.linalg.norm(v_inertial)    

    state_after = state_burn.copy()

    # add the velocity
    state_after[3:6] = v_rot + (DV / dyn.VEL_UNIT) * direction

    # then set new Jacobi Constant after the burn
    NEW_J0 = dyn.jacobi_constant(state_after)

    # one free-flight phase after the burn
    sol_post = solve_ivp(rhs, (t_burn, t_burn + T_POST), state_after, method="DOP853",
                         t_eval=np.linspace(t_burn, t_burn + T_POST, 2000),
                         rtol=1e-12, atol=1e-12, events=[hit_earth, hit_moon])

    # concatenate t and y (skip the first post-burn point), then return everything
    t_hist = np.concatenate((sol_LEO.t, sol_post.t[0:]))
    y_hist = np.concatenate((sol_LEO.y, sol_post.y[:, 0:]), axis=1)

    if np.linalg.norm(state[:3]) > ESCAPE_RADIUS:
                stop_reason = "escaped the system"

    n_leo = sol_LEO.t.size

    return t_hist, y_hist, t_burn, NEW_J0, stop_reason, n_leo
    

# function that displays the plots
def main():

    t_arr, Y, t_burn, NEW_J0, stop_reason, n_leo = simulate()
    x, y = Y[0], Y[1]
    N = t_arr.size
    speed = np.sqrt(Y[3]**2 + Y[4]**2 + Y[5]**2)        # rotating-frame speed (nondimensional)

    # Jacobi constant at every stored point; the reference switches at the burn
    J = np.array([dyn.jacobi_constant(Y[:, k]) for k in range(N)])
    J_ref = np.where(np.arange(N) < n_leo, J0, NEW_J0)
    drift = np.abs(J - J_ref) / np.abs(J_ref)
    C = zvc.C_from_J(J)

    simulation_results = simulate()
    t_hist, y_hist, t_burn, NEW_J0, stop_reason, n_leo = simulation_results

    print("Initial state (nondimensional):", np.round(state, 6))
    if not np.any(state[3:]):
        print("Starts at rest in the rotating frame (unrealistic).")
 
    fig, ((ax, ax_j), (ax_zvc_lgr, ax_numPanel)) = plt.subplots(2, 2, figsize=(16, 8))
 
    # main trajectory panel
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel("x (Earth-Moon distances)")
    ax.set_ylabel("y")
    ax.scatter([-dyn.mu], [0], c="deepskyblue", s=60, zorder=5, label="Earth")
    ax.scatter([1 - dyn.mu], [0], c="lightgray", s=25, zorder=5, label="Moon")
    trail, = ax.plot([], [], lw=0.8, c="orange")
    sat_dot, = ax.plot([], [], "o", c="red", ms=4, zorder=6, label="Satellite")
    ax.legend(loc="upper right")
    title = ax.set_title("")
 
    # jacobi drift panel
    ax_j.set_yscale("log")
    ax_j.set_xlim(0, t_arr[-1]) 
    ax_j.set_ylim(1e-16, 1)
    ax_j.set_xlabel("t (nondimensional)")
    ax_j.set_ylabel("|J - J0| / |J0|")
    ax_j.set_title("Jacobi constant drift (every DOP853 step)")
    ax_j.axhline(JACOBI_TOL, c="red", ls="--", lw=1, label="tolerance")
    drift_line, = ax_j.plot([], [], lw=0.8)
    ax_j.legend(loc="lower right")

    # forbidden zones and lagrange points panel
    # Draw the points on top of the zero-velocity curves
    lp = lgr.lagrange_points(dyn.earth, dyn.moon)
    def draw_zvc(burned):
        ax_zvc_lgr.clear()
        if burned:
            zvc.zero_velocity_curves(NEW_J0).plot(ax_zvc_lgr)
            lp.plot(ax_zvc_lgr)
        else:
            # finer grid, zoomed in on Earth so the bubble is visible
            zvc.zero_velocity_curves(J0, extent=0.08).plot(ax_zvc_lgr)
            ax_zvc_lgr.set_xlim(-dyn.mu - 0.06, -dyn.mu + 0.06)
            ax_zvc_lgr.set_ylim(-0.06, 0.06)
        ax_zvc_lgr.legend(loc="upper right")

    zvc_burned = [None]   # which version is currently drawn

    # numbers panel
    ax_numPanel.axis("off")
    rows = [f"{'point':<6}{'x':>9}{'y':>9}{'C':>8}"]
    for name, (px, py) in lp.all_points().items():
        Jp = dyn.jacobi_constant(np.array([px, py, 0, 0, 0, 0.0]))
        rows.append(f"{name:<6}{px:>9.4f}{py:>9.4f}{zvc.C_from_J(Jp):>8.4f}")
    rows += ["", f"Satellite  C = {zvc.C_from_J(J0):.4f}"]
    ax_numPanel.text(0.0, 0.95, "Lagrange points\n\n" + "\n".join(rows),
                     family="monospace", va="top", fontsize=11) 

    r2 = np.sqrt((x - 1 + dyn.mu)**2 + Y[1]**2 + Y[2]**2)   # distance to the Moon
    x_L1 = lp.all_points()["L1"][0]

    events = [(0, f"LEO start, C = {C[0]:.2f}"),
              (n_leo, f"BURN dv = {DV:.0f} m/s, C {C[n_leo - 1]:.2f} -> {C[n_leo]:.2f}")]

    past_L1 = x[n_leo:] > x_L1
    if past_L1.any():
        events.append((n_leo + int(np.argmax(past_L1)), f"crossed L1 (x = {x_L1:.3f})"))

    k = n_leo + int(np.argmin(r2[n_leo:]))
    if k < N - 1:        # only a real closest approach, not just the last sample
        events.append((k, f"closest Moon pass: {r2[k] * dyn.DIST / 1e3:,.0f} km from centre"))

    events.append((N - 1, f"END: {stop_reason}"))
    events.sort()

    # --- extra artists ---
    vel_arrow = ax.quiver([x[0]], [y[0]], [0.0], [0.0], angles="xy", scale_units="xy",
                          scale=1, color="cyan", width=0.005, zorder=7)
    log_text = ax_numPanel.text(0.0, 0.28, "", family="monospace", va="top", fontsize=10)
    shown = set()        # events already printed to the console

    def update(frame):
        i = min(frame * SAMPLES_PER_FRAME, N - 1)

        burned = i >= n_leo
        if burned != zvc_burned[0]:
            draw_zvc(burned)
            zvc_burned[0] = burned

        # camera: zoom on Earth during the parking orbit, then show the whole system
        if i < n_leo:
            ax.set_xlim(-dyn.mu - 0.03, -dyn.mu + 0.03)
            ax.set_ylim(-0.03, 0.03)
            arrow_len = 0.008
        else:
            ax.set_xlim(-1.5, 1.5)
            ax.set_ylim(-1.5, 1.5)
            arrow_len = 0.15

        # trajectory
        trail.set_data(x[:i + 1], y[:i + 1])
        sat_dot.set_data([x[i]], [y[i]])

        # velocity arrow: fixed length, points along the rotating-frame velocity
        vel_arrow.set_offsets([[x[i], y[i]]])
        vel_arrow.set_UVC([arrow_len * Y[3, i] / speed[i]], [arrow_len * Y[4, i] / speed[i]])

        # Jacobi drift panel
        drift_line.set_data(t_arr[:i + 1], np.maximum(drift[:i + 1], 1e-17))

        # title
        phase = "LEO coast" if i < n_leo else "transfer"
        title.set_text(f"{phase}   t = {t_arr[i] * dyn.TIME_UNIT / 86400:.2f} days   "
                       f"C = {C[i]:.3f}   speed = {speed[i] * dyn.VEL_UNIT / 1000:.2f} km/s")

        # event log: show every event that has happened so far, print each once
        lines = []
        for n, (idx, text) in enumerate(events):
            if idx <= i:
                line = f"day {t_arr[idx] * dyn.TIME_UNIT / 86400:6.2f}  {text}"
                lines.append(line)
                if n not in shown:
                    shown.add(n)
                    print(line)
        log_text.set_text("Event log\n\n" + "\n".join(lines))

        return trail, sat_dot, drift_line, vel_arrow, log_text

    n_frames = int(np.ceil((N - 1) / SAMPLES_PER_FRAME)) + 1 + HOLD_SECONDS * FPS
    print(f"Video length: {n_frames / FPS:.1f} s ({n_frames} frames)")
    
    anim = FuncAnimation(
        fig,
        update,
        frames=range(n_frames),
        interval=INTERVAL_MS,
        blit=False,
        cache_frame_data=False
        )

    plt.tight_layout()
    
    print("Starting MP4 export...", flush=True)
    
    writer = FFMpegWriter(
        fps=FPS,
        codec="libx264",
        bitrate=5000
        )
    
    anim.save(
        "transfer.mp4",
        writer=writer,
        dpi=100,
        progress_callback=lambda i, n: print(
            f"Rendering frame {i+1}/{n}",
            flush=True
            )
        )

    print("\n--- Run summary ---")
    print(f"Stopped because: {stop_reason}")
    print(f"Stored points: {N}")
    print(f"C before burn: {C[n_leo - 1]:.4f}   C after burn: {C[n_leo]:.4f}")
    print(f"Max Jacobi drift before burn: {drift[:n_leo].max():.2e}")
    print(f"Max Jacobi drift after burn:  {drift[n_leo:].max():.2e}")
    if drift.max() > JACOBI_TOL:
        print(f"Drift exceeded tolerance ({JACOBI_TOL:g}).")
    else:
        print("Jacobi constant stayed within tolerance on both sides of the burn.")
 
 
if __name__ == "__main__":
    main()



