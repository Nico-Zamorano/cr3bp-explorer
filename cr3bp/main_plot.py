# This file is the first checkpoint in understanding the CR3BP. It will calculate the Jacobi 
# constant and plot the trajectory of a satellite in the Earth-Moon system.

# dynamics are imported from dynamics.py
# imports
from turtle import update

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import imageio_ffmpeg

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

import dynamics as dyn
import zero_v_curve as zvc
import lagrange as lgr

# --------------- adjustable settings -----------------

DT = 0.01               # RK4 step (nondimensional). Smaller = more accurate
STEPS_PER_FRAME = 8     # RK4 steps computed between screen redraws
INTERVAL_MS = 33        # delay between frames (33 ms = 30 fps)
T_MAX = 60.0            # stop after this much simulated time
JACOBI_TOL = 1e-8       # relative drift that counts as "constant broke"
ESCAPE_RADIUS = 5.0     # stop if the satellite gets this far from the barycentre
START_MODE = "rest"     # "orbit" = circular Earth orbit, "rest" = your original

 
# ---------------  Satellite and initial conditions  -------------------

initial_x = 115_320_000.0  # metres from Earth
initial_y = 0.0    # metres from Earth
initial_z = 0.0             # metres from Earth

initial_velocity_x = 0.0 # m/s
initial_velocity_y = 1920.0 # m/s
initial_velocity_z = 0.0 # m/s 

satellite = dyn.spacecraft("Satellite", 1000, [initial_x, initial_y, initial_z], [initial_velocity_x, initial_velocity_y, initial_velocity_z])

if START_MODE == "rest":
    state0 = satellite.state_nd() 
else:
    state0 = dyn.earth_circular_orbit_state(satellite.position)
 
state = state0.copy()
t = 0.0
J0 = dyn.jacobi_constant(state0)
 
# history, recorded on EVERY RK4 step 
t_hist = [0.0]
J_hist = [J0]
drift_hist = [0.0]
x_hist = [state0[0]]
y_hist = [state0[1]]
 
running = True
stop_reason = "window closed"
first_break_time = None
 
 
def advance(n_steps):
    # take n RK4 steps, updating the jacobi constant eachs step and stopping if it breaks tolerance or the satellite hits a primary or escapes
    global state, t, running, stop_reason, first_break_time
 
    for _ in range(n_steps):
        state = dyn.rk4_step(state, DT)
        t += DT
 
        J = dyn.jacobi_constant(state)
        drift = abs(J - J0) / abs(J0)
 
        t_hist.append(t)
        J_hist.append(J)
        drift_hist.append(drift)
        x_hist.append(state[0])
        y_hist.append(state[1])
 
        if first_break_time is None and drift > JACOBI_TOL:
            first_break_time = t
            print(f"Jacobi constant broke tolerance ({JACOBI_TOL:g}) at "
                  f"t = {t:.4f} ({t * dyn.TIME_UNIT / 86400:.2f} days), drift = {drift:.2e}")

        # collision check and escape check
        r1, r2 = dyn.distances(state)
        if r1 < dyn.R_EARTH_ND:
            stop_reason = "hit the Earth"
        elif r2 < dyn.R_MOON_ND:
            stop_reason = "hit the Moon"
        elif np.linalg.norm(state[:3]) > ESCAPE_RADIUS:
            stop_reason = "escaped the system"
        elif t >= T_MAX:
            stop_reason = "reached T_MAX"
        else:
            continue
        running = False
        return False
    return True
 
 
def main():
    print("Initial state (nondimensional):", np.round(state0, 6))
    if not np.any(state0[3:]):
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
    ax_j.set_xlim(0, T_MAX)
    ax_j.set_ylim(1e-16, 1)
    ax_j.set_xlabel("t (nondimensional)")
    ax_j.set_ylabel("|J - J0| / |J0|")
    ax_j.set_title("Jacobi constant drift (every RK4 step)")
    ax_j.axhline(JACOBI_TOL, c="red", ls="--", lw=1, label="tolerance")
    drift_line, = ax_j.plot([], [], lw=0.8)
    ax_j.legend(loc="lower right")

    # forbidden zones and lagrange points panel
    # Draw the points on top of the zero-velocity curves
    lp = lgr.lagrange_points(dyn.earth, dyn.moon)
    zvc.zero_velocity_curves(J0).plot(ax_zvc_lgr)
    lp.plot(ax_zvc_lgr)
    ax_zvc_lgr.legend(loc="upper right")

    # numbers panel
    ax_numPanel.axis("off")
    rows = [f"{'point':<6}{'x':>9}{'y':>9}{'C':>8}"]
    for name, (x, y) in lp.all_points().items():
        J = dyn.jacobi_constant(np.array([x, y, 0, 0, 0, 0.0]))
        rows.append(f"{name:<6}{x:>9.4f}{y:>9.4f}{zvc.C_from_J(J):>8.4f}")
    rows += ["", f"Satellite  C = {zvc.C_from_J(J0):.4f}"]
    ax_numPanel.text(0.0, 0.95, "Lagrange points\n\n" + "\n".join(rows),
                     family="monospace", va="top", fontsize=11) 

    def update(_frame):
        if running:
            advance(STEPS_PER_FRAME)
 
        trail.set_data(x_hist, y_hist)
        sat_dot.set_data([x_hist[-1]], [y_hist[-1]])
 
        # Plot at most ~5000 points of the drift history so it stays fast
        stride = max(1, len(t_hist) // 5000)
        drift_line.set_data(t_hist[::stride],
                            np.maximum(drift_hist[::stride], 1e-17))
 
        title.set_text(f"t = {t * dyn.TIME_UNIT / 86400:.1f} days   "
                       f"J = {J_hist[-1]:.6f}   drift = {drift_hist[-1]:.1e}")
 
        if not running:
            anim.event_source.stop()
        return trail, sat_dot, drift_line

    n_steps = int(np.ceil(T_MAX / DT))
    n_frames = int(np.ceil(n_steps / STEPS_PER_FRAME))

    print(f"Total integration steps: {n_steps}")
    print(f"Maximum animation frames: {n_frames}")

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
        fps=30,
        codec="libx264",
        bitrate=5000
        )

    anim.save(
        "altered-time-step.mp4",
        writer=writer,
        dpi=100,
        progress_callback=lambda i, n: print(
            f"Rendering frame {i+1}/{n}",
            flush=True
            )
        )

    print("MP4 successfully saved!", flush=True)
 
    print("\n--- Run summary ---")
    print(f"Stopped because: {stop_reason}")
    print(f"Steps taken: {len(t_hist) - 1}")
    print(f"Initial J: {J0:.10f}")
    print(f"Final J:   {J_hist[-1]:.10f}")
    print(f"Max relative drift: {max(drift_hist):.2e}")
    if first_break_time is None: 
        print("Jacobi constant stayed within tolerance the whole run.")
    else:
        print(f"Jacobi constant first exceeded tolerance at t = {first_break_time:.4f}")

    print(f"{'point':<6}{'x':>10}{'y':>10}{'|accel|':>12}{'C':>9}")

    for name, (x, y) in lp.all_points().items():
        J = dyn.jacobi_constant(np.array([x, y, 0, 0, 0, 0.0]))
        print(f"{name:<6}{x:>10.5f}{y:>10.5f}{lp.acceleration_at((x, y)):>12.1e}{zvc.C_from_J(J):>9.4f}")
 
 
if __name__ == "__main__":
    main()



