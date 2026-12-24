# this file uses the alternate implementation of solving the CR3BP equations to display a comparison between RK4 and DOP853

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import imageio_ffmpeg

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()

import dynamics as dyn

# --------------- adjustable settings -----------------

DT = 0.005              # step for BOTH methods (nondimensional). Smaller = more accurate
STEPS_PER_FRAME = 5     # steps computed between screen redraws
INTERVAL_MS = 20        # delay between frames (20 ms = 50 fps)
T_MAX = 60.0            # stop after this much simulated time
JACOBI_TOL = 1e-8       # relative drift that counts as "constant broke"
ESCAPE_RADIUS = 5.0     # stop if the satellite gets this far from the barycentre
START_MODE = "rest"     # "orbit" = circular Earth orbit, "rest" = use the velocities below

# ---------------  Satellite and initial conditions  -------------------

initial_x = 115_320_000.0  # metres from Earth
initial_y = 0.0            # metres from Earth
initial_z = 0.0            # metres from Earth

initial_velocity_x = 0.0     # m/s
initial_velocity_y = 1920.0  # m/s
initial_velocity_z = 0.0     # m/s

satellite = dyn.spacecraft("Satellite", 1000,
                           [initial_x, initial_y, initial_z],
                           [initial_velocity_x, initial_velocity_y, initial_velocity_z])

if START_MODE == "rest":
    state0 = satellite.state_nd()   # uses the velocities above
else:
    state0 = dyn.earth_circular_orbit_state(satellite.position)

state_RK4 = state0.copy()
state_DOP = state0.copy()
t = 0.0
J0 = dyn.jacobi_constant(state0)

# history RK4, recorded on every RK4 step
t_hist_RK4 = [0.0]
J_hist_RK4 = [J0]
drift_hist_RK4 = [0.0]
x_hist_RK4 = [state0[0]]
y_hist_RK4 = [state0[1]]

# history DOP, recorded on every DOP step
t_hist_DOP = [0.0]
J_hist_DOP = [J0]
drift_hist_DOP = [0.0]
x_hist_DOP = [state0[0]]
y_hist_DOP = [state0[1]]

running = True
stop_reason = "window closed"
first_break_RK4 = None   # separate for each method, so we can compare them
first_break_DOP = None


def advance(n_steps):
    # take n RK4 steps and n DOP853 steps, updating the jacobi constant each step and stopping
    # if either satellite hits a primary or escapes
    global state_RK4, state_DOP, t, running, stop_reason, first_break_RK4, first_break_DOP

    for _ in range(n_steps):
        state_RK4 = dyn.rk4_step(state_RK4, DT)
        state_DOP = dyn.dop853_step(state_DOP, DT)
        t += DT

        J_RK4 = dyn.jacobi_constant(state_RK4)
        J_DOP = dyn.jacobi_constant(state_DOP)

        drift_RK4 = abs(J_RK4 - J0) / abs(J0)
        drift_DOP = abs(J_DOP - J0) / abs(J0)

        # RK4 history for trails
        t_hist_RK4.append(t)
        J_hist_RK4.append(J_RK4)
        drift_hist_RK4.append(drift_RK4)
        x_hist_RK4.append(state_RK4[0])
        y_hist_RK4.append(state_RK4[1])

        # DOP history for trails
        t_hist_DOP.append(t)
        J_hist_DOP.append(J_DOP)
        drift_hist_DOP.append(drift_DOP)
        x_hist_DOP.append(state_DOP[0])
        y_hist_DOP.append(state_DOP[1])

        if first_break_RK4 is None and drift_RK4 > JACOBI_TOL:
            first_break_RK4 = t
            print(f"RK4 broke Jacobi tolerance ({JACOBI_TOL:g}) at "
                  f"t = {t:.4f} ({t * dyn.TIME_UNIT / 86400:.2f} days), drift = {drift_RK4:.2e}")

        if first_break_DOP is None and drift_DOP > JACOBI_TOL:
            first_break_DOP = t
            print(f"DOP853 broke Jacobi tolerance ({JACOBI_TOL:g}) at "
                  f"t = {t:.4f} ({t * dyn.TIME_UNIT / 86400:.2f} days), drift = {drift_DOP:.2e}")

        # collision check and escape check (for either method)
        r1_RK4, r2_RK4 = dyn.distances(state_RK4)
        r1_DOP, r2_DOP = dyn.distances(state_DOP)
        if r1_RK4 < dyn.R_EARTH_ND or r1_DOP < dyn.R_EARTH_ND:
            stop_reason = "hit the Earth"
        elif r2_RK4 < dyn.R_MOON_ND or r2_DOP < dyn.R_MOON_ND:
            stop_reason = "hit the Moon"
        elif (np.linalg.norm(state_RK4[:3]) > ESCAPE_RADIUS
              or np.linalg.norm(state_DOP[:3]) > ESCAPE_RADIUS):
            stop_reason = "escaped the system"
        elif t >= T_MAX:
            stop_reason = "reached T_MAX"
        else:
            continue
        running = False
        return False
    return True


def setup_orbit_panel(ax, title_text):
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_xlabel("x (Earth-Moon distances)")
    ax.set_ylabel("y")
    ax.scatter([-dyn.mu], [0], c="deepskyblue", s=60, zorder=5, label="Earth")
    ax.scatter([1 - dyn.mu], [0], c="lightgray", s=25, zorder=5, label="Moon")
    trail, = ax.plot([], [], lw=0.8, c="orange")
    dot, = ax.plot([], [], "o", c="red", ms=4, zorder=6, label="Satellite")
    ax.legend(loc="upper right")
    title = ax.set_title(title_text)
    return trail, dot, title


def setup_drift_panel(ax, title_text):
    ax.set_yscale("log")
    ax.set_xlim(0, T_MAX)
    ax.set_ylim(1e-16, 1)
    ax.set_xlabel("t (nondimensional)")
    ax.set_ylabel("|J - J0| / |J0|")
    ax.set_title(title_text)
    ax.axhline(JACOBI_TOL, c="red", ls="--", lw=1, label="tolerance")
    line, = ax.plot([], [], lw=0.8)
    ax.legend(loc="lower right")
    return line


def main():
    print("Initial state (nondimensional):", np.round(state0, 6))
    if not np.any(state0[3:]):
        print("Starts at rest in the rotating frame (unrealistic).")

    fig, ((ax_RK4_orbit, ax_RK4_drift), (ax_DOP_orbit, ax_DOP_drift)) = plt.subplots(2, 2, figsize=(16, 8))

    # each panel gets its OWN artists (the old version reused the names sat_dot and title,
    # so the second panel overwrote the first)
    trail_RK4, sat_dot_RK4, title_RK4 = setup_orbit_panel(ax_RK4_orbit, "RK4")
    drift_line_RK4 = setup_drift_panel(ax_RK4_drift, "RK4: Jacobi constant drift (every step)")
    trail_DOP, sat_dot_DOP, title_DOP = setup_orbit_panel(ax_DOP_orbit, "DOP853")
    drift_line_DOP = setup_drift_panel(ax_DOP_drift, "DOP853: Jacobi constant drift (every step)")

    def update(_frame):
        if running:
            advance(STEPS_PER_FRAME)

        trail_RK4.set_data(x_hist_RK4, y_hist_RK4)
        trail_DOP.set_data(x_hist_DOP, y_hist_DOP)
        sat_dot_RK4.set_data([x_hist_RK4[-1]], [y_hist_RK4[-1]])
        sat_dot_DOP.set_data([x_hist_DOP[-1]], [y_hist_DOP[-1]])

        # plot at most ~5000 points of the drift history so it stays fast
        stride = max(1, len(t_hist_RK4) // 5000)
        drift_line_RK4.set_data(t_hist_RK4[::stride],
                                np.maximum(drift_hist_RK4[::stride], 1e-17))
        drift_line_DOP.set_data(t_hist_DOP[::stride],
                                np.maximum(drift_hist_DOP[::stride], 1e-17))

        days = f"t = {t * dyn.TIME_UNIT / 86400:.1f} days"
        title_RK4.set_text(f"RK4    {days}   J = {J_hist_RK4[-1]:.6f}   drift = {drift_hist_RK4[-1]:.1e}")
        title_DOP.set_text(f"DOP853    {days}   J = {J_hist_DOP[-1]:.6f}   drift = {drift_hist_DOP[-1]:.1e}")

        if not running:
            anim.event_source.stop()
        return (trail_RK4, sat_dot_RK4, drift_line_RK4,
                trail_DOP, sat_dot_DOP, drift_line_DOP)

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
            "solver_compar.mp4",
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
    print(f"Steps taken: {len(t_hist_RK4) - 1}")
    print(f"Initial J: {J0:.10f}")
    print(f"{'':<8}{'final J':>16}{'max drift':>14}{'first > tol':>14}")
    for name, J_hist, drift_hist, first in [("RK4", J_hist_RK4, drift_hist_RK4, first_break_RK4),
                                            ("DOP853", J_hist_DOP, drift_hist_DOP, first_break_DOP)]:
        first_txt = "never" if first is None else f"t = {first:.3f}"
        print(f"{name:<8}{J_hist[-1]:>16.10f}{max(drift_hist):>14.2e}{first_txt:>14}")


if __name__ == "__main__":
    main()