"""
CTRNN Single-Neuron Bifurcation Explorer
=========================================
Visualises dynamics and bifurcations of a CTRNN neuron with self-connection.

ODE:   τ·dy/dt = -y + w·σ(y+θ) + I(t),    σ(x) = 1/(1+e^{-x})
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp

# ─────────────────────────────────────────────────────────────────────────────
# CORE MATHEMATICS
# ─────────────────────────────────────────────────────────────────────────────

def sigma(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))

def sigma_prime(x: np.ndarray) -> np.ndarray:
    s = sigma(x)
    return s * (1.0 - s)

# ─────────────────────────────────────────────────────────────────────────────
# PRESETS
# ─────────────────────────────────────────────────────────────────────────────
# Each preset is a dict whose keys match the widget key= parameters below.
# Clicking a preset button writes these into session_state and reruns the app.

PRESETS = {
    "Hysteresis Jumps": {
        # High A, low ω → trajectory quasi-statically follows S-curve
        # and snaps between branches at the fold.  One trajectory is enough.
        "w": 8.0, "theta": -4.0, "tau": 1.0,
        "A": 3.0, "omega": 0.4, "n_cycles": 6, "resolution": 2000,
        "show_traj1": True,  "t1_ic": 0.0,
        "show_traj2": False, "t2_ic": 5.0,
    },
    "History Dependence": {
        # A stays within the fold boundaries → no jumps.  Two trajectories
        # from different y₀ settle on different stable branches.
        "w": 8.0, "theta": -4.0, "tau": 1.0,
        "A": 0.8, "omega": 0.4, "n_cycles": 8, "resolution": 2000,
        "show_traj1": True,  "t1_ic": -1.0,
        "show_traj2": True,  "t2_ic":  6.0,
    },
    "τ Effect (slow neuron)": {
        # Large τ → neuron too sluggish to follow the fast input.
        # Despite A crossing the fold, the trajectory doesn't jump.
        "w": 8.0, "theta": -4.0, "tau": 3.0,
        "A": 3.0, "omega": 1.5, "n_cycles": 5, "resolution": 2000,
        "show_traj1": True,  "t1_ic": 0.0,
        "show_traj2": False, "t2_ic": 5.0,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    # ── Presets ──────────────────────────────────────────────────────────────
    st.markdown("**Presets**")
    for preset_name, preset_vals in PRESETS.items():
        if st.button(preset_name, use_container_width=True):
            st.session_state.update(preset_vals)
            st.rerun()
    st.divider()

    # ── Model parameters ─────────────────────────────────────────────────────
    st.header("Model Parameters")
    wt = st.columns(2)
    w     = wt[0].slider("w",  0.0, 10.0, 5.0, 0.1, key="w",
                         help="Bistability appears for w > 4 (cusp point).")
    theta = wt[1].slider("θ", -5.0,  5.0, 0.0, 0.1, key="theta",
                         help="Shifts the S-curve left/right.")
    tau   = st.slider("Time constant  τ", 0.1, 5.0, 1.0, 0.1, key="tau",
                      help="Scales response speed. Large τ → slow tracking.")

    st.markdown("---")
    # ── Input signal ─────────────────────────────────────────────────────────
    st.header("Input  I(t) = A·sin(ωt)")
    ao = st.columns(2)
    A     = ao[0].slider("A",         0.0, 5.0, 1.5, 0.1,  key="A",
                         help="Input amplitude.")
    omega = ao[1].slider("ω (rad/s)", 0.01, 5.0, 1.0, 0.01, key="omega",
                         help="Slow ω → quasi-static; fast ω → can't follow folds.")

    st.markdown("---")
    # ── Simulation ───────────────────────────────────────────────────────────
    st.header("Simulation")
    nc = st.columns(2)
    n_cycles   = nc[0].slider("Cycles", 1, 20, 5, key="n_cycles",
                              help="Duration = cycles × 2π/ω.")
    resolution = nc[1].select_slider("Resolution",
                                     options=[500, 1000, 2000, 3000], value=2000,
                                     key="resolution",
                                     help="Bifurcation curve points.")

# ─────────────────────────────────────────────────────────────────────────────
# TITLE
# ─────────────────────────────────────────────────────────────────────────────

st.title("CTRNN Single-Neuron Bifurcation Explorer")
st.caption(
    "Equilibria, saddle-node bifurcations, and hysteresis — "
    "self-connection weight *w*, bias *θ*, time constant *τ*, sinusoidal input *I(t)*."
)

# ─────────────────────────────────────────────────────────────────────────────
# TRAJECTORY CONTROLS  (top of page, not sidebar)
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("#### Trajectories")
tc1, tc2 = st.columns(2)

with tc1:
    show_traj1 = st.checkbox("Show trajectory 1", value=True, key="show_traj1")
    y0_1 = st.slider("Start  y(0)", -6.0, 6.0, 0.0, 0.1,
                     key="t1_ic", disabled=not show_traj1)

with tc2:
    show_traj2 = st.checkbox("Show trajectory 2", value=True, key="show_traj2")
    y0_2 = st.slider("Start  y(0)", -6.0, 6.0, 5.0, 0.1,
                     key="t2_ic", disabled=not show_traj2)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATIONS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def compute_1d_bifurcation(w, theta, n_pts):
    """
    Numerical continuation: treat y as the free parameter.
    From  0 = -y + w·σ(y+θ) + I  →  I(y) = y - w·σ(y+θ).
    Stability:  ∂f/∂y = -1 + w·σ'(y+θ)  — negative → stable.
    """
    y    = np.linspace(-8.0, 8.0, n_pts)
    I    = y - w * sigma(y + theta)
    stab = -1.0 + w * sigma_prime(y + theta)
    return y, I, stab


@st.cache_data
def compute_cusp(theta, n_pts):
    """
    Numerically find saddle-node locus in (I, w) space via fsolve.
    At each w > 4: solve  f=0  and  ∂f/∂y=0  simultaneously for (y, I).
    """
    w_sweep = np.linspace(4.05, 10.0, n_pts)

    def sn_system(vars, w_val):
        y, I = vars
        return [
            -y + w_val * sigma(y + theta) + I,
            -1.0 + w_val * sigma_prime(y + theta),
        ]

    w_found, I_left, I_right = [], [], []
    for wv in w_sweep:
        disc = 1.0 - 4.0 / wv
        if disc < 0.0:
            continue
        branch_I = []
        for sign in (+1.0, -1.0):
            s0  = np.clip((1.0 + sign * np.sqrt(disc)) / 2.0, 1e-7, 1.0 - 1e-7)
            u0  = np.log(s0 / (1.0 - s0))
            y0_ = u0 - theta
            I0  = y0_ - wv * s0
            try:
                sol, _, ier, _ = fsolve(sn_system, [y0_, I0], args=(wv,), full_output=True)
                if ier == 1:
                    branch_I.append(sol[1])
            except Exception:
                pass
        if len(branch_I) == 2:
            w_found.append(wv)
            I_left.append(min(branch_I))
            I_right.append(max(branch_I))

    return np.array(w_found), np.array(I_left), np.array(I_right)


@st.cache_data
def simulate_trajectory(w, theta, tau, A, omega, y0, n_cycles):
    """Integrate  τ·dy/dt = -y + w·σ(y+θ) + A·sin(ωt)  with RK45."""
    def rhs(t, y_vec):
        return [(-y_vec[0] + w * sigma(y_vec[0] + theta) + A * np.sin(omega * t)) / tau]

    T = n_cycles * 2.0 * np.pi / omega
    sol = solve_ivp(rhs, (0.0, T), [y0],
                    t_eval=np.linspace(0.0, T, 8_000),
                    method="RK45", rtol=1e-8, atol=1e-10)
    return sol.t, sol.y[0], A * np.sin(omega * sol.t)


@st.cache_data
def compute_equilibrium_surface(theta, n_w=100, n_y=180):
    """
    Equilibrium surface:  I(y, w) = y - w·σ(y+θ)
    surfacecolor = stability indicator  -1 + w·σ'(y+θ)
    """
    w_vals = np.linspace(0.0, 10.0, n_w)
    y_vals = np.linspace(-8.0,  8.0, n_y)
    W, Y   = np.meshgrid(w_vals, y_vals)
    I_surf   = Y - W * sigma(Y + theta)
    stab_surf = -1.0 + W * sigma_prime(Y + theta)
    return w_vals, y_vals, I_surf, stab_surf


def nan_mask(y_vals, I_vals, stab, want_stable):
    mask  = stab < 0.0 if want_stable else stab >= 0.0
    return np.where(mask, y_vals, np.nan), np.where(mask, I_vals, np.nan)


def fold_I_at_w(w_val, w_cusp, I_lo, I_hi):
    if len(w_cusp) == 0 or w_val < w_cusp[0]:
        return None, None
    idx = min(np.searchsorted(w_cusp, w_val), len(w_cusp) - 1)
    return float(I_lo[idx]), float(I_hi[idx])


with st.spinner("Computing…"):
    y_bif, I_bif, stab_bif        = compute_1d_bifurcation(w, theta, resolution)
    w_cusp, I_cusp_lo, I_cusp_hi  = compute_cusp(theta, resolution)
    w_surf, y_surf, I_surf, stab_surf = compute_equilibrium_surface(theta)
    if show_traj1:
        t1, y1, I1 = simulate_trajectory(w, theta, tau, A, omega, y0_1, n_cycles)
    if show_traj2:
        t2, y2, I2 = simulate_trajectory(w, theta, tau, A, omega, y0_2, n_cycles)

stable_y, stable_I     = nan_mask(y_bif, I_bif, stab_bif, True)
unstable_y, unstable_I = nan_mask(y_bif, I_bif, stab_bif, False)
sn_lo, sn_hi           = fold_I_at_w(w, w_cusp, I_cusp_lo, I_cusp_hi)
I_tip                  = -theta - 2.0   # analytical cusp tip at w=4

# ─────────────────────────────────────────────────────────────────────────────
# COLORS
# ─────────────────────────────────────────────────────────────────────────────

BLUE   = "royalblue"
ORANGE = "darkorange"
GREEN  = "#2ca02c"
PURPLE = "#9467bd"

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — 2-D CUSP DIAGRAM
# ─────────────────────────────────────────────────────────────────────────────

fig_cusp = go.Figure()

if len(w_cusp) > 0:
    fig_cusp.add_trace(go.Scatter(
        x=np.concatenate([I_cusp_lo, I_cusp_hi[::-1], [I_cusp_lo[0]]]),
        y=np.concatenate([w_cusp,    w_cusp[::-1],    [w_cusp[0]]]),
        fill="toself", fillcolor="rgba(65,105,225,0.12)",
        line=dict(width=0), name="Bistable region", hoverinfo="skip",
    ))
    fig_cusp.add_trace(go.Scatter(
        x=I_cusp_lo, y=w_cusp, mode="lines",
        line=dict(color=BLUE, width=2.5), name="Left SN fold",
        hovertemplate="I=%{x:.3f}<br>w=%{y:.3f}<extra>Left SN fold</extra>",
    ))
    fig_cusp.add_trace(go.Scatter(
        x=I_cusp_hi, y=w_cusp, mode="lines",
        line=dict(color=ORANGE, width=2.5), name="Right SN fold",
        hovertemplate="I=%{x:.3f}<br>w=%{y:.3f}<extra>Right SN fold</extra>",
    ))

fig_cusp.add_trace(go.Scatter(
    x=[I_tip], y=[4.0], mode="markers",
    marker=dict(size=12, symbol="star", color="black"),
    name=f"Cusp tip  (I={I_tip:.2f}, w=4)",
    hovertemplate=f"Cusp tip<br>I={I_tip:.3f}<br>w=4<extra></extra>",
))
if show_traj1:
    fig_cusp.add_trace(go.Scatter(
        x=[-A, A], y=[w, w], mode="lines+markers",
        line=dict(color=GREEN, width=2.5, dash="dash"),
        marker=dict(size=8, color=GREEN),
        name=f"Traj 1  I∈[{-A:.1f},{A:.1f}]",
        hovertemplate="I=%{x:.2f}<br>w=%{y:.2f}<extra>Traj 1 range</extra>",
    ))
if show_traj2:
    fig_cusp.add_trace(go.Scatter(
        x=[-A, A], y=[w, w], mode="lines+markers",
        line=dict(color=PURPLE, width=2.0, dash="dot"),
        marker=dict(size=6, color=PURPLE),
        name="Traj 2  (same w)", hoverinfo="skip",
    ))

fig_cusp.update_layout(
    title=dict(text="2-D Bifurcation Diagram — Saddle-Node Cusp in (I, w) Space",
               font=dict(size=16)),
    xaxis=dict(title="External Input  I", zeroline=True, zerolinewidth=1),
    yaxis=dict(title="Self-connection Weight  w", zeroline=False),
    height=430, hovermode="closest",
    legend=dict(x=1.02, y=1.0, xanchor="left",
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(0,0,0,0.12)", borderwidth=1),
    margin=dict(t=50, b=40, r=180),
)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — 1-D BIFURCATION + TRAJECTORIES
# ─────────────────────────────────────────────────────────────────────────────

fig_1d = go.Figure()

fig_1d.add_trace(go.Scatter(
    x=stable_I, y=stable_y, mode="lines",
    line=dict(color=BLUE, width=3.0), name="Stable equilibria",
    connectgaps=False,
    hovertemplate="I=%{x:.3f}<br>y*=%{y:.3f}<extra>Stable</extra>",
))
fig_1d.add_trace(go.Scatter(
    x=unstable_I, y=unstable_y, mode="lines",
    line=dict(color=BLUE, width=2.0, dash="dash"), name="Unstable equilibria",
    connectgaps=False,
    hovertemplate="I=%{x:.3f}<br>y*=%{y:.3f}<extra>Unstable</extra>",
))

if sn_lo is not None:
    sn_idx = np.where(np.diff(np.sign(stab_bif)))[0]
    sn_I, sn_y = [], []
    for idx in sn_idx:
        a = -stab_bif[idx] / (stab_bif[idx + 1] - stab_bif[idx])
        sn_I.append(I_bif[idx] + a * (I_bif[idx + 1] - I_bif[idx]))
        sn_y.append(y_bif[idx] + a * (y_bif[idx + 1] - y_bif[idx]))
    if sn_I:
        fig_1d.add_trace(go.Scatter(
            x=sn_I, y=sn_y, mode="markers+text",
            marker=dict(size=12, symbol="diamond", color="black",
                        line=dict(color="white", width=1.5)),
            text=[f"SN{i+1}" for i in range(len(sn_I))],
            textposition="top center", name="Saddle-node points",
            hovertemplate="SN<br>I=%{x:.3f}<br>y=%{y:.3f}<extra></extra>",
        ))

if show_traj1:
    fig_1d.add_trace(go.Scatter(
        x=I1, y=y1, mode="lines",
        line=dict(color=GREEN, width=2.0), opacity=0.85,
        name=f"Traj 1  y₀={y0_1:.1f}",
        hovertemplate="I(t)=%{x:.3f}<br>y(t)=%{y:.3f}<extra>Traj 1</extra>",
    ))
    fig_1d.add_trace(go.Scatter(
        x=[I1[0]], y=[y1[0]], mode="markers",
        marker=dict(size=11, symbol="circle", color=GREEN,
                    line=dict(color="white", width=1.5)),
        name=f"Traj 1 start  (y₀={y0_1:.1f})",
        hovertemplate=f"Start y₀={y0_1:.2f}<extra></extra>",
    ))
if show_traj2:
    fig_1d.add_trace(go.Scatter(
        x=I2, y=y2, mode="lines",
        line=dict(color=PURPLE, width=2.0), opacity=0.85,
        name=f"Traj 2  y₀={y0_2:.1f}",
        hovertemplate="I(t)=%{x:.3f}<br>y(t)=%{y:.3f}<extra>Traj 2</extra>",
    ))
    fig_1d.add_trace(go.Scatter(
        x=[I2[0]], y=[y2[0]], mode="markers",
        marker=dict(size=11, symbol="square", color=PURPLE,
                    line=dict(color="white", width=1.5)),
        name=f"Traj 2 start  (y₀={y0_2:.1f})",
        hovertemplate=f"Start y₀={y0_2:.2f}<extra></extra>",
    ))

fig_1d.update_layout(
    title=dict(
        text=f"1-D Bifurcation Diagram + Trajectories  (w={w:.1f}, θ={theta:.1f}, τ={tau:.1f})",
        font=dict(size=16)),
    xaxis=dict(title="External Input  I", zeroline=True, zerolinewidth=1),
    yaxis=dict(title="Neuron State  y",   zeroline=True, zerolinewidth=1),
    height=520, hovermode="closest",
    legend=dict(x=1.02, y=1.0, xanchor="left",
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(0,0,0,0.12)", borderwidth=1),
    margin=dict(t=50, b=40, r=180),
)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — TIME SERIES
# ─────────────────────────────────────────────────────────────────────────────

fig_ts = go.Figure()

_t_ref = t1 if show_traj1 else (t2 if show_traj2 else np.linspace(0, n_cycles * 2 * np.pi / omega, 500))
fig_ts.add_trace(go.Scatter(
    x=_t_ref, y=A * np.sin(omega * _t_ref), mode="lines",
    line=dict(color="gray", width=1.5, dash="dot"), name="Input  I(t)",
    hovertemplate="t=%{x:.2f}<br>I=%{y:.3f}<extra>I(t)</extra>",
))
if show_traj1:
    fig_ts.add_trace(go.Scatter(
        x=t1, y=y1, mode="lines",
        line=dict(color=GREEN, width=2.0),
        name=f"y(t) — Traj 1  (y₀={y0_1:.1f})",
        hovertemplate="t=%{x:.2f}<br>y=%{y:.3f}<extra>Traj 1</extra>",
    ))
if show_traj2:
    fig_ts.add_trace(go.Scatter(
        x=t2, y=y2, mode="lines",
        line=dict(color=PURPLE, width=2.0),
        name=f"y(t) — Traj 2  (y₀={y0_2:.1f})",
        hovertemplate="t=%{x:.2f}<br>y=%{y:.3f}<extra>Traj 2</extra>",
    ))

fig_ts.update_layout(
    title=dict(
        text=f"Time Series  y(t) and I(t)  (ω={omega:.2f} rad/s, τ={tau:.1f})",
        font=dict(size=16)),
    xaxis=dict(title="Time  t", zeroline=True, zerolinewidth=1),
    yaxis=dict(title="y  /  I",  zeroline=True, zerolinewidth=1),
    height=360, hovermode="x unified",
    legend=dict(x=1.02, y=1.0, xanchor="left",
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(0,0,0,0.12)", borderwidth=1),
    margin=dict(t=50, b=40, r=180),
)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 4 — 3-D EQUILIBRIUM SURFACE
# ─────────────────────────────────────────────────────────────────────────────

fig_3d = go.Figure()

# Build 2D grids so we can pass (I, w, y_state) as (x, y, z)
_W_grid = np.tile(w_surf,          (len(y_surf), 1))   # shape (n_y, n_w)
_Y_grid = np.tile(y_surf[:, None], (1, len(w_surf)))   # shape (n_y, n_w)

# Main surface — x=I (horizontal), y=w (depth), z=y_state (vertical)
fig_3d.add_trace(go.Surface(
    x=I_surf,    # 2-D: I values
    y=_W_grid,   # 2-D: w values
    z=_Y_grid,   # 2-D: neuron state y (vertical axis)
    surfacecolor=stab_surf,
    colorscale=[
        [0.0, "crimson"],
        [0.42, "#f7e5b2"],
        [0.5, "#f5f5f5"],
        [0.58, "#c9d9f5"],
        [1.0, "royalblue"],
    ],
    cmin=-2.0, cmax=2.0,
    colorbar=dict(
        title=dict(text="-1+wσ'<br>(stability)", side="right"),
        len=0.6, thickness=14,
        tickvals=[-2, -1, 0, 1, 2],
        ticktext=["-2 (stable)", "-1", "0 = SN", "1", "2 (unstable)"],
    ),
    opacity=0.80,
    name="Equilibrium surface",
    showscale=True,
    hovertemplate="I=%{x:.3f}<br>w=%{y:.2f}<br>y=%{z:.2f}<extra></extra>",
))

# Fold curves (saddle-node locus): stab = 0  →  σ'(y+θ) = 1/w
_w_fold = np.linspace(4.05, 10.0, 400)
for _sign, _col, _label in [(+1, "black", "SN fold (upper)"),
                              (-1, "#cc0000",  "SN fold (lower)")]:
    _disc = 1.0 - 4.0 / _w_fold
    _s    = (1.0 + _sign * np.sqrt(np.maximum(_disc, 0.0))) / 2.0
    _u    = np.log(_s / (1.0 - _s))
    _yf   = _u - theta
    _If   = _yf - _w_fold * _s
    fig_3d.add_trace(go.Scatter3d(
        x=_If, y=_w_fold, z=_yf,
        mode="lines",
        line=dict(color=_col, width=5),
        name=_label,
        hovertemplate="I=%{x:.3f}<br>w=%{y:.2f}<br>y=%{z:.2f}<extra>" + _label + "</extra>",
    ))

# Current-w slice: the S-curve the 1-D diagram shows
_y_slice = np.linspace(-8.0, 8.0, 500)
_I_slice = _y_slice - w * sigma(_y_slice + theta)
fig_3d.add_trace(go.Scatter3d(
    x=_I_slice, y=np.full_like(_I_slice, w), z=_y_slice,
    mode="lines",
    line=dict(color=GREEN, width=6),
    name=f"Current w = {w:.1f}",
    hovertemplate=f"I=%{{x:.3f}}<br>w={w:.2f}<br>y=%{{z:.2f}}<extra>w={w:.1f} slice</extra>",
))

fig_3d.update_layout(
    title=dict(
        text=f"3-D Equilibrium Surface  I(y,w) = y − w·σ(y+θ),  θ={theta:.1f}",
        font=dict(size=16)),
    scene=dict(
        xaxis=dict(title="I  (input)"),
        yaxis=dict(title="w  (self-weight)", range=[0, 10]),
        zaxis=dict(title="y  (state)"),
        camera=dict(eye=dict(x=1.6, y=-1.8, z=1.0)),
        aspectratio=dict(x=1.2, y=1.0, z=0.8),
    ),
    height=600,
    margin=dict(t=50, b=10, r=10, l=10),
    legend=dict(x=0.0, y=0.98, xanchor="left",
                bgcolor="rgba(255,255,255,0.85)",
                bordercolor="rgba(0,0,0,0.12)", borderwidth=1),
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

info_col, cusp_col = st.columns([1, 3])

with info_col:
    st.markdown("### What you see")
    bistable = w > 4.0
    if bistable:
        st.success(f"**w = {w:.1f} > 4 → bistable.**  Two stable branches co-exist.")
    else:
        st.info(f"**w = {w:.1f} ≤ 4 → monostable.**  One equilibrium per I.")

    if bistable and sn_lo is not None:
        crosses = A > abs(sn_lo) or A > abs(sn_hi)
        if crosses:
            st.warning(
                f"A={A:.1f} crosses the fold  "
                f"(SN ≈ [{sn_lo:.2f}, {sn_hi:.2f}]).  "
                "**Hysteresis jumps expected.**"
            )
        else:
            st.info(
                f"A={A:.1f} stays within the folds  "
                f"(SN ≈ [{sn_lo:.2f}, {sn_hi:.2f}]).  "
                "Trajectory stays on one branch."
            )

    if show_traj1 and show_traj2 and bistable:
        st.markdown(
            "Two trajectories from different y₀ will settle on "
            "**different stable branches** — direct proof of history-dependence."
        )

    st.markdown("---")
    st.markdown(
        "**Top:** Cusp in *(I, w)* space.  \n"
        "**Middle:** S-curve + trajectories.  \n"
        "**Bottom:** Time series y(t).  \n\n"
        "*Click legend items to toggle visibility.*"
    )

with cusp_col:
    st.plotly_chart(fig_cusp, use_container_width=True)

st.plotly_chart(fig_1d, use_container_width=True)
st.plotly_chart(fig_3d, use_container_width=True)
st.plotly_chart(fig_ts, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL BACKGROUND
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("Mathematical background", expanded=False):
    st.latex(
        r"\frac{dy}{dt} = \frac{1}{\tau}\bigl(-y + w\,\sigma(y+\theta) + I\bigr),"
        r"\quad \sigma(x) = \frac{1}{1+e^{-x}}"
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 1-D Bifurcation (S-curve)")
        st.markdown(r"""
Equilibria satisfy $f(y)=0$.  Re-arrange as $I(y) = y - w\,\sigma(y+\theta)$.

Treating $y$ as the free parameter traces the entire curve, including the fold.

**Stability:**

$$\frac{\partial f}{\partial y} = -1 + w\,\sigma'(y+\theta)$$

| Sign | Interpretation | Line style |
|------|---------------|------------|
| $< 0$ | stable node | solid |
| $> 0$ | unstable node | dashed |

**Saddle-node (SN)** points are where this derivative changes sign — marked with ◆.
""")

    with c2:
        st.markdown("#### 2-D Cusp & Hysteresis")
        st.markdown("At a saddle-node both conditions hold simultaneously:")
        st.latex(r"""\begin{cases}
-y + w\,\sigma(y+\theta) + I = 0 \\[4pt]
-1 + w\,\sigma'(y+\theta) = 0
\end{cases}""")
        st.markdown(r"""
Solved numerically with `fsolve` for each $w > 4$, seeded analytically.

**Hysteresis:** two trajectories from different $y_0$ settle on different
branches for the same parameters — history determines the outcome.

**τ effect:** larger τ slows the neuron; at high ω the trajectory can no
longer track the fold fast enough — it misses the jump entirely.
""")

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "CTRNN Bifurcation Explorer · Nonlinear Dynamics project · "
    "Methods: `scipy.optimize.fsolve` for equilibria & cusp, "
    "`scipy.integrate.solve_ivp` (RK45) for trajectories, "
    "Plotly for interactive plots."
)
