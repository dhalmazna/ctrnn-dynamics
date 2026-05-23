"""
2-Neuron CTRNN — Center-Crossing Network
==========================================
Beer (1995), Section 3.3.1.

System (τ = 1, I = 0, center-crossing biases):
    θ1 = -(w11 + w21) / 2
    θ2 = -(w22 + w12) / 2

    dy1/dt = -y1 + w11·σ(y1+θ1) + w21·σ(y2+θ2)
    dy2/dt = -y2 + w12·σ(y1+θ1) + w22·σ(y2+θ2)

Analysis is done in Synaptic Input Space (J1, J2):
    J1 = w21·σ(y2+θ2)   — cross-input to neuron 1
    J2 = w12·σ(y1+θ1)   — cross-input to neuron 2
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from scipy.linalg import eigvals

# ─────────────────────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="2-Neuron CTRNN",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("2-Neuron CTRNN — Center-Crossing Network")
st.caption("Beer (1995) §3.3.1 · Bifurcations visualised in Synaptic Input Space")

# ─────────────────────────────────────────────────────────────────────────────
# CORE MATHEMATICS
# ─────────────────────────────────────────────────────────────────────────────

def sigma(x: np.ndarray) -> np.ndarray:
    """Logistic activation, clipped for numerical safety."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def sigma_prime(x: np.ndarray) -> np.ndarray:
    """Derivative σ'(x) = σ(x)(1 - σ(x))."""
    s = sigma(x)
    return s * (1.0 - s)


def ode_rhs(t, y_vec, w11, w12, w21, w22, th1, th2):
    """2-neuron CTRNN right-hand side."""
    y1, y2 = y_vec
    s1, s2 = sigma(y1 + th1), sigma(y2 + th2)
    return [
        -y1 + w11 * s1 + w21 * s2,
        -y2 + w12 * s1 + w22 * s2,
    ]


def jacobian_at(y1, y2, w11, w12, w21, w22, th1, th2) -> np.ndarray:
    """
    Jacobian of the 2-neuron ODE at a given point:

        J = [[-1 + w11·σ'(y1+θ1),  w21·σ'(y2+θ2)],
             [ w12·σ'(y1+θ1),     -1 + w22·σ'(y2+θ2)]]
    """
    sp1 = sigma_prime(y1 + th1)
    sp2 = sigma_prime(y2 + th2)
    return np.array([
        [-1.0 + w11 * sp1,  w21 * sp2],
        [ w12 * sp1,       -1.0 + w22 * sp2],
    ])


def classify_equilibrium(y1, y2, w11, w12, w21, w22, th1, th2) -> str:
    """
    Classify equilibrium type from Jacobian eigenvalues:
      - Both Re < 0  → stable (node or spiral)
      - One Re > 0   → saddle
      - Both Re > 0  → unstable (node or spiral)
    """
    J = jacobian_at(y1, y2, w11, w12, w21, w22, th1, th2)
    evs = eigvals(J)
    re = np.real(evs)
    if np.all(re < -1e-6):
        return "stable"
    elif np.all(re > 1e-6):
        return "unstable"
    else:
        return "saddle"


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("2-Neuron Controls")

    mode = st.radio(
        "Cross-weight symmetry",
        [
            "Symmetric  (w12=1, w21=1)",
            "Antisymmetric / Oscillator  (w12=1, w21=−1)",
        ],
        help=(
            "Symmetric → multiple equilibria (up to 9 intersections).\n"
            "Antisymmetric → limit cycles and spirals."
        ),
    )
    symmetric = "Symmetric" in mode
    w12 = 1.0
    w21 = 1.0 if symmetric else -1.0

    st.markdown("---")
    st.subheader("Self-weights")
    w11 = st.slider("Self-weight  w₁₁", 0.0, 10.0, 4.5, 0.1)
    w22 = st.slider("Self-weight  w₂₂", 0.0, 10.0, 4.5, 0.1)

    st.markdown("---")
    st.subheader("Initial conditions")
    y1_0 = st.slider("y₁(0)", -6.0, 6.0, -1.0, 0.1)
    y2_0 = st.slider("y₂(0)", -6.0, 6.0,  1.0, 0.1)

    st.markdown("---")
    st.subheader("Simulation")
    t_end = st.slider("Duration  T", 5.0, 150.0, 40.0, 5.0)
    resolution = st.select_slider(
        "Nullcline resolution",
        [500, 1000, 2000, 3000], value=2000,
    )

# ─────────────────────────────────────────────────────────────────────────────
# DERIVED PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

# Center-crossing biases ensure the central equilibrium sits at σ = 0.5
# for each neuron, which keeps the analysis symmetric around the midpoint.
th1 = -(w11 + w21) / 2.0
th2 = -(w22 + w12) / 2.0

w12w21 = w12 * w21   # product appears in stability criterion

# Central equilibrium stability:
# Beer shows it goes unstable when 4w11 + 4w22 - w11*w22 + w12*w21 > 16
# Equivalently: (w11-4)(w22-4) < w12*w21
centre_stable = (w11 - 4.0) * (w22 - 4.0) >= w12w21

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION 1 — NULLCLINES IN J-SPACE  (continuation method)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def compute_nullclines(
    w11: float, w12: float, w21: float, w22: float,
    th1: float, th2: float, n_pts: int
):
    """
    Trace nullclines in (J1, J2) synaptic input space using y as the
    continuation parameter — identical in spirit to the 1-neuron S-curve.

    y1-nullcline  (ẏ1 = 0):  parameterised by y1 ∈ [-8, 8]
        J1(y1) = y1 - w11·σ(y1+θ1)    ← equilibrium I(y) formula
        J2(y1) = w12·σ(y1+θ1)
        Stability: ∂f1/∂y1 = -1 + w11·σ'(y1+θ1)  < 0 → stable portion

    y2-nullcline  (ẏ2 = 0):  parameterised by y2 ∈ [-8, 8]
        J1(y2) = w21·σ(y2+θ2)
        J2(y2) = y2 - w22·σ(y2+θ2)
        Stability: ∂f2/∂y2 = -1 + w22·σ'(y2+θ2)  < 0 → stable portion

    When w11 > 4 or w22 > 4, the respective nullcline folds — the
    continuation approach traces all branches, including the unstable middle.
    """
    y = np.linspace(-8.0, 8.0, n_pts)

    # y1-nullcline
    nc1_J1   = y - w11 * sigma(y + th1)
    nc1_J2   = w12 * sigma(y + th1)
    nc1_stab = -1.0 + w11 * sigma_prime(y + th1)   # < 0 → stable

    # y2-nullcline
    nc2_J1   = w21 * sigma(y + th2)
    nc2_J2   = y - w22 * sigma(y + th2)
    nc2_stab = -1.0 + w22 * sigma_prime(y + th2)   # < 0 → stable

    return nc1_J1, nc1_J2, nc1_stab, nc2_J1, nc2_J2, nc2_stab


def stability_nan_mask(arr_x, arr_y, stab, want_stable: bool):
    """NaN-mask arrays so Plotly draws separate stable/unstable segments."""
    mask  = stab < 0.0 if want_stable else stab >= 0.0
    return np.where(mask, arr_x, np.nan), np.where(mask, arr_y, np.nan)


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION 2 — ODE SIMULATION
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def simulate_2neuron(
    w11, w12, w21, w22, th1, th2, y1_0, y2_0, t_end
):
    """
    Integrate the 2-neuron ODE with RK45 and return the trajectory
    both in (y1, y2) state space and in (J1, J2) synaptic input space.
    """
    t_eval = np.linspace(0.0, t_end, 12_000)
    sol = solve_ivp(
        ode_rhs,
        (0.0, t_end),
        [y1_0, y2_0],
        args=(w11, w12, w21, w22, th1, th2),
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8, atol=1e-10,
    )
    y1, y2 = sol.y[0], sol.y[1]
    J1 = w21 * sigma(y2 + th2)
    J2 = w12 * sigma(y1 + th1)
    return sol.t, y1, y2, J1, J2


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION 3 — EQUILIBRIA (grid-seeded fsolve)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def find_equilibria(w11, w12, w21, w22, th1, th2, n_seeds: int = 12):
    """
    Find all equilibria of the 2-neuron system by seeding fsolve from an
    (n_seeds × n_seeds) grid over y1, y2 ∈ [-6, 6].

    Returns lists of (y1*, y2*) state-space equilibria,
    their (J1*, J2*) J-space coordinates, and their stability class.
    """
    def f(y_vec):
        y1, y2 = y_vec
        s1, s2 = sigma(y1 + th1), sigma(y2 + th2)
        return [
            -y1 + w11 * s1 + w21 * s2,
            -y2 + w12 * s1 + w22 * s2,
        ]

    seeds = np.linspace(-6.0, 6.0, n_seeds)
    equil_y, equil_J, equil_cls = [], [], []

    for y1s in seeds:
        for y2s in seeds:
            try:
                sol, _, ier, _ = fsolve(f, [y1s, y2s], full_output=True)
                if ier != 1:
                    continue
                # Deduplicate: discard if already found within 1e-3
                if any(np.linalg.norm(sol - e) < 1e-3 for e in equil_y):
                    continue
                # Verify it is actually a root
                if np.linalg.norm(f(sol)) > 1e-6:
                    continue
                cls = classify_equilibrium(
                    sol[0], sol[1], w11, w12, w21, w22, th1, th2
                )
                equil_y.append(sol)
                J1_eq = w21 * sigma(sol[1] + th2)
                J2_eq = w12 * sigma(sol[0] + th1)
                equil_J.append((J1_eq, J2_eq))
                equil_cls.append(cls)
            except Exception:
                pass

    return equil_y, equil_J, equil_cls


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION 4 — VECTOR FIELD IN J-SPACE
# ─────────────────────────────────────────────────────────────────────────────

def compute_vector_field(w11, w12, w21, w22, th1, th2, n_grid: int = 14):
    """
    Evaluate the vector field in (J1, J2) space.

    Strategy: sample a regular (y1, y2) grid → compute (J1, J2) positions
    and (ẏ1, ẏ2) velocities → apply the Jacobian of the J-transform:

        dJ1/dt = w21 · σ'(y2+θ2) · ẏ2
        dJ2/dt = w12 · σ'(y1+θ1) · ẏ1

    Normalise arrow lengths for display so all arrows have equal size,
    preserving only directional information.
    """
    y1_lin = np.linspace(-6.0, 6.0, n_grid)
    y2_lin = np.linspace(-6.0, 6.0, n_grid)
    Y1, Y2 = np.meshgrid(y1_lin, y2_lin)

    s1 = sigma(Y1 + th1)
    s2 = sigma(Y2 + th2)

    # Positions in J-space
    J1 = w21 * s2
    J2 = w12 * s1

    # ODE velocities at each grid point
    dY1 = -Y1 + w11 * s1 + w21 * s2
    dY2 = -Y2 + w12 * s1 + w22 * s2

    # Transform velocities to J-space via the chain rule
    dJ1 = w21 * sigma_prime(Y2 + th2) * dY2
    dJ2 = w12 * sigma_prime(Y1 + th1) * dY1

    # Normalise to uniform arrow length for clarity
    mag = np.sqrt(dJ1 ** 2 + dJ2 ** 2) + 1e-12
    arrow_len = 0.025   # display length in J-space units
    dJ1_n = dJ1 / mag * arrow_len
    dJ2_n = dJ2 / mag * arrow_len

    return J1.ravel(), J2.ravel(), dJ1_n.ravel(), dJ2_n.ravel()


def build_quiver_trace(x0, y0, dx, dy,
                       color="rgba(160,160,160,0.55)", lw=1.0):
    """
    Build a single Scatter trace representing quiver arrows.

    Each arrow = shaft (start → tip) + two arrowhead lines (V at tip).
    All segments separated by None so Plotly draws disconnected lines.
    """
    xs, ys = [], []
    head_frac = 0.35          # arrowhead wing length as fraction of shaft
    head_angle = 2.55         # wing opening angle in radians (~146°)

    for xi, yi, dxi, dyi in zip(x0, y0, dx, dy):
        x1, y1 = xi + dxi, yi + dyi
        angle  = np.arctan2(dyi, dxi)
        head   = np.hypot(dxi, dyi) * head_frac

        # Shaft
        xs += [xi, x1, None]
        ys += [yi, y1, None]

        # Two arrowhead wings
        for a_off in (+head_angle, -head_angle):
            hx = x1 + head * np.cos(angle + a_off)
            hy = y1 + head * np.sin(angle + a_off)
            xs += [x1, hx, None]
            ys += [y1, hy, None]

    return go.Scatter(
        x=xs, y=ys,
        mode="lines",
        line=dict(color=color, width=lw),
        hoverinfo="skip",
        showlegend=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION 5 — 2D BIFURCATION MAP  (w11 vs w22 stability regions)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def compute_bif_map(w12w21: float, n: int = 300):
    """
    Compute stability of the central equilibrium on a (w11, w22) grid.

    Stability criterion:
        stable   if  (w11-4)(w22-4) ≥ w12·w21
        unstable if  (w11-4)(w22-4) <  w12·w21

    Returns the stability field (positive = stable) and the hyperbola
    boundary points (w11, w22) where equality holds.
    """
    w_ax = np.linspace(0.0, 10.0, n)
    W11, W22 = np.meshgrid(w_ax, w_ax)
    stab_field = (W11 - 4.0) * (W22 - 4.0) - w12w21   # > 0 → stable

    # Trace hyperbola: w22 = 4 + w12w21 / (w11 - 4)
    # Two continuous branches split at the asymptote w11 = 4.
    hyp = {"left": [], "right": []}
    for wv in np.linspace(0.0, 10.0, 800):
        denom = wv - 4.0
        if abs(denom) < 0.08:
            continue
        w22_val = 4.0 + w12w21 / denom
        if 0.0 <= w22_val <= 10.0:
            branch = "left" if wv < 4.0 else "right"
            hyp[branch].append((wv, w22_val))

    return w_ax, stab_field, hyp


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL COMPUTATIONS
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("Computing…"):
    # Nullclines
    nc1_J1, nc1_J2, nc1_stab, nc2_J1, nc2_J2, nc2_stab = compute_nullclines(
        w11, w12, w21, w22, th1, th2, resolution
    )
    # Trajectory
    t_sim, y1_sim, y2_sim, J1_traj, J2_traj = simulate_2neuron(
        w11, w12, w21, w22, th1, th2, y1_0, y2_0, t_end
    )
    # Equilibria
    equil_y, equil_J, equil_cls = find_equilibria(
        w11, w12, w21, w22, th1, th2
    )
    # Vector field (fast, not cached)
    J1_vf, J2_vf, dJ1_vf, dJ2_vf = compute_vector_field(
        w11, w12, w21, w22, th1, th2
    )
    # Bifurcation map
    w_ax, stab_field, hyp = compute_bif_map(w12w21)

# Nullcline NaN masks (stable solid, unstable dashed)
nc1_J1_s, nc1_J2_s = stability_nan_mask(nc1_J1, nc1_J2, nc1_stab, True)
nc1_J1_u, nc1_J2_u = stability_nan_mask(nc1_J1, nc1_J2, nc1_stab, False)
nc2_J1_s, nc2_J2_s = stability_nan_mask(nc2_J1, nc2_J2, nc2_stab, True)
nc2_J1_u, nc2_J2_u = stability_nan_mask(nc2_J1, nc2_J2, nc2_stab, False)

# ─────────────────────────────────────────────────────────────────────────────
# COLORS
# ─────────────────────────────────────────────────────────────────────────────

C_NC1   = "#1f77b4"   # blue  — y1-nullcline
C_NC2   = "#ff7f0e"   # orange — y2-nullcline
C_TRAJ  = "#d62728"   # red   — trajectory
EQ_COLORS = {"stable": "#2ca02c", "saddle": "#9467bd", "unstable": "#d62728"}
EQ_SYMBOLS = {"stable": "circle", "saddle": "diamond", "unstable": "circle-open"}

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — 2D BIFURCATION MAP  (w11 vs w22)
# ─────────────────────────────────────────────────────────────────────────────

fig_bif = go.Figure()

# ── Stability region fill (heatmap of sign of stability field) ───────────────
fig_bif.add_trace(go.Heatmap(
    x=w_ax, y=w_ax,
    z=np.sign(stab_field),          # −1 = unstable, +1 = stable
    colorscale=[
        [0.0, "rgba(214, 39, 40, 0.28)"],    # unstable → red
        [0.5, "rgba(214, 39, 40, 0.28)"],
        [0.5, "rgba(31, 119, 180, 0.22)"],   # stable   → blue
        [1.0, "rgba(31, 119, 180, 0.22)"],
    ],
    zmin=-1, zmax=1,
    showscale=False,
    hoverinfo="skip",
))

# ── Asymptote guide lines ────────────────────────────────────────────────────
fig_bif.add_vline(x=4, line=dict(color="rgba(0,0,0,0.2)", width=1, dash="dot"))
fig_bif.add_hline(y=4, line=dict(color="rgba(0,0,0,0.2)", width=1, dash="dot"))

# ── Hyperbola boundary (both branches if present) ────────────────────────────
for branch_name, pts in hyp.items():
    if len(pts) < 2:
        continue
    pts = np.array(sorted(pts, key=lambda p: p[0]))
    fig_bif.add_trace(go.Scatter(
        x=pts[:, 0], y=pts[:, 1],
        mode="lines",
        line=dict(color="black", width=2.5),
        name="Bifurcation boundary" if branch_name == "right" else None,
        showlegend=(branch_name == "right"),
        hovertemplate="w₁₁=%{x:.2f}<br>w₂₂=%{y:.2f}<extra>Boundary</extra>",
    ))

# ── Region labels ────────────────────────────────────────────────────────────
fig_bif.add_annotation(
    x=1.5, y=8.5, text="<b>Stable centre</b>",
    showarrow=False, font=dict(color="rgba(31,119,180,0.9)", size=11),
)
fig_bif.add_annotation(
    x=7.5, y=1.5, text="<b>Unstable centre</b>",
    showarrow=False, font=dict(color="rgba(214,39,40,0.9)", size=11),
)

# ── Current (w11, w22) marker ────────────────────────────────────────────────
marker_color = "#2ca02c" if centre_stable else "#d62728"
marker_label = "stable" if centre_stable else "unstable"
fig_bif.add_trace(go.Scatter(
    x=[w11], y=[w22],
    mode="markers",
    marker=dict(
        size=15, symbol="circle",
        color=marker_color,
        line=dict(color="white", width=2.5),
    ),
    name=f"Current (w₁₁={w11:.1f}, w₂₂={w22:.1f})  [{marker_label}]",
    hovertemplate=(
        f"w₁₁ = {w11:.1f}<br>w₂₂ = {w22:.1f}<br>"
        f"Central equilibrium: <b>{marker_label}</b><extra></extra>"
    ),
))

fig_bif.update_layout(
    title=dict(
        text=(
            f"2D Bifurcation Map — Central Equilibrium Stability"
            f"  (w₁₂={w12:+.0f}, w₂₁={w21:+.0f})"
        ),
        font=dict(size=15),
    ),
    xaxis=dict(title="Self-weight  w₁₁", range=[0, 10], zeroline=False),
    yaxis=dict(title="Self-weight  w₂₂", range=[0, 10], zeroline=False),
    height=430,
    hovermode="closest",
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"),
    margin=dict(t=50, b=40),
)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — PHASE PORTRAIT IN J-SPACE
# ─────────────────────────────────────────────────────────────────────────────

fig_pp = go.Figure()

# ── Vector field ──────────────────────────────────────────────────────────────
fig_pp.add_trace(
    build_quiver_trace(J1_vf, J2_vf, dJ1_vf, dJ2_vf)
)

# ── y1-nullcline (stable: solid, unstable: dashed) ───────────────────────────
fig_pp.add_trace(go.Scatter(
    x=nc1_J1_s, y=nc1_J2_s,
    mode="lines",
    line=dict(color=C_NC1, width=2.5),
    connectgaps=False,
    name="ẏ₁ = 0  (stable)",
    hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₁=0 stable</extra>",
))
fig_pp.add_trace(go.Scatter(
    x=nc1_J1_u, y=nc1_J2_u,
    mode="lines",
    line=dict(color=C_NC1, width=1.5, dash="dash"),
    connectgaps=False,
    name="ẏ₁ = 0  (unstable)",
    hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₁=0 unstable</extra>",
))

# ── y2-nullcline (stable: solid, unstable: dashed) ───────────────────────────
fig_pp.add_trace(go.Scatter(
    x=nc2_J1_s, y=nc2_J2_s,
    mode="lines",
    line=dict(color=C_NC2, width=2.5),
    connectgaps=False,
    name="ẏ₂ = 0  (stable)",
    hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₂=0 stable</extra>",
))
fig_pp.add_trace(go.Scatter(
    x=nc2_J1_u, y=nc2_J2_u,
    mode="lines",
    line=dict(color=C_NC2, width=1.5, dash="dash"),
    connectgaps=False,
    name="ẏ₂ = 0  (unstable)",
    hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₂=0 unstable</extra>",
))

# ── Equilibrium markers ───────────────────────────────────────────────────────
for cls in ["stable", "saddle", "unstable"]:
    pts = [(j1, j2) for (j1, j2), c in zip(equil_J, equil_cls) if c == cls]
    if not pts:
        continue
    j1s = [p[0] for p in pts]
    j2s = [p[1] for p in pts]
    hover = [
        f"J₁={j1:.3f}<br>J₂={j2:.3f}<br>Type: {cls}"
        for j1, j2 in pts
    ]
    fig_pp.add_trace(go.Scatter(
        x=j1s, y=j2s,
        mode="markers",
        marker=dict(
            size=12,
            symbol=EQ_SYMBOLS[cls],
            color=EQ_COLORS[cls],
            line=dict(color="white", width=1.5),
        ),
        name=f"Equilibrium ({cls})",
        hovertemplate="%{customdata}<extra></extra>",
        customdata=hover,
    ))

# ── Trajectory ────────────────────────────────────────────────────────────────
fig_pp.add_trace(go.Scatter(
    x=J1_traj, y=J2_traj,
    mode="lines",
    line=dict(color=C_TRAJ, width=1.8),
    opacity=0.85,
    name=f"Trajectory  (y₁₀={y1_0:.1f}, y₂₀={y2_0:.1f})",
    hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>Trajectory</extra>",
))
fig_pp.add_trace(go.Scatter(
    x=[J1_traj[0]], y=[J2_traj[0]],
    mode="markers",
    marker=dict(size=11, symbol="circle", color="black",
                line=dict(color="white", width=1.5)),
    name="Trajectory start",
    hovertemplate=f"Start: J₁={J1_traj[0]:.3f}, J₂={J2_traj[0]:.3f}<extra></extra>",
))
fig_pp.add_trace(go.Scatter(
    x=[J1_traj[-1]], y=[J2_traj[-1]],
    mode="markers",
    marker=dict(size=11, symbol="square", color="darkred",
                line=dict(color="white", width=1.5)),
    name=f"Trajectory end  (t={t_end:.0f})",
    hovertemplate=f"End: J₁={J1_traj[-1]:.3f}, J₂={J2_traj[-1]:.3f}<extra></extra>",
))

fig_pp.update_layout(
    title=dict(
        text=(
            f"Phase Portrait in Synaptic Input Space  "
            f"(w₁₁={w11:.1f}, w₂₂={w22:.1f}, θ₁={th1:.2f}, θ₂={th2:.2f})"
        ),
        font=dict(size=15),
    ),
    xaxis=dict(
        title="J₁ = w₂₁·σ(y₂+θ₂)  — input to neuron 1",
        zeroline=True, zerolinewidth=1,
    ),
    yaxis=dict(
        title="J₂ = w₁₂·σ(y₁+θ₁)  — input to neuron 2",
        zeroline=True, zerolinewidth=1,
    ),
    height=560,
    hovermode="closest",
    legend=dict(x=1.01, y=1.0, bgcolor="rgba(255,255,255,0.8)"),
    margin=dict(t=50, b=40, r=200),
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

info_col, bif_col = st.columns([1, 3])

with info_col:
    st.markdown("### Current state")

    stab_text = "✅ Stable centre" if centre_stable else "⚠️ Unstable centre"
    st.markdown(f"**{stab_text}**")
    st.markdown(
        f"(w₁₁−4)(w₂₂−4) = **{(w11-4)*(w22-4):.2f}**  \n"
        f"w₁₂·w₂₁ = **{w12w21:.1f}**  \n"
        f"Threshold: {(w11-4)*(w22-4):.2f} {'≥' if centre_stable else '<'} {w12w21:.1f}"
    )

    st.markdown("---")
    n_eq = len(equil_y)
    cls_counts = {c: equil_cls.count(c) for c in ["stable", "saddle", "unstable"]}
    st.markdown(f"**Equilibria found: {n_eq}**")
    for cls, cnt in cls_counts.items():
        if cnt:
            st.markdown(f"- {cls}: {cnt}")

    st.markdown("---")
    st.markdown(
        "**Drag w₁₁ / w₂₂** to move the marker across the bifurcation boundary.  \n\n"
        "When it crosses, the phase portrait updates: new nullcline intersections "
        "appear (saddle-node) or the centre turns into a spiral (Hopf)."
    )
    if not symmetric:
        st.info(
            "**Oscillator mode** (w₂₁=−1): the antisymmetric cross-connection "
            "creates a rotational drive. Expect limit cycles spiralling around "
            "the unstable centre."
        )

with bif_col:
    st.plotly_chart(fig_bif, use_container_width=True)

st.plotly_chart(fig_pp, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL BACKGROUND (COLLAPSIBLE)
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("📐  Mathematical background", expanded=False):
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Center-crossing network")
        st.latex(
            r"\theta_1 = -\frac{w_{11}+w_{21}}{2}, \quad"
            r"\theta_2 = -\frac{w_{22}+w_{12}}{2}"
        )
        st.markdown(
            "These biases place the central equilibrium exactly at "
            r"$\sigma(y_i^* + \theta_i) = 0.5$ for both neurons, "
            "keeping the geometry symmetric and analytically tractable."
        )
        st.markdown("#### Synaptic input space")
        st.latex(
            r"J_1 = w_{21}\,\sigma(y_2+\theta_2), \quad"
            r"J_2 = w_{12}\,\sigma(y_1+\theta_1)"
        )
        st.markdown(
            r"In $(J_1,J_2)$ space the nullclines become shifted versions of "
            "the single-neuron S-curve, making equilibria and their bifurcations "
            "visually obvious as intersection points."
        )

    with c2:
        st.markdown("#### Stability of the central equilibrium")
        st.latex(
            r"(w_{11}-4)(w_{22}-4) \geq w_{12}\,w_{21} \;\Rightarrow\; \text{stable}"
        )
        st.markdown(
            "This hyperbola in $(w_{11},w_{22})$ space is the **bifurcation boundary** "
            "shown in the top plot.  "
            "Below the boundary, the centre is unstable and the system must settle "
            "elsewhere — either on another fixed point (saddle-node) or a limit cycle (Hopf)."
        )
        st.markdown("#### Nullcline computation (continuation)")
        st.markdown(
            r"""
Treating $y_1$ as the parameter:

$$J_1(y_1) = y_1 - w_{11}\sigma(y_1+\theta_1), \quad J_2(y_1) = w_{12}\sigma(y_1+\theta_1)$$

Stability of each segment: $\partial\dot y_1/\partial y_1 = -1+w_{11}\sigma'(y_1+\theta_1) < 0$.

When $w_{11} > 4$ this expression changes sign, and the nullcline folds — the
same S-curve behaviour as in the 1-neuron model.  The continuation method traces
all three branches automatically.
"""
        )

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "2-Neuron CTRNN Explorer · Beer (1995) · "
    "Equilibria: `scipy.optimize.fsolve`, "
    "Trajectories: `scipy.integrate.solve_ivp` (RK45), "
    "Stability: `scipy.linalg.eigvals`."
)
