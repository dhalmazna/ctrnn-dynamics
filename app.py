"""
CTRNN Single-Neuron Bifurcation Explorer
=========================================
Streamlit app that visualises dynamics and bifurcations of a CTRNN neuron
with self-connection weight w, bias θ, and sinusoidal external input I(t).

ODE:   dy/dt = (1/τ)·(-y + w·σ(y+θ) + I),    τ = 1
σ(x) = 1 / (1 + e^{-x})
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp

# ─────────────────────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="CTRNN Bifurcation Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("CTRNN Single-Neuron Bifurcation Explorer")
st.caption(
    "Equilibria, saddle-node bifurcations, and hysteresis in a recurrent neuron "
    "with self-connection weight *w* and external input *I(t)*."
)

# ─────────────────────────────────────────────────────────────────────────────
# CORE MATHEMATICS
# ─────────────────────────────────────────────────────────────────────────────

def sigma(x: np.ndarray) -> np.ndarray:
    """Logistic activation σ(x) = 1/(1+e^{-x}). Clipped to avoid overflow."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def sigma_prime(x: np.ndarray) -> np.ndarray:
    """Derivative σ'(x) = σ(x)·(1-σ(x))."""
    s = sigma(x)
    return s * (1.0 - s)


def neuron_rhs(t: float, y_vec: list, w: float, theta: float,
               A: float, omega: float) -> list:
    """
    ODE right-hand side for solve_ivp.
    dy/dt = -y + w·σ(y+θ) + A·sin(ωt),   τ = 1.
    """
    y = y_vec[0]
    I_t = A * np.sin(omega * t)
    return [-y + w * sigma(y + theta) + I_t]


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR — PARAMETER CONTROLS
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️  Model Parameters")

    w = st.slider(
        "Self-connection weight  w",
        min_value=0.0, max_value=10.0, value=5.0, step=0.1,
        help="Fold / bistability appears for w > 4 (the cusp point).",
    )
    theta = st.slider(
        "Bias  θ",
        min_value=-5.0, max_value=5.0, value=0.0, step=0.1,
        help="Shifts the S-curve horizontally (left-right asymmetry).",
    )

    st.markdown("---")
    st.header("📡  Input Signal   I(t) = A·sin(ωt)")

    A = st.slider(
        "Amplitude  A",
        min_value=0.0, max_value=5.0, value=1.5, step=0.1,
        help="How far the input swings. Larger A → more likely to cross fold.",
    )
    omega = st.slider(
        "Frequency  ω  (rad/s)",
        min_value=0.1, max_value=5.0, value=1.0, step=0.1,
        help="Slow ω → quasi-static tracking; fast ω → can't follow folds.",
    )

    st.markdown("---")
    st.header("🚀  Initial Conditions")

    y0_1 = st.slider(
        "Trajectory 1 — start y₀",
        min_value=-6.0, max_value=6.0, value=0.0, step=0.1,
        help="Starting neuron state for trajectory 1 (green).",
    )
    show_traj2 = st.checkbox("Show second trajectory", value=True)
    y0_2 = st.slider(
        "Trajectory 2 — start y₀",
        min_value=-6.0, max_value=6.0, value=5.0, step=0.1,
        help="Starting neuron state for trajectory 2 (orange). Proves bistability.",
        disabled=not show_traj2,
    )

    st.markdown("---")
    st.header("🔬  Simulation")

    n_cycles = st.slider(
        "Simulation cycles",
        min_value=1, max_value=20, value=5,
        help="Total simulation duration = n_cycles × 2π/ω.",
    )
    tau = st.slider(
        "Time constant  τ",
        min_value=0.1, max_value=5.0, value=1.0, step=0.1,
        help="τ scales response speed. Equilibria don't change but the trajectory "
             "may lag behind the fold when τ is large.",
    )
    resolution = st.select_slider(
        "Resolution  (bifurcation curve points)",
        options=[500, 1000, 2000, 3000],
        value=2000,
        help="Higher → smoother curves but slower render.",
    )

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION  A — 1-D BIFURCATION DIAGRAM
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def compute_1d_bifurcation(
    w: float, theta: float, n_pts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Numerical continuation: treat y as the free parameter.

    Rearranging the equilibrium condition  0 = -y + w·σ(y+θ) + I  gives
        I(y) = y - w·σ(y+θ).

    This naturally traces the full S-curve (including the fold), avoiding the
    problem that a naive sweep over I with fsolve would miss the middle branch.

    Stability indicator:  ∂f/∂y = -1 + w·σ'(y+θ)
        < 0  →  stable   (solid line)
        > 0  →  unstable (dashed line)

    Returns
    -------
    y_vals   : array of neuron states used as continuation parameter
    I_vals   : corresponding external input values at equilibrium
    stab     : ∂f/∂y array (sign encodes stability)
    """
    y_vals = np.linspace(-8.0, 8.0, n_pts)
    I_vals = y_vals - w * sigma(y_vals + theta)          # from f = 0
    stab   = -1.0 + w * sigma_prime(y_vals + theta)      # ∂f/∂y
    return y_vals, I_vals, stab


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION  B — 2-D CUSP DIAGRAM
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def compute_cusp(
    theta: float, n_pts: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Numerically locate the saddle-node locus in (I, w) parameter space.

    At a saddle-node bifurcation two conditions hold simultaneously:
        Eq1:  f(y, w, I)   = -y + w·σ(y+θ) + I = 0
        Eq2:  ∂f/∂y(y, w)  = -1 + w·σ'(y+θ)    = 0

    For each w > 4 we solve this 2-equation system for (y, I) using fsolve.
    There are two solutions per w (upper/lower fold), giving the left and right
    branches of the cusp in the (I, w) plane.

    Initial guesses come from the quadratic  σ'(u) = 1/w  ⟹
        s² - s + 1/w = 0  ⟹  s = (1 ± √(1-4/w)) / 2,
    where s = σ(y+θ).  These are exact if fsolve didn't exist; here they just
    warm-start the solver.

    Returns
    -------
    w_found  : w values for which the solver converged on both branches
    I_left   : left-fold (lower-I) boundary
    I_right  : right-fold (upper-I) boundary
    """
    w_sweep = np.linspace(4.05, 10.0, n_pts)

    def sn_system(vars: list, w_val: float) -> list:
        """Two-equation saddle-node system to hand to fsolve."""
        y, I = vars
        eq1 = -y + w_val * sigma(y + theta) + I        # f = 0
        eq2 = -1.0 + w_val * sigma_prime(y + theta)    # ∂f/∂y = 0
        return [eq1, eq2]

    w_found, I_left, I_right = [], [], []

    for wv in w_sweep:
        # Discriminant of the quadratic; real roots only when w > 4
        disc = 1.0 - 4.0 / wv
        if disc < 0.0:
            continue

        branch_I = []
        for sign in (+1.0, -1.0):          # two roots → two saddle-nodes
            s0 = (1.0 + sign * np.sqrt(disc)) / 2.0
            s0 = np.clip(s0, 1e-7, 1.0 - 1e-7)        # guard logit
            u0  = np.log(s0 / (1.0 - s0))              # logit: σ(u0) = s0
            y0  = u0 - theta
            I0  = y0 - wv * s0                          # from Eq1 with y0

            try:
                sol, _, ier, _ = fsolve(
                    sn_system, [y0, I0], args=(wv,), full_output=True
                )
                if ier == 1:               # 1 = fsolve converged
                    branch_I.append(sol[1])
            except Exception:
                pass

        if len(branch_I) == 2:
            w_found.append(wv)
            I_left.append(min(branch_I))
            I_right.append(max(branch_I))

    return (
        np.array(w_found),
        np.array(I_left),
        np.array(I_right),
    )


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTATION  C — ODE TRAJECTORY
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def simulate_trajectory(
    w: float, theta: float, tau: float,
    A: float, omega: float, y0: float, n_cycles: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Integrate  τ·dy/dt = -y + w·σ(y+θ) + A·sin(ωt)  with RK45.

    The τ slider scales the time constant: larger τ slows the neuron's
    response, so it may fail to track folds at high ω.

    Returns time array, y(t), and I(t).
    """
    def rhs(t, y_vec):
        y = y_vec[0]
        I_t = A * np.sin(omega * t)
        return [(-y + w * sigma(y + theta) + I_t) / tau]

    T      = n_cycles * 2.0 * np.pi / omega
    t_eval = np.linspace(0.0, T, 8_000)

    sol = solve_ivp(
        rhs,
        t_span=(0.0, T),
        y0=[y0],
        t_eval=t_eval,
        method="RK45",
        rtol=1e-8,
        atol=1e-10,
    )

    I_t = A * np.sin(omega * sol.t)
    return sol.t, sol.y[0], I_t


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def stability_masked(
    y_vals: np.ndarray,
    I_vals: np.ndarray,
    stab: np.ndarray,
    want_stable: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return y and I arrays with NaN where stability doesn't match *want_stable*.
    Plotly treats NaN as line breaks, so disconnected segments render correctly.
    """
    mask  = stab < 0.0 if want_stable else stab >= 0.0
    y_out = np.where(mask, y_vals, np.nan)
    I_out = np.where(mask, I_vals, np.nan)
    return y_out, I_out


def find_sn_I_at_w(w_val: float, w_cusp: np.ndarray,
                   I_lo: np.ndarray, I_hi: np.ndarray
                   ) -> tuple[float | None, float | None]:
    """Interpolate fold-I values at a given w by finding the nearest cusp entry."""
    if len(w_cusp) == 0 or w_val < w_cusp[0]:
        return None, None
    idx = np.searchsorted(w_cusp, w_val)
    idx = min(idx, len(w_cusp) - 1)
    return float(I_lo[idx]), float(I_hi[idx])


def cusp_tip_analytical(theta: float) -> tuple[float, float]:
    """
    Analytical location of the cusp tip at w = 4.
    At w = 4: σ'(y+θ) = 1/4 ⟹ σ(y+θ) = 0.5 ⟹ y+θ = 0 ⟹ y = -θ.
    Then  I = y - w·σ(y+θ) = -θ - 4·0.5 = -θ - 2.
    """
    return (-theta - 2.0, 4.0)   # (I_tip, w_tip)


# ─────────────────────────────────────────────────────────────────────────────
# RUN ALL COMPUTATIONS
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("Computing bifurcation diagrams…"):
    y_bif, I_bif, stab_bif = compute_1d_bifurcation(w, theta, resolution)
    w_cusp, I_cusp_lo, I_cusp_hi = compute_cusp(theta, resolution)
    t1, y1, I1 = simulate_trajectory(w, theta, tau, A, omega, y0_1, n_cycles)
    if show_traj2:
        t2, y2, I2 = simulate_trajectory(w, theta, tau, A, omega, y0_2, n_cycles)

# Pre-compute masked arrays for stable / unstable branches
stable_y, stable_I     = stability_masked(y_bif, I_bif, stab_bif, want_stable=True)
unstable_y, unstable_I = stability_masked(y_bif, I_bif, stab_bif, want_stable=False)

# Fold I values at current w (for warnings)
sn_lo, sn_hi = find_sn_I_at_w(w, w_cusp, I_cusp_lo, I_cusp_hi)

# Analytical cusp tip
I_tip, w_tip = cusp_tip_analytical(theta)

# ─────────────────────────────────────────────────────────────────────────────
# COLORS
# ─────────────────────────────────────────────────────────────────────────────

BLUE    = "royalblue"
ORANGE  = "darkorange"
RED     = "crimson"
GREEN   = "#2ca02c"
PURPLE  = "#9467bd"

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — 2-D CUSP DIAGRAM  (I vs w)
# ─────────────────────────────────────────────────────────────────────────────

fig_cusp = go.Figure()

if len(w_cusp) > 0:
    # ── Shaded bistable region ──────────────────────────────────────────────
    fig_cusp.add_trace(go.Scatter(
        x=np.concatenate([I_cusp_lo, I_cusp_hi[::-1], [I_cusp_lo[0]]]),
        y=np.concatenate([w_cusp,    w_cusp[::-1],    [w_cusp[0]]]),
        fill="toself",
        fillcolor="rgba(65,105,225,0.12)",
        line=dict(width=0),
        name="Bistable region",
        hoverinfo="skip",
    ))
    fig_cusp.add_trace(go.Scatter(
        x=I_cusp_lo, y=w_cusp,
        mode="lines",
        line=dict(color=BLUE, width=2.5),
        name="Left saddle-node fold  (SN⁻)",
        hovertemplate="I = %{x:.3f}<br>w = %{y:.3f}<extra>Left SN fold</extra>",
    ))
    fig_cusp.add_trace(go.Scatter(
        x=I_cusp_hi, y=w_cusp,
        mode="lines",
        line=dict(color=ORANGE, width=2.5),
        name="Right saddle-node fold  (SN⁺)",
        hovertemplate="I = %{x:.3f}<br>w = %{y:.3f}<extra>Right SN fold</extra>",
    ))

# ── Cusp tip marker ──────────────────────────────────────────────────────────
fig_cusp.add_trace(go.Scatter(
    x=[I_tip], y=[w_tip],
    mode="markers",
    marker=dict(size=12, symbol="star", color="black"),
    name=f"Cusp tip  (I={I_tip:.2f}, w=4)",
    hovertemplate=f"Cusp tip<br>I = {I_tip:.3f}<br>w = 4<extra></extra>",
))

# ── Dynamic marker: current w and I range swept by the sinusoidal input ──────
fig_cusp.add_trace(go.Scatter(
    x=[-A, A], y=[w, w],
    mode="lines+markers",
    line=dict(color=GREEN, width=2.5, dash="dash"),
    marker=dict(size=8, color=GREEN),
    name=f"Traj 1  w={w:.1f}, I∈[{-A:.1f},{A:.1f}]",
    hovertemplate="I = %{x:.2f}<br>w = %{y:.2f}<extra>Traj 1 range</extra>",
))
if show_traj2:
    fig_cusp.add_trace(go.Scatter(
        x=[-A, A], y=[w, w],
        mode="lines+markers",
        line=dict(color=PURPLE, width=2.0, dash="dot"),
        marker=dict(size=6, color=PURPLE),
        name=f"Traj 2  (same w)",
        hoverinfo="skip",
    ))

fig_cusp.update_layout(
    title=dict(text="2-D Bifurcation Diagram — Saddle-Node Cusp in (I, w) Space",
               font=dict(size=16)),
    xaxis=dict(title="External Input  I", zeroline=True, zerolinewidth=1),
    yaxis=dict(title="Self-connection Weight  w", zeroline=False),
    height=430,
    hovermode="closest",
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)"),
    margin=dict(t=50, b=40),
)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 2 — 1-D BIFURCATION + TRAJECTORY OVERLAY
# ─────────────────────────────────────────────────────────────────────────────

fig_1d = go.Figure()

# ── Stable branch (solid) ────────────────────────────────────────────────────
fig_1d.add_trace(go.Scatter(
    x=stable_I, y=stable_y,
    mode="lines",
    line=dict(color=BLUE, width=3.0),
    name="Stable equilibria",
    connectgaps=False,
    hovertemplate="I = %{x:.3f}<br>y* = %{y:.3f}<extra>Stable</extra>",
))

# ── Unstable branch (dashed) ─────────────────────────────────────────────────
fig_1d.add_trace(go.Scatter(
    x=unstable_I, y=unstable_y,
    mode="lines",
    line=dict(color=BLUE, width=2.0, dash="dash"),
    name="Unstable equilibria",
    connectgaps=False,
    hovertemplate="I = %{x:.3f}<br>y* = %{y:.3f}<extra>Unstable</extra>",
))

# ── Saddle-node markers on the 1D diagram ────────────────────────────────────
if sn_lo is not None and sn_hi is not None:
    # Find equilibrium y values at the fold points (where stability changes sign)
    sn_transitions = np.where(np.diff(np.sign(stab_bif)))[0]
    sn_markers_I, sn_markers_y = [], []
    for idx in sn_transitions:
        # Linear interpolation to the exact zero crossing
        alpha = -stab_bif[idx] / (stab_bif[idx + 1] - stab_bif[idx])
        I_sn = I_bif[idx] + alpha * (I_bif[idx + 1] - I_bif[idx])
        y_sn = y_bif[idx] + alpha * (y_bif[idx + 1] - y_bif[idx])
        sn_markers_I.append(I_sn)
        sn_markers_y.append(y_sn)

    if sn_markers_I:
        fig_1d.add_trace(go.Scatter(
            x=sn_markers_I, y=sn_markers_y,
            mode="markers+text",
            marker=dict(size=12, symbol="diamond", color="black",
                        line=dict(color="white", width=1.5)),
            text=[f"SN{i+1}" for i in range(len(sn_markers_I))],
            textposition="top center",
            name="Saddle-node points",
            hovertemplate="SN point<br>I = %{x:.3f}<br>y = %{y:.3f}<extra></extra>",
        ))

# ── Trajectory 1 ─────────────────────────────────────────────────────────────
fig_1d.add_trace(go.Scatter(
    x=I1, y=y1,
    mode="lines",
    line=dict(color=GREEN, width=2.0),
    opacity=0.85,
    name=f"Traj 1  y₀={y0_1:.1f}",
    hovertemplate="I(t) = %{x:.3f}<br>y(t) = %{y:.3f}<extra>Traj 1</extra>",
))
fig_1d.add_trace(go.Scatter(
    x=[I1[0]], y=[y1[0]],
    mode="markers",
    marker=dict(size=11, symbol="circle", color=GREEN,
                line=dict(color="white", width=1.5)),
    name=f"Traj 1 start  (y₀={y0_1:.1f})",
    hovertemplate=f"Start: y₀={y0_1:.2f}<extra></extra>",
))

# ── Trajectory 2 ─────────────────────────────────────────────────────────────
if show_traj2:
    fig_1d.add_trace(go.Scatter(
        x=I2, y=y2,
        mode="lines",
        line=dict(color=PURPLE, width=2.0),
        opacity=0.85,
        name=f"Traj 2  y₀={y0_2:.1f}",
        hovertemplate="I(t) = %{x:.3f}<br>y(t) = %{y:.3f}<extra>Traj 2</extra>",
    ))
    fig_1d.add_trace(go.Scatter(
        x=[I2[0]], y=[y2[0]],
        mode="markers",
        marker=dict(size=11, symbol="square", color=PURPLE,
                    line=dict(color="white", width=1.5)),
        name=f"Traj 2 start  (y₀={y0_2:.1f})",
        hovertemplate=f"Start: y₀={y0_2:.2f}<extra></extra>",
    ))

fig_1d.update_layout(
    title=dict(
        text=f"1-D Bifurcation Diagram + Simulated Trajectories  (w={w:.1f}, θ={theta:.1f}, τ={tau:.1f})",
        font=dict(size=16),
    ),
    xaxis=dict(title="External Input  I", zeroline=True, zerolinewidth=1),
    yaxis=dict(title="Neuron State  y", zeroline=True, zerolinewidth=1),
    height=520,
    hovermode="closest",
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)"),
    margin=dict(t=50, b=40),
)

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 3 — TIME SERIES
# ─────────────────────────────────────────────────────────────────────────────

fig_ts = go.Figure()

# Input signal I(t) — same for both trajectories
fig_ts.add_trace(go.Scatter(
    x=t1, y=I1,
    mode="lines",
    line=dict(color="gray", width=1.5, dash="dot"),
    name="Input  I(t)",
    hovertemplate="t = %{x:.2f}<br>I = %{y:.3f}<extra>I(t)</extra>",
))

# y(t) trajectory 1
fig_ts.add_trace(go.Scatter(
    x=t1, y=y1,
    mode="lines",
    line=dict(color=GREEN, width=2.0),
    name=f"y(t) — Traj 1  (y₀={y0_1:.1f})",
    hovertemplate="t = %{x:.2f}<br>y = %{y:.3f}<extra>Traj 1</extra>",
))

# y(t) trajectory 2
if show_traj2:
    fig_ts.add_trace(go.Scatter(
        x=t2, y=y2,
        mode="lines",
        line=dict(color=PURPLE, width=2.0),
        name=f"y(t) — Traj 2  (y₀={y0_2:.1f})",
        hovertemplate="t = %{x:.2f}<br>y = %{y:.3f}<extra>Traj 2</extra>",
    ))

fig_ts.update_layout(
    title=dict(
        text=f"Time Series  y(t) and I(t)  (ω={omega:.1f} rad/s, τ={tau:.1f})",
        font=dict(size=16),
    ),
    xaxis=dict(title="Time  t", zeroline=True, zerolinewidth=1),
    yaxis=dict(title="State  y  /  Input  I", zeroline=True, zerolinewidth=1),
    height=360,
    hovermode="x unified",
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.7)"),
    margin=dict(t=50, b=40),
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE LAYOUT
# ─────────────────────────────────────────────────────────────────────────────

info_col, cusp_col = st.columns([1, 3])

with info_col:
    st.markdown("### What you see")
    bistable = w > 4.0
    if bistable:
        st.success(f"**w = {w:.1f} > 4 → bistable.**  Two stable branches co-exist for certain I values.")
    else:
        st.info(f"**w = {w:.1f} ≤ 4 → monostable.**  Curve is monotone; every I has one stable equilibrium.")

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

    if show_traj2 and bistable:
        st.markdown(
            "**Two trajectories** from different y₀ will settle on "
            "**different stable branches** if the system is bistable — "
            "direct proof of history-dependence."
        )

    st.markdown("---")
    st.markdown(
        "**Top:** Cusp in *(I, w)* space.  \n"
        "**Middle:** S-curve + trajectories.  \n"
        "**Bottom:** Time series y(t)."
    )

with cusp_col:
    st.plotly_chart(fig_cusp, use_container_width=True)

st.plotly_chart(fig_1d, use_container_width=True)
st.plotly_chart(fig_ts, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL BACKGROUND (COLLAPSIBLE)
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("📐  Mathematical background", expanded=False):
    st.latex(
        r"\frac{dy}{dt} = \frac{1}{\tau}\bigl(-y + w\,\sigma(y+\theta) + I\bigr),"
        r"\quad \sigma(x) = \frac{1}{1+e^{-x}}"
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### 1-D Bifurcation (S-curve)")
        st.markdown(
            r"""
Equilibria satisfy $f(y)=0$.  Re-arrange:

$$I(y) = y - w\,\sigma(y+\theta)$$

Treating $y$ as the free parameter traces the entire curve, including the fold.

**Stability** is determined by

$$\frac{\partial f}{\partial y} = -1 + w\,\sigma'(y+\theta)$$

| Sign | Interpretation | Line style |
|------|---------------|------------|
| $< 0$ | stable node | solid |
| $> 0$ | unstable node | dashed |

**Saddle-node (SN)** points are where this derivative changes sign — marked with ◆.
"""
        )

    with c2:
        st.markdown("#### 2-D Cusp & Hysteresis")
        st.markdown(
            r"""
At a saddle-node both conditions hold simultaneously:

$$\begin{cases}
-y + w\,\sigma(y+\theta) + I = 0 \\
-1 + w\,\sigma'(y+\theta) = 0
\end{cases}$$

Solved numerically with `fsolve` for each $w > 4$, seeded analytically.

**Hysteresis**: two trajectories from different $y_0$ settle on different
branches for the same parameters — history determines the outcome.

**τ effect**: larger τ slows the neuron; at high ω the trajectory can no
longer track the fold fast enough → it misses the jump entirely.
"""
        )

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
