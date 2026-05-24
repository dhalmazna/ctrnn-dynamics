"""
2-Neuron CTRNN — Center-Crossing Network (Beer 1995)
Click the bifurcation map to explore dynamics.

System (τ=1, I=0, center-crossing biases):
    θ1 = -(w11 + w21) / 2,  θ2 = -(w22 + w12) / 2
    dy1/dt = -y1 + w11·σ(y1+θ1) + w21·σ(y2+θ2)
    dy2/dt = -y2 + w12·σ(y1+θ1) + w22·σ(y2+θ2)
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy.integrate import solve_ivp


# ─────────────────────────────────────────────────────────────────────────────
# CORE MATHEMATICS
# ─────────────────────────────────────────────────────────────────────────────

def sigma(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500.0, 500.0)))


def sigma_prime(x):
    s = sigma(x)
    return s * (1.0 - s)


def ode_rhs(t, y_vec, w11, w12, w21, w22, th1, th2):
    y1, y2 = y_vec
    s1 = sigma(y1 + th1)
    s2 = sigma(y2 + th2)
    return [-y1 + w11 * s1 + w21 * s2,
            -y2 + w12 * s1 + w22 * s2]


# ─────────────────────────────────────────────────────────────────────────────
# CACHED COMPUTATIONS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def compute_nullclines(w11, w12, w21, w22, th1, th2, n_pts):
    """
    Nullclines in (J1, J2) synaptic input space via continuation.

    y1-nullcline (ẏ1=0), parametrised by y1:
        J1(y1) = y1 - w11·σ(y1+θ1)
        J2(y1) = w12·σ(y1+θ1)
        stable segment: -1 + w11·σ'(y1+θ1) < 0

    y2-nullcline (ẏ2=0), parametrised by y2:
        J1(y2) = w21·σ(y2+θ2)
        J2(y2) = y2 - w22·σ(y2+θ2)
        stable segment: -1 + w22·σ'(y2+θ2) < 0
    """
    y = np.linspace(-8.0, 8.0, n_pts)
    nc1_J1   = y - w11 * sigma(y + th1)
    nc1_J2   = w12 * sigma(y + th1)
    nc1_stab = -1.0 + w11 * sigma_prime(y + th1)
    nc2_J1   = w21 * sigma(y + th2)
    nc2_J2   = y - w22 * sigma(y + th2)
    nc2_stab = -1.0 + w22 * sigma_prime(y + th2)
    return nc1_J1, nc1_J2, nc1_stab, nc2_J1, nc2_J2, nc2_stab


@st.cache_data
def simulate_2neuron(w11, w12, w21, w22, th1, th2, y1_0, y2_0, t_end):
    """Integrate 2-neuron ODE; return trajectory in (y1,y2) and (J1,J2) space."""
    t_eval = np.linspace(0.0, t_end, 10_000)
    sol = solve_ivp(
        ode_rhs, (0.0, t_end), [y1_0, y2_0],
        args=(w11, w12, w21, w22, th1, th2),
        t_eval=t_eval, method="RK45", rtol=1e-8, atol=1e-10,
    )
    y1, y2 = sol.y[0], sol.y[1]
    J1 = w21 * sigma(y2 + th2)
    J2 = w12 * sigma(y1 + th1)
    return sol.t, y1, y2, J1, J2


def nan_mask(x, y, stab, want_stable: bool):
    """NaN-mask arrays so Plotly draws stable/unstable segments separately."""
    m = stab < 0 if want_stable else stab >= 0
    return np.where(m, x, np.nan), np.where(m, y, np.nan)


def secondary_sn_boundaries(w12, w21, n_pts=800):
    """
    Analytically trace secondary saddle-node boundaries (Beer 1995, §3.3.1).

    These occur when the fold tip of one nullcline lies exactly on the other
    nullcline (Beer: "when the edge of the fold of one nullcline crosses the
    other nullcline").

    For w11 > 4 the y1-nullcline has a fold; the fold tips in (J1,J2) space are:
        s1*(1-s1) = 1/w11  →  s1 = (1 ± √(1-4/w11))/2
        J1_tip = log(s1/(1-s1)) + (w11+w21)/2 − w11*s1
        J2_tip = w12*s1
    Tip lies on y2-nullcline iff s2 = J1_tip/w21 ∈ (0,1) and:
        w22 = (J2_tip − log(s2/(1-s2)) − w12/2) / (0.5 − s2)

    Roles of y1 ↔ y2 are swapped for the y2-nullcline fold.
    """
    segs = []

    # Upper and lower fold tips always yield the same boundary curve (provable
    # by symmetry: s1_upper = 1-s1_lower → same w22 after substitution).
    # We use only the lower tip (s_sign=-1) to avoid plotting duplicates.

    # ── y1-nullcline fold tip crossing y2-nullcline ───────────────────────────
    w11_out, w22_out = [], []
    for w11 in np.linspace(4.002, 10.0, n_pts):
        disc = 1.0 - 4.0 / w11
        if disc <= 0:
            continue
        s1 = (1.0 - np.sqrt(disc)) / 2.0          # lower tip
        if not (1e-6 < s1 < 1.0 - 1e-6):
            continue
        th1 = -(w11 + w21) / 2.0
        y1  = np.log(s1 / (1.0 - s1)) - th1
        J1t = y1 - w11 * s1
        J2t = w12 * s1
        if abs(w21) < 1e-12:
            continue
        s2 = J1t / w21
        if not (1e-6 < s2 < 1.0 - 1e-6):
            continue
        denom = 0.5 - s2
        if abs(denom) < 1e-10:
            continue
        w22 = (J2t - np.log(s2 / (1.0 - s2)) - w12 / 2.0) / denom
        if 0.0 <= w22 <= 10.0:
            w11_out.append(w11)
            w22_out.append(w22)
    if len(w11_out) >= 3:
        segs.append((np.array(w11_out), np.array(w22_out)))

    # ── y2-nullcline fold tip crossing y1-nullcline (roles swapped) ───────────
    w11_out2, w22_out2 = [], []
    for w22 in np.linspace(4.002, 10.0, n_pts):
        disc = 1.0 - 4.0 / w22
        if disc <= 0:
            continue
        s2 = (1.0 - np.sqrt(disc)) / 2.0          # lower tip
        if not (1e-6 < s2 < 1.0 - 1e-6):
            continue
        th2 = -(w22 + w12) / 2.0
        y2  = np.log(s2 / (1.0 - s2)) - th2
        J1t = w21 * s2
        J2t = y2 - w22 * s2
        if abs(w12) < 1e-12:
            continue
        s1 = J2t / w12
        if not (1e-6 < s1 < 1.0 - 1e-6):
            continue
        denom = 0.5 - s1
        if abs(denom) < 1e-10:
            continue
        w11 = (J1t - np.log(s1 / (1.0 - s1)) - w21 / 2.0) / denom
        if 0.0 <= w11 <= 10.0:
            w11_out2.append(w11)
            w22_out2.append(w22)
    if len(w11_out2) >= 3:
        segs.append((np.array(w11_out2), np.array(w22_out2)))

    return segs


# ─────────────────────────────────────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────────────────────────────────────

st.title("2-Neuron CTRNN — Center-Crossing Network")
st.caption("Beer (1995) §3.3.1  ·  Use the sidebar sliders to move the point on the bifurcation map")

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("2-Neuron Controls")

    mode = st.radio(
        "Cross-weight configuration",
        ["Symmetric  (w₁₂=1, w₂₁=1)", "Antisymmetric  (w₁₂=1, w₂₁=−1)"],
        key="tw_mode",
        help=(
            "Symmetric → multiple equilibria (up to 9 fixed points).\n"
            "Antisymmetric → limit cycles from Hopf bifurcation."
        ),
    )
    symmetric = "Symmetric" in mode
    w12 = 1.0
    w21 = 1.0 if symmetric else -1.0
    w12w21 = w12 * w21

    st.markdown("---")
    st.subheader("Bifurcation point")
    w11 = st.slider("Self-weight  w₁₁", 0.0, 10.0, 5.5, 0.05, key="tw_w11")
    w22 = st.slider("Self-weight  w₂₂", 0.0, 10.0, 5.5, 0.05, key="tw_w22")

    st.markdown("---")
    st.subheader("Initial conditions")
    y1_0 = st.slider("y₁(0)", -6.0, 6.0, -1.0, 0.1, key="tw_y10")
    y2_0 = st.slider("y₂(0)", -6.0, 6.0,  1.0, 0.1, key="tw_y20")

    st.markdown("---")
    t_end = st.slider("Duration  T", 10.0, 200.0, 100.0, 10.0, key="tw_tend")
    resolution = st.select_slider(
        "Nullcline resolution", [500, 1000, 2000], value=1000, key="tw_res"
    )

# ─────────────────────────────────────────────────────────────────────────────
# FIGURE 1 — BIFURCATION MAP  (w11 vs w22, clickable)
# ─────────────────────────────────────────────────────────────────────────────

# Stability background: central equilibrium is stable iff
# (w11-4)(w22-4) ≥ w12·w21  (Beer 1995, derived from Jacobian det/trace)
_N   = 200
w_ax = np.linspace(0.0, 10.0, _N)
W11g, W22g = np.meshgrid(w_ax, w_ax)
stab_z = np.sign((W11g - 4.0) * (W22g - 4.0) - w12w21).astype(float)

fig_bif = go.Figure()

fig_bif.add_trace(go.Heatmap(
    x=w_ax, y=w_ax, z=stab_z,
    colorscale=[
        [0.0,   "rgba(214,39,40,0.22)"],
        [0.499, "rgba(214,39,40,0.22)"],
        [0.501, "rgba(44,160,44,0.15)"],
        [1.0,   "rgba(44,160,44,0.15)"],
    ],
    zmin=-1, zmax=1, showscale=False, hoverinfo="skip",
))

# Asymptote guides at w11=4, w22=4
fig_bif.add_vline(x=4, line=dict(color="rgba(0,0,0,0.18)", width=1, dash="dot"))
fig_bif.add_hline(y=4, line=dict(color="rgba(0,0,0,0.18)", width=1, dash="dot"))

# ── Saddle-node hyperbola: (w11−4)(w22−4) = w12·w21 ─────────────────────────
# Both branches: left (w11<4) and right (w11>4)
_w11_dense = np.linspace(0.005, 9.995, 4000)
_first_sn = True
for branch in ("left", "right"):
    sel = _w11_dense < 4.0 if branch == "left" else _w11_dense > 4.0
    _w11b = _w11_dense[sel]
    _denom = _w11b - 4.0
    # Skip values too close to the asymptote
    _safe = np.abs(_denom) > 0.04
    _w11b = _w11b[_safe]
    _w22b = 4.0 + w12w21 / (_w11b - 4.0)
    vis = (_w22b >= 0.0) & (_w22b <= 10.0)
    if vis.sum() < 2:
        continue
    fig_bif.add_trace(go.Scatter(
        x=_w11b[vis], y=_w22b[vis], mode="lines",
        line=dict(color="black", width=2.5),
        name="Saddle-node boundary" if _first_sn else None,
        showlegend=_first_sn,
        hovertemplate="w₁₁=%{x:.2f}<br>w₂₂=%{y:.2f}<extra>Saddle-node</extra>",
    ))
    _first_sn = False

# ── Antisymmetric-only boundaries ────────────────────────────────────────────
if not symmetric:
    # Jacobian at center: J = [[-1+w11/4, w21/4], [w12/4, -1+w22/4]]
    # tr(J) = (w11+w22)/4 - 2 = 0  →  w11+w22 = 8  (Hopf boundary)
    # disc  = (w11-w22)²/16 - 1/4 = 0  →  w11-w22 = ±2  (node/spiral boundary)
    # Hopf requires det>0 (no saddle): valid only for |w11-4| < 1, i.e. w11∈(3,5)

    d_half = np.sqrt(abs(w12w21))   # = 1.0  for |w12w21|=1
    w11_h1 = 4.0 - d_half           # = 3.0
    w11_h2 = 4.0 + d_half           # = 5.0

    # Hopf segment (dashed navy, segment between diagonal intersections)
    w11_hopf = np.linspace(w11_h1, w11_h2, 300)
    w22_hopf = 8.0 - w11_hopf
    vis_h = (w11_hopf >= 0) & (w11_hopf <= 10) & (w22_hopf >= 0) & (w22_hopf <= 10)
    if vis_h.sum() > 1:
        fig_bif.add_trace(go.Scatter(
            x=w11_hopf[vis_h], y=w22_hopf[vis_h], mode="lines",
            line=dict(color="navy", width=2.0, dash="dash"),
            name="Hopf boundary  (w₁₁+w₂₂=8)",
            hovertemplate="w₁₁=%{x:.2f}<br>w₂₂=%{y:.2f}<extra>Hopf</extra>",
        ))

    # Extended tr=0 line outside Hopf segment (lighter, for reference)
    for w11_ext_seg in [
        np.linspace(0.0, w11_h1, 150),
        np.linspace(w11_h2, 10.0, 150),
    ]:
        w22_ext = 8.0 - w11_ext_seg
        vis_e = (w22_ext >= 0) & (w22_ext <= 10)
        if vis_e.sum() < 2:
            continue
        fig_bif.add_trace(go.Scatter(
            x=w11_ext_seg[vis_e], y=w22_ext[vis_e], mode="lines",
            line=dict(color="rgba(0,0,128,0.35)", width=1.5, dash="dash"),
            showlegend=False, hoverinfo="skip",
        ))

    # Node/spiral boundary: (w11−w22)² = 4·|w12·w21|  →  w11−w22 = ±2
    d2 = 2.0 * np.sqrt(abs(w12w21))    # = 2.0
    _first_diag = True
    for offset in [+d2, -d2]:
        _w11d = np.linspace(0.0, 10.0, 600)
        _w22d = _w11d - offset
        vis_d = (_w22d >= 0.0) & (_w22d <= 10.0)
        if vis_d.sum() < 2:
            continue
        fig_bif.add_trace(go.Scatter(
            x=_w11d[vis_d], y=_w22d[vis_d], mode="lines",
            line=dict(color="dimgray", width=1.5, dash="dash"),
            name="Node/spiral boundary" if _first_diag else None,
            showlegend=_first_diag,
            hovertemplate=(
                f"w₁₁=%{{x:.2f}}<br>w₂₂=%{{y:.2f}}"
                f"<extra>w₁₁−w₂₂={'+'if offset>0 else ''}{offset:.0f}</extra>"
            ),
        ))
        _first_diag = False

# ── Secondary saddle-node boundaries (fold tip crossing, analytical) ──────────
# Beer §3.3.1: "occur whenever the edge of the fold of one nullcline crosses
# the other nullcline." Separates 1↔3, 3↔5, 5↔9 equilibrium regions.
_sec_segs = secondary_sn_boundaries(w12, w21)
_first_sec = True
for _w11s, _w22s in _sec_segs:
    fig_bif.add_trace(go.Scatter(
        x=_w11s, y=_w22s, mode="lines",
        line=dict(color="rgba(80,80,80,0.75)", width=1.2),
        name="Secondary saddle-node" if _first_sec else None,
        showlegend=_first_sec,
        hovertemplate="w₁₁=%{x:.2f}<br>w₂₂=%{y:.2f}<extra>2nd SN boundary</extra>",
    ))
    _first_sec = False

# ── Region labels ─────────────────────────────────────────────────────────────
label_style = dict(showarrow=False)
if symmetric:
    fig_bif.add_annotation(x=1.5, y=8.5, text="<b>Stable centre</b>",
                           font=dict(color="rgba(44,160,44,0.9)", size=11), **label_style)
    fig_bif.add_annotation(x=7.5, y=1.5, text="<b>Unstable centre</b>",
                           font=dict(color="rgba(214,39,40,0.9)", size=11), **label_style)
else:
    fig_bif.add_annotation(x=1.5, y=9.0, text="<b>Stable centre</b>",
                           font=dict(color="rgba(44,160,44,0.9)", size=11), **label_style)
    fig_bif.add_annotation(x=4.0, y=4.7, text="<b>Hopf / limit cycle</b>",
                           font=dict(color="navy", size=10), **label_style)
    fig_bif.add_annotation(x=8.0, y=2.0, text="<b>Unstable</b>",
                           font=dict(color="rgba(214,39,40,0.9)", size=11), **label_style)

# ── Currently selected (w11, w22) marker ─────────────────────────────────────
fig_bif.add_trace(go.Scatter(
    x=[w11], y=[w22],
    mode="markers",
    marker=dict(size=14, color="crimson", symbol="circle",
                line=dict(color="white", width=2.5)),
    name=f"Selected  (w₁₁={w11:.2f}, w₂₂={w22:.2f})",
    hovertemplate=(
        f"w₁₁={w11:.2f}<br>w₂₂={w22:.2f}<extra>Selected point</extra>"
    ),
))

fig_bif.update_layout(
    title=dict(
        text=f"Bifurcation Map  (w₁₂={w12:+.0f}, w₂₁={w21:+.0f})",
        font=dict(size=15),
    ),
    xaxis=dict(title="Self-weight  w₁₁", range=[0, 10], zeroline=False),
    yaxis=dict(title="Self-weight  w₂₂", range=[0, 10], zeroline=False),
    height=520,
    hovermode="closest",
    legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.88)",
                font=dict(size=11)),
    margin=dict(t=55, b=45),
)

st.plotly_chart(fig_bif, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# DERIVED PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

th1 = -(w11 + w21) / 2.0
th2 = -(w22 + w12) / 2.0

centre_stable = (w11 - 4.0) * (w22 - 4.0) >= w12w21

# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE NULLCLINES + TRAJECTORY
# ─────────────────────────────────────────────────────────────────────────────

with st.spinner("Computing…"):
    nc1_J1, nc1_J2, nc1_stab, nc2_J1, nc2_J2, nc2_stab = compute_nullclines(
        w11, w12, w21, w22, th1, th2, resolution
    )
    t_sim, y1_sim, y2_sim, J1_traj, J2_traj = simulate_2neuron(
        w11, w12, w21, w22, th1, th2, y1_0, y2_0, t_end
    )

# Stability NaN-masks (solid = stable, dashed = unstable)
nc1_J1_s, nc1_J2_s = nan_mask(nc1_J1, nc1_J2, nc1_stab, True)
nc1_J1_u, nc1_J2_u = nan_mask(nc1_J1, nc1_J2, nc1_stab, False)
nc2_J1_s, nc2_J2_s = nan_mask(nc2_J1, nc2_J2, nc2_stab, True)
nc2_J1_u, nc2_J2_u = nan_mask(nc2_J1, nc2_J2, nc2_stab, False)

C_NC1  = "#1f77b4"   # blue   — y1-nullcline
C_NC2  = "#ff7f0e"   # orange — y2-nullcline
C_TRAJ = "#d62728"   # red    — trajectory

# ─────────────────────────────────────────────────────────────────────────────
# STATUS STRIP  (between map and bottom plots)
# ─────────────────────────────────────────────────────────────────────────────

stab_icon = "✅" if centre_stable else "⚠️"
stab_word = "stable" if centre_stable else "unstable"
st.info(
    f"{stab_icon}  **w₁₁={w11:.2f}, w₂₂={w22:.2f}** | "
    f"θ₁={th1:.2f}, θ₂={th2:.2f} | "
    f"Central equilibrium: **{stab_word}**  "
    f"[(w₁₁−4)(w₂₂−4)={( w11-4)*(w22-4):.2f} {'≥' if centre_stable else '<'} "
    f"w₁₂w₂₁={w12w21:.1f}]",
    icon=None,
)

# ─────────────────────────────────────────────────────────────────────────────
# BOTTOM SECTION — two columns
# ─────────────────────────────────────────────────────────────────────────────

col_pp, col_ts = st.columns(2)

# ── LEFT: Phase portrait in (J1, J2) synaptic input space ────────────────────

with col_pp:
    fig_pp = go.Figure()

    # y1-nullcline (stable: solid, unstable: dashed)
    fig_pp.add_trace(go.Scatter(
        x=nc1_J1_s, y=nc1_J2_s, mode="lines",
        line=dict(color=C_NC1, width=2.5), connectgaps=False,
        name="ẏ₁=0  (stable)",
        hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₁=0 stable</extra>",
    ))
    fig_pp.add_trace(go.Scatter(
        x=nc1_J1_u, y=nc1_J2_u, mode="lines",
        line=dict(color=C_NC1, width=1.5, dash="dash"), connectgaps=False,
        name="ẏ₁=0  (unstable)",
        hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₁=0 unstable</extra>",
    ))

    # y2-nullcline (stable: solid, unstable: dashed)
    fig_pp.add_trace(go.Scatter(
        x=nc2_J1_s, y=nc2_J2_s, mode="lines",
        line=dict(color=C_NC2, width=2.5), connectgaps=False,
        name="ẏ₂=0  (stable)",
        hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₂=0 stable</extra>",
    ))
    fig_pp.add_trace(go.Scatter(
        x=nc2_J1_u, y=nc2_J2_u, mode="lines",
        line=dict(color=C_NC2, width=1.5, dash="dash"), connectgaps=False,
        name="ẏ₂=0  (unstable)",
        hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>ẏ₂=0 unstable</extra>",
    ))

    # Trajectory
    fig_pp.add_trace(go.Scatter(
        x=J1_traj, y=J2_traj, mode="lines",
        line=dict(color=C_TRAJ, width=1.8), opacity=0.85,
        name=f"Trajectory  (y₁₀={y1_0:.1f}, y₂₀={y2_0:.1f})",
        hovertemplate="J₁=%{x:.3f}<br>J₂=%{y:.3f}<extra>Trajectory</extra>",
    ))
    fig_pp.add_trace(go.Scatter(
        x=[J1_traj[0]], y=[J2_traj[0]], mode="markers",
        marker=dict(size=10, color="black", symbol="circle",
                    line=dict(color="white", width=1.5)),
        name="Start",
        hovertemplate=f"Start: J₁={J1_traj[0]:.3f}, J₂={J2_traj[0]:.3f}<extra></extra>",
    ))
    fig_pp.add_trace(go.Scatter(
        x=[J1_traj[-1]], y=[J2_traj[-1]], mode="markers",
        marker=dict(size=10, color="darkred", symbol="square",
                    line=dict(color="white", width=1.5)),
        name=f"End  (t={t_end:.0f})",
        hovertemplate=f"End: J₁={J1_traj[-1]:.3f}, J₂={J2_traj[-1]:.3f}<extra></extra>",
    ))

    # J-space is physically bounded: J1 = w21*σ ∈ (min(0,w21), max(0,w21))
    # and J2 = w12*σ ∈ (0, w12). Add a small margin.
    _j1_lo = min(0.0, w21) - 0.08
    _j1_hi = max(0.0, w21) + 0.08
    _j2_lo = min(0.0, w12) - 0.05
    _j2_hi = max(0.0, w12) + 0.08

    fig_pp.update_layout(
        title=dict(
            text=f"Phase Portrait in Synaptic Input Space",
            font=dict(size=13),
        ),
        xaxis=dict(
            title="J₁ = w₂₁·σ(y₂+θ₂)",
            range=[_j1_lo, _j1_hi],
            zeroline=True, zerolinewidth=1, zerolinecolor="rgba(0,0,0,0.3)",
        ),
        yaxis=dict(
            title="J₂ = w₁₂·σ(y₁+θ₁)",
            range=[_j2_lo, _j2_hi],
            zeroline=True, zerolinewidth=1, zerolinecolor="rgba(0,0,0,0.3)",
        ),
        height=480,
        hovermode="closest",
        legend=dict(x=1.01, y=1.0, bgcolor="rgba(255,255,255,0.88)",
                    font=dict(size=11)),
        margin=dict(t=50, b=45, r=170),
    )
    st.plotly_chart(fig_pp, use_container_width=True)

# ── RIGHT: Time series y1(t), y2(t) ──────────────────────────────────────────

with col_ts:
    fig_ts = go.Figure()

    fig_ts.add_trace(go.Scatter(
        x=t_sim, y=y1_sim, mode="lines",
        line=dict(color="#1f77b4", width=2.0),
        name="y₁(t)",
        hovertemplate="t=%{x:.1f}<br>y₁=%{y:.3f}<extra></extra>",
    ))
    fig_ts.add_trace(go.Scatter(
        x=t_sim, y=y2_sim, mode="lines",
        line=dict(color="#ff7f0e", width=2.0),
        name="y₂(t)",
        hovertemplate="t=%{x:.1f}<br>y₂=%{y:.3f}<extra></extra>",
    ))

    fig_ts.update_layout(
        title=dict(text="Time Series", font=dict(size=13)),
        xaxis=dict(title="Time  t"),
        yaxis=dict(title="State  y"),
        height=480,
        hovermode="x unified",
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.88)",
                    font=dict(size=12)),
        margin=dict(t=50, b=45),
    )
    st.plotly_chart(fig_ts, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL BACKGROUND (COLLAPSIBLE)
# ─────────────────────────────────────────────────────────────────────────────

with st.expander("Mathematical background", expanded=False):
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Center-crossing biases")
        st.latex(
            r"\theta_1 = -\frac{w_{11}+w_{21}}{2}, \quad"
            r"\theta_2 = -\frac{w_{22}+w_{12}}{2}"
        )
        st.markdown(
            r"These place the central equilibrium at $\sigma(y_i^*+\theta_i)=0.5$, "
            "keeping the analysis symmetric."
        )
        st.markdown("#### Synaptic input space")
        st.latex(
            r"J_1 = w_{21}\,\sigma(y_2+\theta_2), \quad"
            r"J_2 = w_{12}\,\sigma(y_1+\theta_1)"
        )
        st.markdown(
            r"Nullclines in $(J_1,J_2)$ are shifted S-curves. "
            "Equilibria appear as intersections."
        )

    with c2:
        st.markdown("#### Bifurcation boundaries (Jacobian at centre, σ′=¼)")
        st.latex(r"J = \begin{pmatrix} -1+\tfrac{w_{11}}{4} & \tfrac{w_{21}}{4} \\"
                 r"\tfrac{w_{12}}{4} & -1+\tfrac{w_{22}}{4} \end{pmatrix}")
        st.markdown("**Saddle-node** (det J = 0):")
        st.latex(r"(w_{11}-4)(w_{22}-4) = w_{12}\,w_{21}")
        st.markdown("**Hopf** (tr J = 0, det J > 0) — antisymmetric only:")
        st.latex(r"w_{11}+w_{22}=8, \quad |w_{11}-w_{22}|<2\sqrt{|w_{12}w_{21}|}")
        st.markdown("**Node/spiral boundary** (disc = 0):")
        st.latex(r"(w_{11}-w_{22})^2 = 4\,|w_{12}\,w_{21}|")

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    f"w₁₁={w11:.2f}, w₂₂={w22:.2f}, w₁₂={w12:+.0f}, w₂₁={w21:+.0f}  ·  "
    f"θ₁={th1:.2f}, θ₂={th2:.2f}  ·  "
    "Beer (1995) · Trajectories: scipy solve_ivp (RK45)"
)
