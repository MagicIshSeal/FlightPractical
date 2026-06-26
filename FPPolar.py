"""
polar_digitizer.py  –  ASK-21 edition
======================================
Digitise a scanned airspeed polar (PNG) → CL–CD curve → drag-polar fit.
Also produces:
  • best-glide annotation on the airspeed polar and CL–CD plot
  • wind-effect sketch showing how head-/tailwind shifts the optimum

Workflow
--------
1.  Open image. Click calibration points for both axes when prompted.
2.  Click along the polar curve; press ENTER when done.
3.  Script converts (V, w) → (CL, CD), fits the parabolic drag polar,
    finds best glide, and saves four output PNGs.

Dependencies
------------
    pip install numpy scipy matplotlib pillow

Usage
-----
    python polar_digitizer.py [path/to/polar.png]
"""

import sys, os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as mpatches
from scipy.optimize import curve_fit, minimize_scalar
from scipy.interpolate import UnivariateSpline

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION  –  ASK-21, edit MASS and RHO for your flight
# ─────────────────────────────────────────────────────────────────────────────

RHO        = 1.225      # kg/m³  ISA sea level (Haamstede ~0 m MSL → fine)

# ASK-21 geometry (Schleicher data sheet)
WING_AREA  = 17.95      # m²
WINGSPAN   = 17.00      # m
AR         = WINGSPAN**2 / WING_AREA   # ≈ 16.10

# All-up mass for YOUR flight  ← adjust to actual value from flight card
MASS       = 555.0      # kg  (e.g. two crew 80+80 kg + 360 kg empty + equipment)
WEIGHT     = MASS * 9.80665   # N
WS         = WEIGHT / WING_AREA       # wing loading  N/m²

# Axis units of the polar you are scanning
X_UNIT_FACTOR = 1.0 / 3.6    # km/h → m/s  (set 1.0 if already m/s)
Y_UNIT_FACTOR = 1.0           # m/s  → m/s  (set 1/3.6 if y-axis is km/h)

# Wind speeds used in the wind-effect sketch  [m/s]
WIND_SPEEDS = {"Headwind": 5.0, "Tailwind": 5.0}   # ← change as desired

# ─────────────────────────────────────────────────────────────────────────────


# ── Utility: file picker ──────────────────────────────────────────────────────

def pick_image():
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        return sys.argv[1]
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk(); root.withdraw()
        path = filedialog.askopenfilename(
            title="Select airspeed polar image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if not path:
            sys.exit("No file selected.")
        return path
    except Exception:
        sys.exit("Usage:  python polar_digitizer.py polar.png")


# ── Calibration & digitisation ────────────────────────────────────────────────

def calibrate_axis(label, n_points=2):
    print(f"\n── {label} calibration ──")
    print(f"  Click {n_points} points on this axis and enter the real-world value.")
    plt.title(f"CALIBRATION – click {n_points} {label} points", color="red")
    plt.draw()
    pts  = plt.ginput(n_points, timeout=0)
    real = [float(input(f"  Value at point {i+1} (px={p[0]:.1f},{p[1]:.1f})): "))
            for i, p in enumerate(pts)]
    return np.array(pts), np.array(real)


def build_transform(cal_x_px, cal_x_real, cal_y_px, cal_y_real):
    cols = cal_x_px[:, 0]
    sx   = (cal_x_real[1] - cal_x_real[0]) / (cols[1] - cols[0])
    rows = cal_y_px[:, 1]
    sy   = (cal_y_real[1] - cal_y_real[0]) / (rows[1] - rows[0])

    def px2x(col): return cal_x_real[0] + sx * (col - cols[0])
    def px2y(row): return cal_y_real[0] + sy * (row - rows[0])
    return px2x, px2y


def digitise_curve(px2x, px2y):
    print("\n── Curve digitisation ──")
    print("  Click along the polar curve.  Press ENTER when done.")
    plt.title("DIGITISE – click along polar, then press ENTER", color="green")
    plt.draw()
    pts  = plt.ginput(-1, timeout=0)
    if not pts:
        sys.exit("No curve points selected.")
    pts  = np.array(pts)
    V_ms = np.array([px2x(p[0]) for p in pts]) * X_UNIT_FACTOR
    w_ms = np.array([px2y(p[1]) for p in pts]) * Y_UNIT_FACTOR
    order = np.argsort(V_ms)
    return V_ms[order], w_ms[order]


# ── Physics ───────────────────────────────────────────────────────────────────

def polar_to_clcd(V_ms, w_ms):
    """
    Steady glide:
        sin γ = w/V,   cos γ = √(1 – (w/V)²)
        CL = 2W cosγ / (ρ V² S)
        CD = 2W sinγ / (ρ V² S)
    """
    sin_g = w_ms / V_ms
    cos_g = np.sqrt(np.maximum(1.0 - sin_g**2, 1e-9))
    q     = 0.5 * RHO * V_ms**2
    CL    = WEIGHT * cos_g / (q * WING_AREA)
    CD    = WEIGHT * sin_g / (q * WING_AREA)
    return CL, CD


def drag_polar_model(CL, CD0, k):
    """CD = CD0 + k·CL²   with  k = 1/(π·AR·e)"""
    return CD0 + k * CL**2


def fit_drag_polar(CL, CD):
    p0    = [0.013, 1.0 / (np.pi * AR * 0.85)]
    popt, pcov = curve_fit(drag_polar_model, CL, CD, p0=p0,
                           bounds=([0, 0], [0.15, 0.5]))
    CD0, k = popt
    e      = 1.0 / (k * np.pi * AR)
    return CD0, k, e, np.sqrt(np.diag(pcov))


# ── Best-glide analysis ────────────────────────────────────────────────────────

def find_best_glide(spl, V_min, V_max, V_wind_ms=0.0):
    """
    Minimise  tan γ_ground = w(V) / (V − V_wind).

    V_wind > 0  →  headwind  (ground speed reduced)
    V_wind < 0  →  tailwind  (ground speed increased)

    Returns V_bg [m/s], w_bg [m/s], (L/D)_max_ground.
    """
    lo = max(V_min, V_wind_ms + 0.5)
    res = minimize_scalar(
        lambda V: float(spl(V)) / (V - V_wind_ms),
        bounds=(lo, V_max),
        method="bounded"
    )
    V_bg = res.x
    w_bg = float(spl(V_bg))
    ld   = (V_bg - V_wind_ms) / w_bg
    return V_bg, w_bg, ld


def smooth_spline(V_ms, w_ms, n=400):
    spl = UnivariateSpline(V_ms, w_ms, s=len(V_ms) * 0.04, k=4)
    V_s = np.linspace(V_ms.min(), V_ms.max(), n)
    return V_s, spl(V_s), spl


# ── Plotting helpers ──────────────────────────────────────────────────────────

def tangent_line_endpoints(V_wind, V_bg, w_bg, V_range):
    """Return two (V, w) endpoints for the tangent line through (V_wind,0)→(V_bg,w_bg)."""
    slope = w_bg / (V_bg - V_wind)
    V_lo  = max(V_range[0], V_wind)
    V_hi  = V_range[1]
    w_lo  = slope * (V_lo - V_wind)
    w_hi  = slope * (V_hi - V_wind)
    return [V_lo, V_hi], [w_lo, w_hi]


# ── Figure: annotated airspeed polar ─────────────────────────────────────────

def plot_airspeed_polar(V_ms, w_ms, V_s, w_s, V_bg, w_bg, ld_max):
    fig, ax = plt.subplots(figsize=(10, 6))

    # --- polar curve & digitised points ---
    ax.scatter(V_ms * 3.6, w_ms, s=20, color="steelblue",
               zorder=4, label="Digitised points")
    ax.plot(V_s * 3.6, w_s, color="steelblue", lw=2, label="Spline fit")

    # --- best-glide tangent from origin (V_wind = 0) ---
    Vt, wt = tangent_line_endpoints(0.0, V_bg, w_bg,
                                     [0.0, V_ms.max()])
    ax.plot([v * 3.6 for v in Vt], wt,
            color="crimson", lw=1.8, ls="--",
            label=fr"Best-glide tangent  $(L/D)_{{max}}={ld_max:.1f}$")
    ax.plot([0], [0], marker="o", color="crimson", ms=6, zorder=5)  # origin

    # --- best-glide point marker ---
    ax.scatter([V_bg * 3.6], [w_bg], s=90, color="crimson",
               zorder=6, label=f"Best glide  V={V_bg*3.6:.1f} km/h,  w={w_bg:.2f} m/s")
    ax.annotate(
        f"  $V_{{bg}}$ = {V_bg*3.6:.1f} km/h\n"
        f"  $w$ = {w_bg:.3f} m/s\n"
        f"  $(L/D)_{{max}}$ = {ld_max:.1f}",
        xy=(V_bg * 3.6, w_bg),
        xytext=(V_bg * 3.6 + 8, w_bg - 0.05),
        fontsize=9,
        arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2),
        color="crimson",
    )

    ax.invert_yaxis()
    ax.set_xlabel("Airspeed  $V$  [km/h]", fontsize=12)
    ax.set_ylabel("Sink rate  $w$  [m/s]  ↓", fontsize=12)
    ax.set_title("ASK-21  Airspeed Polar – best glide annotated", fontsize=13)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("airspeed_polar.png", dpi=150)
    print("  Saved: airspeed_polar.png")
    return fig


# ── Figure: CL–CD drag polar with best-glide point ───────────────────────────

def plot_drag_polar(CL, CD, CD0, k, e, perr, V_bg, w_bg):
    CL_bg, CD_bg = polar_to_clcd(np.array([V_bg]), np.array([w_bg]))
    CL_fit = np.linspace(0, max(CL.max(), CL_bg[0]) * 1.12, 400)
    CD_fit = drag_polar_model(CL_fit, CD0, k)

    # CL at best glide from fit: d(CL/CD)/dCL = 0  →  CL_bg = sqrt(CD0/k)
    CL_bg_fit = np.sqrt(CD0 / k)
    CD_bg_fit = drag_polar_model(CL_bg_fit, CD0, k)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── left: CL vs CD ──
    ax = axes[0]
    ax.scatter(CD, CL, s=22, color="steelblue", zorder=4, label="From polar")
    ax.plot(CD_fit, CL_fit, color="crimson", lw=2,
            label=rf"$C_D = {CD0:.5f} + {k:.5f}\,C_L^2$")

    # best-glide tangent line through origin on CL–CD plot
    # The tangent condition gives slope (L/D)_max = CL_bg/CD_bg
    ld_bg = CL_bg_fit / CD_bg_fit
    cd_lo, cd_hi = 0.0, CD_fit.max() * 1.05
    ax.plot([cd_lo, cd_hi], [ld_bg * cd_lo, ld_bg * cd_hi],
            color="darkorange", lw=1.6, ls="--",
            label=fr"$(L/D)_{{max}}$ tangent  = {ld_bg:.1f}")

    # mark best-glide point on fit curve
    ax.scatter([CD_bg_fit], [CL_bg_fit], s=90, color="darkorange",
               zorder=6, label=f"Best glide: $C_L$={CL_bg_fit:.4f}, $C_D$={CD_bg_fit:.5f}")
    ax.annotate(
        f"$C_L$ = {CL_bg_fit:.4f}\n$C_D$ = {CD_bg_fit:.5f}\n$(L/D)$ = {ld_bg:.1f}",
        xy=(CD_bg_fit, CL_bg_fit),
        xytext=(CD_bg_fit + 0.003, CL_bg_fit - 0.08),
        fontsize=8.5,
        arrowprops=dict(arrowstyle="->", color="darkorange", lw=1.2),
        color="darkorange",
    )

    ax.set_xlabel(r"$C_D$", fontsize=13)
    ax.set_ylabel(r"$C_L$", fontsize=13)
    ax.set_title(r"$C_L$–$C_D$ Drag Polar", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)

    textstr = (rf"$C_{{D0}} = {CD0:.5f} \pm {perr[0]:.5f}$" + "\n"
               rf"$k = {k:.5f} \pm {perr[1]:.5f}$" + "\n"
               rf"$e = {e:.4f}$" + "\n"
               rf"$AR = {AR:.2f}$" + "\n"
               rf"$\pi A e = {1/k:.3f}$")
    ax.text(0.97, 0.05, textstr, transform=ax.transAxes, fontsize=8.5,
            va="bottom", ha="right",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

    # ── right: linearised CD vs CL² ──
    ax2 = axes[1]
    CL2 = CL**2
    ax2.scatter(CL2, CD, s=22, color="steelblue", zorder=4,
                label=r"Data  ($C_D$ vs $C_L^2$)")
    CL2_line = np.linspace(0, (CL_fit.max())**2, 400)
    ax2.plot(CL2_line, CD0 + k * CL2_line, color="crimson", lw=2,
             label=rf"Fit  ($C_{{D0}}={CD0:.5f}$, $k={k:.5f}$)")
    # mark best-glide on linearised plot
    ax2.scatter([CL_bg_fit**2], [CD_bg_fit], s=90, color="darkorange",
                zorder=6, label=f"Best glide point")

    ax2.set_xlabel(r"$C_L^2$", fontsize=13)
    ax2.set_ylabel(r"$C_D$", fontsize=13)
    ax2.set_title(r"Linearised drag polar  ($C_D$ vs $C_L^2$)", fontsize=13)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(left=0)
    ax2.set_ylim(bottom=0)

    fig.suptitle("ASK-21  Drag Polar Fit", fontsize=14)
    fig.tight_layout()
    fig.savefig("drag_polar_fit.png", dpi=150, bbox_inches="tight")
    print("  Saved: drag_polar_fit.png")
    return fig


# ── Figure: wind-effect sketch ────────────────────────────────────────────────

def plot_wind_effect(spl, V_ms, w_ms):
    """
    Sketch showing how head- and tailwind shift the optimum glide speed.

    The ground-speed axis is shifted:  V_ground = V_air − V_wind
    → best-glide tangent origin moves from (0,0) to (V_wind, 0).
      Headwind V_wind > 0  → origin moves RIGHT  → tangent touches at higher V
      Tailwind V_wind < 0  → origin moves LEFT   → tangent touches at lower V
    """
    V_hw = WIND_SPEEDS["Headwind"]    # m/s
    V_tw = WIND_SPEEDS["Tailwind"]    # m/s

    V_s  = np.linspace(V_ms.min(), V_ms.max(), 500)
    w_s  = spl(V_s)

    # --- find the three optimal points ---
    V_bg0,   w_bg0,   ld0   = find_best_glide(spl, V_ms.min(), V_ms.max(), 0.0)
    V_bg_hw, w_bg_hw, ld_hw = find_best_glide(spl, V_ms.min(), V_ms.max(),  V_hw)
    V_bg_tw, w_bg_tw, ld_tw = find_best_glide(spl, V_ms.min(), V_ms.max(), -V_tw)

    fig, ax = plt.subplots(figsize=(11, 7))

    # polar curve
    ax.plot(V_s * 3.6, w_s, color="steelblue", lw=2.5, zorder=3, label="Airspeed polar")

    # ── tangent lines ──
    def draw_tangent(V_wind_ms, V_bg, w_bg, color, label, ls="-"):
        Vt, wt = tangent_line_endpoints(V_wind_ms, V_bg, w_bg,
                                         [min(V_wind_ms, V_ms.min()), V_ms.max()])
        ax.plot([v * 3.6 for v in Vt], wt,
                color=color, lw=1.8, ls=ls, zorder=4, label=label)
        # mark tangent origin (shifted coordinate origin)
        ax.plot([V_wind_ms * 3.6], [0.0], marker="o", ms=7,
                color=color, zorder=6)
        # mark tangent point on curve
        ax.scatter([V_bg * 3.6], [w_bg], s=80, color=color, zorder=7)
        # vertical dashed drop to x-axis
        ax.plot([V_bg * 3.6, V_bg * 3.6], [0, w_bg],
                color=color, lw=0.9, ls=":", zorder=3)

    draw_tangent(0.0,  V_bg0,   w_bg0,   "crimson",    f"No wind  $(L/D)_{{max}}$={ld0:.1f}")
    draw_tangent( V_hw, V_bg_hw, w_bg_hw, "darkorange",
                  f"Headwind {V_hw*3.6:.0f} km/h  $(L/D_{{gnd}})$={ld_hw:.1f}", ls="--")
    draw_tangent(-V_tw, V_bg_tw, w_bg_tw, "seagreen",
                  f"Tailwind {V_tw*3.6:.0f} km/h  $(L/D_{{gnd}})$={ld_tw:.1f}", ls="-.")

    # ── x-axis speed annotations ──
    for V_bg, color, txt in [
        (V_bg_tw,  "seagreen",   f"{V_bg_tw*3.6:.1f}"),
        (V_bg0,    "crimson",    f"{V_bg0*3.6:.1f}"),
        (V_bg_hw,  "darkorange", f"{V_bg_hw*3.6:.1f}"),
    ]:
        ax.text(V_bg * 3.6, -0.06, txt + " km/h",
                ha="center", va="top", fontsize=8, color=color,
                transform=ax.get_xaxis_transform())

    # ── wind origin labels ──
    for V_w, color, lbl in [
        ( V_hw,  "darkorange", f"Headwind\norigin\n+{V_hw*3.6:.0f} km/h"),
        (-V_tw,  "seagreen",   f"Tailwind\norigin\n−{V_tw*3.6:.0f} km/h"),
    ]:
        ax.annotate(lbl,
                    xy=(V_w * 3.6, 0.0),
                    xytext=(V_w * 3.6, -0.35),
                    fontsize=8, color=color, ha="center",
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.0))

    # ── horizontal arrow showing headwind shift ──
    yarr = -0.22
    ax.annotate("",
        xy=(V_bg_hw * 3.6, yarr), xytext=(V_bg0 * 3.6, yarr),
        arrowprops=dict(arrowstyle="->", color="darkorange", lw=1.5))
    ax.text((V_bg0 + V_bg_hw) / 2 * 3.6, yarr - 0.03,
            "fly faster →", ha="center", fontsize=8, color="darkorange")

    ax.annotate("",
        xy=(V_bg_tw * 3.6, yarr), xytext=(V_bg0 * 3.6, yarr),
        arrowprops=dict(arrowstyle="->", color="seagreen", lw=1.5))
    ax.text((V_bg0 + V_bg_tw) / 2 * 3.6, yarr - 0.03,
            "← fly slower", ha="center", fontsize=8, color="seagreen")

    # ── formatting ──
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("Airspeed  $V$  [km/h]", fontsize=12)
    ax.set_ylabel("Sink rate  $w$  [m/s]  ↓", fontsize=12)
    ax.set_title(
        "Effect of head- and tailwind on best-glide speed (ASK-21)\n"
        r"Origin of tangent shifts to $(V_{wind},\,0)$:  "
        r"headwind $\rightarrow$ fly faster,  tailwind $\rightarrow$ fly slower",
        fontsize=11)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("wind_effect.png", dpi=150)
    print("  Saved: wind_effect.png")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    image_path = pick_image()
    img = mpimg.imread(image_path)

    matplotlib.use("TkAgg")   # swap to "Qt5Agg" on KDE Plasma if preferred
    fig0, ax0 = plt.subplots(figsize=(12, 8))
    ax0.imshow(img)
    ax0.set_title("CALIBRATION – follow terminal instructions", color="red")
    plt.tight_layout(); plt.ion(); plt.show()

    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║  ASK-21 Airspeed Polar Digitiser                            ║")
    print("╚══════════════════════════════════════════════════════════════╝")
    print(f"\n  ρ={RHO} kg/m³  |  S={WING_AREA} m²  |  b={WINGSPAN} m"
          f"  |  AR={AR:.2f}  |  m={MASS} kg  |  W/S={WS:.1f} N/m²\n")

    # Step 1 – calibrate
    print("STEP 1 – X-axis calibration (click 2 airspeed ticks, enter km/h values)")
    cal_x_px, cal_x_real = calibrate_axis("X-axis (airspeed)")

    print("\nSTEP 2 – Y-axis calibration (click 2 sink-rate ticks, enter m/s values ↓ positive)")
    cal_y_px, cal_y_real = calibrate_axis("Y-axis (sink rate)")

    px2x, px2y = build_transform(cal_x_px, cal_x_real, cal_y_px, cal_y_real)

    # Step 2 – digitise
    print("\nSTEP 3 – Click along the polar curve, press ENTER when done")
    V_ms, w_ms = digitise_curve(px2x, px2y)
    plt.close(fig0)

    print(f"\n  {len(V_ms)} points digitised.")
    print(f"  V : {V_ms.min()*3.6:.1f}–{V_ms.max()*3.6:.1f} km/h")
    print(f"  w : {w_ms.min():.3f}–{w_ms.max():.3f} m/s")

    # Step 3 – physics
    CL, CD = polar_to_clcd(V_ms, w_ms)
    CD0, k, e, perr = fit_drag_polar(CL, CD)
    V_s, w_s, spl   = smooth_spline(V_ms, w_ms)
    V_bg, w_bg, ld  = find_best_glide(spl, V_ms.min(), V_ms.max())

    # Step 4 – analytical best-glide from fit (for the report table)
    CL_bg_fit = np.sqrt(CD0 / k)
    CD_bg_fit = drag_polar_model(CL_bg_fit, CD0, k)
    ld_fit    = CL_bg_fit / CD_bg_fit

    print("\n  ┌────────────────────────────────────────────────┐")
    print("  │  DRAG POLAR FIT   CD = CD0 + k·CL²            │")
    print("  ├────────────────────────────────────────────────┤")
    print(f"  │  CD0        = {CD0:.5f}  (±{perr[0]:.5f})         │")
    print(f"  │  k          = {k:.5f}  (±{perr[1]:.5f})         │")
    print(f"  │  e (Oswald) = {e:.4f}                          │")
    print(f"  │  AR         = {AR:.4f}                          │")
    print(f"  │  π·A·e      = {1/k:.4f}                          │")
    print("  ├────────────────────────────────────────────────┤")
    print("  │  BEST GLIDE (numerical, from spline)           │")
    print(f"  │  V_bg       = {V_bg*3.6:.1f} km/h                    │")
    print(f"  │  w_bg       = {w_bg:.4f} m/s                    │")
    print(f"  │  (L/D)_max  = {ld:.2f}                          │")
    print("  ├────────────────────────────────────────────────┤")
    print("  │  BEST GLIDE (analytical, from fit)             │")
    print(f"  │  CL_bg      = {CL_bg_fit:.4f}                          │")
    print(f"  │  CD_bg      = {CD_bg_fit:.5f}                         │")
    print(f"  │  (L/D)_max  = {ld_fit:.2f}                          │")
    print("  └────────────────────────────────────────────────┘")

    # Step 5 – plots
    print("\n  Generating figures …")
    plot_airspeed_polar(V_ms, w_ms, V_s, w_s, V_bg, w_bg, ld)
    plot_drag_polar(CL, CD, CD0, k, e, perr, V_bg, w_bg)
    plot_wind_effect(spl, V_ms, w_ms)

    plt.show()
    print("\n  Done.  Output files: airspeed_polar.png | drag_polar_fit.png | wind_effect.png\n")


if __name__ == "__main__":
    main()