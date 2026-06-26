import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

# Constants
g = 9.81          # gravitational acceleration [m/s^2]
rho = 1.225       # air density [kg/m^3]
S = 17.53         # wing area [m^2]
m = 650           # assumed aircraft mass [kg]
W = m * g         # weight [N]

# Aerodynamic model
CD0 = 0.015       # zero-lift drag coefficient
k = 0.045         # induced drag factor

# Initial conditions
V0 = 30.0         # initial airspeed [m/s], equal to 108 km/h
gamma0 = 0.0      # initial flight path angle [rad]
h0 = 350.0        # initial altitude [m]

# Trim lift coefficient
CL_trim = W / (0.5 * rho * V0**2 * S)

# Disturbance in angle of attack represented as constant CL increase
dCL = 0.10
CL = CL_trim + dCL

# Simulation settings
dt = 0.01         # time step [s]
t_end = 220       # simulation time [s]
t = np.arange(0, t_end + dt, dt)
N = len(t)

# Initialize arrays
V = np.zeros(N)
gamma = np.zeros(N)
h = np.zeros(N)

V[0] = V0
gamma[0] = gamma0
h[0] = h0

# Numerical integration
for i in range(N - 1):
    CD = CD0 + k * CL**2
    L = 0.5 * rho * V[i]**2 * S * CL
    D = 0.5 * rho * V[i]**2 * S * CD

    Vdot = -(D / W) * g - g * np.sin(gamma[i])
    gammadot = (g / V[i]) * ((L / W) - np.cos(gamma[i]))
    hdot = V[i] * np.sin(gamma[i])

    V[i + 1] = V[i] + Vdot * dt
    gamma[i + 1] = gamma[i] + gammadot * dt
    h[i + 1] = h[i] + hdot * dt

# Unit conversion
V_kmh = V * 3.6
gamma_deg = gamma * 180 / np.pi

# Estimate phugoid period from airspeed peaks
peaks, _ = find_peaks(V_kmh, distance=20)
if len(peaks) >= 2:
    T = np.mean(np.diff(t[peaks]))
    omega = 2 * np.pi / T
else:
    T = np.nan
    omega = np.nan

# Print results
print(f"Trim CL = {CL_trim:.3f}")
print(f"Disturbed CL = {CL:.3f}")
print(f"Estimated phugoid period = {T:.1f} s")
print(f"Estimated angular frequency = {omega:.4f} rad/s")

# Plot airspeed
plt.figure()
plt.plot(t, V_kmh, linewidth=1.5)
plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('Airspeed [km/h]')
plt.title('Nonlinear Phugoid Response - Airspeed')

# Plot flight path angle
plt.figure()
plt.plot(t, gamma_deg, linewidth=1.5)
plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('Flight path angle γ [deg]')
plt.title('Nonlinear Phugoid Response - Flight Path Angle')

# Plot altitude
plt.figure()
plt.plot(t, h, linewidth=1.5)
plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('Altitude [m]')
plt.title('Nonlinear Phugoid Response - Altitude')

# Combined plot
plt.figure()
plt.subplot(3, 1, 1)
plt.plot(t, V_kmh, linewidth=1.5)
plt.grid(True)
plt.ylabel('V [km/h]')
plt.title('Nonlinear Phugoid Response')

plt.subplot(3, 1, 2)
plt.plot(t, gamma_deg, linewidth=1.5)
plt.grid(True)
plt.ylabel('γ [deg]')

plt.subplot(3, 1, 3)
plt.plot(t, h, linewidth=1.5)
plt.grid(True)
plt.xlabel('Time [s]')
plt.ylabel('h [m]')

plt.tight_layout()
plt.show()