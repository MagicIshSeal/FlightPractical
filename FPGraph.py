import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import FPImport as fpi
from scipy.optimize import curve_fit

df, meta = fpi.load("flight2.bin")

df.to_csv("flight2.csv")
image = plt.imread('img.png')

# plt.figure(figsize=(10, 5))
# plt.plot(df["t_elapsed_s"], df["alt_gps_m"], color="green", linewidth=1)
# plt.title(f"Altitude Profile on {meta['date']}")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Altitude (m)")
# plt.grid()

# plt.figure(figsize=(10, 5))
# plt.plot(df["t_elapsed_s"], df["ground_speed_ms"], color="blue", linewidth=1)
# plt.title(f"Ground Speed Profile on {meta['date']}")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Ground Speed (m/s)")
# plt.grid()

# plt.figure(figsize=(10, 5))
# plt.plot(df["t_elapsed_s"], df["fpa (deg)"], color="red", linewidth=1)
# plt.title(f"Flight Path Angle Profile on {meta['date']}")
# plt.xlabel("Time (seconds)")
# plt.ylabel("Flight Path Angle (degrees)")
# plt.grid()

# plt.figure(figsize=(10, 5))
# plt.plot(new_df["t_elapsed_s"], new_df["alt_gps_m"], color="green", linewidth=1)
# plt.title(f"Altitude Profile on {meta['date']}")
# plt.xlabel("Time (minutes)")
# plt.ylabel("Altitude (m)")
# plt.grid()

# new_df = df[(df["vert_speed_ms"] < 0) & (df["ground_speed_kph"] > 50) ]
airspd = np.array([90, 93,90])
vert = np.array([-0.8, -1.1, -0.9])

stlspd = np.array([14, 20, 20])*3.6
stlvert = np.array([-1.8, -1, -1.1])

x = np.concatenate((airspd, stlspd))
y = np.concatenate((vert, stlvert))

def quadratic(x, a, b, c):
    return a * x**2 + b * x + c

params, _ = curve_fit(quadratic, x, y)
a, b, c = params

# Generate points for the fitted curve
x_fit = np.linspace(min(x), 200, 1000)
y_fit = quadratic(x_fit, *params)

plt.figure(figsize=(10, 5))
#plt.scatter(df["ground_speed_kph"], df["vert_speed_ms"], color="blue", linewidth=1)
plt.scatter(airspd, vert, color="blue", linewidth=1, label="Polar Points")
plt.scatter(stlspd, stlvert, color="red", linewidth=1, label="Stall Points")
plt.plot(x_fit, y_fit, color="black", linestyle="--", label=f"Fit: y = {a:.4f}x² + {b:.4f}x + {c:.4f}")
plt.imshow(image, extent=[0, 200, -3, 0], aspect='auto')
plt.title(f"Vertical Speed vs. Ground Speed on {meta['date']}")
plt.legend()
plt.xlabel("Ground Speed (km/h)")
plt.ylabel("Vertical Speed (m/s)")
plt.xlim(00, 200)
plt.ylim(-3,0)
plt.grid()


plt.show()
