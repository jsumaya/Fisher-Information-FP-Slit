"""
example_width_FI.py

Compute Fisher information vs slit width using the FP slit model.
"""

import numpy as np
import matplotlib.pyplot as plt
from src.fp_fisher_model import fp_TM, Q_from_spectrum, fisher_information_width

# Wavelength grid (0.8 to 1.6 microns)
lam_min = 0.8e-6
lam_max = 1.6e-6
num_lam = 801
lam = np.linspace(lam_min, lam_max, num_lam)

# Slit widths to scan (in meters)
w_values_nm = np.linspace(50, 300, 15)
w_values = w_values_nm * 1e-9

FI_vals = []
Q_vals = []

for w in w_values:
    T_spec = fp_TM(lam, w)
    FI_vals.append(fisher_information_width(lam, w))
    _, Q = Q_from_spectrum(lam, T_spec)
    Q_vals.append(Q)

FI_vals = np.array(FI_vals)
Q_vals = np.array(Q_vals)

# Normalize for comparison
FI_norm = FI_vals / np.max(FI_vals)
Q_norm = Q_vals / np.nanmax(Q_vals)

plt.figure(figsize=(6, 4))
plt.plot(w_values_nm, Q_norm, label="Normalized Q(w)")
plt.plot(w_values_nm, FI_norm, "--", label="Normalized FI(w)")
plt.xlabel("Slit width w [nm]")
plt.ylabel("Normalized value")
plt.title("Quality factor and Fisher information vs slit width")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
