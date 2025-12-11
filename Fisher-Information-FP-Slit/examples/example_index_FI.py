"""
example_index_FI.py

Compute Fisher information vs external refractive index for a fixed slit width.
"""

import numpy as np
import matplotlib.pyplot as plt
from src.fp_fisher_model import fp_TM, fisher_information_index

# Wavelength grid (0.8 to 1.6 microns)
lam_min = 0.8e-6
lam_max = 1.6e-6
num_lam = 801
lam = np.linspace(lam_min, lam_max, num_lam)

# Fixed slit width
w_nm = 150.0
w = w_nm * 1e-9

# External refractive indices
n_out_vals = np.linspace(1.32, 1.38, 21)

FI_vals = []
for n_out in n_out_vals:
    FI_vals.append(fisher_information_index(lam, w, n_out))

FI_vals = np.array(FI_vals)
FI_norm = FI_vals / np.max(FI_vals)

plt.figure(figsize=(6, 4))
plt.plot(n_out_vals, FI_norm, "-o")
plt.xlabel("External index n_out")
plt.ylabel("Normalized FI")
plt.title(f"Fisher information vs external index (w = {w_nm:.0f} nm)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
