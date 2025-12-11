"""
fp_fisher_model.py

Minimal Fabry–Perot slit model and Fisher-information helpers
for the manuscript:
"Theoretical Fisher-Information Limits in Resonant Transmission
Through a Single Subwavelength Aperture".

The model is phenomenological and intended for qualitative
and semi-quantitative reproduction of the trends reported
in the paper, not for exact device design.
"""

import numpy as np

# Default geometric / material parameters (SI units unless noted)
T_SLIT = 400e-9           # metal film thickness [m]
N_IN = 1.0                # input index (air)
N_OUT_NOM = 1.33          # nominal external index (water-like)
SIGMA2 = 1.0              # noise variance scale (arbitrary)

def neff_model(lam, w, n_core=1.5):
    """
    Effective index for the fundamental TM-like slit mode.

    Parameters
    ----------
    lam : array_like
        Free-space wavelength [m].
    w : float
        Slit width [m].
    n_core : float
        Core refractive index inside the slit.

    Returns
    -------
    n_eff : ndarray
        Effective index array with same shape as lam.
    """
    lam = np.asarray(lam)
    w0 = 100e-9
    A = 0.8
    lam0 = 1.2e-6
    B = 0.05

    f_w = 1.0 + A * np.exp(-w / w0)
    f_l = 1.0 + B * (lam0 / lam - 1.0)
    return n_core * f_w * f_l


def phi_end_model(lam, w, n_out=N_OUT_NOM):
    """
    Effective end-phase contribution (sum of input & output interface phases).

    Parameters
    ----------
    lam : array_like
        Wavelength [m].
    w : float
        Slit width [m].
    n_out : float
        External refractive index (output side).

    Returns
    -------
    phi_end : ndarray
        Effective phase offset as function of wavelength.
    """
    lam = np.asarray(lam)
    w1 = 150e-9
    phi0 = 0.8
    phi_w = phi0 * np.exp(-w / w1)

    lam_center = 1.2e-6
    C = 0.3
    D = 0.7

    phi_l = 1.0 + C * np.cos(2 * np.pi * (lam - lam_center) / (0.4e-6))
    phi_n = 1.0 + D * (n_out - N_OUT_NOM)
    return phi_w * phi_l * phi_n


def fp_TM(lam, w, n_out=N_OUT_NOM, t=T_SLIT, n_in=N_IN):
    """
    TM-like transmission based on a single-mode Fabry–Perot model.

    Parameters
    ----------
    lam : array_like
        Wavelength array [m].
    w : float
        Slit width [m].
    n_out : float
        External refractive index.
    t : float
        Metal film thickness [m].
    n_in : float
        Input index.

    Returns
    -------
    T : ndarray
        Relative transmission (arbitrary units).
    """
    lam = np.asarray(lam)
    k0 = 2.0 * np.pi / lam
    n_eff = neff_model(lam, w)
    beta = k0 * n_eff
    phi_e = phi_end_model(lam, w, n_out)
    phase = 2.0 * beta * t + 2.0 * phi_e

    # Effective coupling and reflectivity (phenomenological)
    w_cpl = 150e-9
    T_in = (w / (w + w_cpl)) ** 2
    T_out = T_in * (n_out / n_in)
    R0 = 0.9
    R = R0 * np.exp(-w / (300e-9))

    denom = 1.0 + R**2 - 2.0 * R * np.cos(phase)
    T = T_in * T_out / denom
    return T


def TE_transmission(lam, w):
    """
    Simple TE-like transmission model for comparison.

    Parameters
    ----------
    lam : array_like
        Wavelength [m].
    w : float
        Slit width [m].

    Returns
    -------
    T_TE : ndarray
        TE-like transmission (arbitrary units).
    """
    lam = np.asarray(lam)
    ratio = w / lam
    T = 0.1 * (ratio**2) / (1.0 + ratio**2)
    T *= 0.8 + 0.2 * np.sin(2 * np.pi * (lam - 1.1e-6) / (0.6e-6))
    return np.maximum(T, 0.0)


def Q_from_spectrum(lam, T):
    """
    Extract a simple Q-factor estimate from a single resonance in T(lam).

    Parameters
    ----------
    lam : array_like
        Wavelength array [m].
    T : array_like
        Transmission array (same length).

    Returns
    -------
    lam_res : float
        Resonance wavelength [m].
    Q : float
        Estimated quality factor (NaN if FWHM not found).
    """
    lam = np.asarray(lam)
    T = np.asarray(T)
    idx = np.argmax(T)
    peak = T[idx]
    lam_res = lam[idx]
    half = peak / 2.0

    left = np.where(T[:idx] <= half)[0]
    right = np.where(T[idx:] <= half)[0]
    if left.size == 0 or right.size == 0:
        return lam_res, np.nan

    l1 = left[-1]
    l2 = l1 + 1
    lamL = np.interp(half, [T[l1], T[l2]], [lam[l1], lam[l2]])

    r1 = idx + right[0] - 1
    r2 = r1 + 1
    lamR = np.interp(half, [T[r1], T[r2]], [lam[r1], lam[r2]])

    fwhm = lamR - lamL
    if fwhm <= 0:
        return lam_res, np.nan
    Q = lam_res / fwhm
    return lam_res, Q


def fisher_information_width(lam, w, sigma2=SIGMA2):
    """
    Fisher information for slit-width estimation at fixed external index.

    Parameters
    ----------
    lam : array_like
        Wavelength sampling points [m].
    w : float
        Slit width [m].
    sigma2 : float
        Noise variance (arbitrary scale).

    Returns
    -------
    I_w : float
        Fisher information for width estimation (relative units).
    """
    lam = np.asarray(lam)
    dw = 0.5e-9
    Tl = fp_TM(lam, w - dw)
    Tr = fp_TM(lam, w + dw)
    dT_dw = (Tr - Tl) / (2.0 * dw)
    I_w = (1.0 / sigma2) * np.sum(dT_dw**2)
    return I_w


def fisher_information_index(lam, w, n_out, sigma2=SIGMA2):
    """
    Fisher information for external index estimation.

    Parameters
    ----------
    lam : array_like
        Wavelength sampling points [m].
    w : float
        Slit width [m].
    n_out : float
        External refractive index.
    sigma2 : float
        Noise variance.

    Returns
    -------
    I_n : float
        Fisher information for refractive-index estimation (relative units).
    """
    lam = np.asarray(lam)
    dn = 1e-4
    Tl = fp_TM(lam, w, n_out=n_out - dn)
    Tr = fp_TM(lam, w, n_out=n_out + dn)
    dT_dn = (Tr - Tl) / (2.0 * dn)
    I_n = (1.0 / sigma2) * np.sum(dT_dn**2)
    return I_n
