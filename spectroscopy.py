"""Analyze deposited Ca2RuO4 transport and time-domain terahertz measurements.

Adapted from the methods and MATLAB analysis of Rishi Bhandia et al.,
https://doi.org/10.5281/zenodo.13255790 (CC BY 4.0).
"""

import glob
import io
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.signal import savgol_filter

# ---------------------------------------------------------------- DC transport (DCTransportProcessing.m)
def _gradient(y, x):
    g = np.empty_like(y)
    g[0] = (y[1] - y[0]) / (x[1] - x[0])
    g[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    g[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    return g

def _del2(y, x):
    n = len(y)
    d = np.zeros(n)
    h = np.diff(x)
    d[1:-1] = ((y[2:] - y[1:-1]) / h[1:] - (y[1:-1] - y[:-2]) / h[:-1]) / (h[:-1] + h[1:])
    d[0] = d[1] + (d[1] - d[2]) * h[0] / h[1]
    d[-1] = d[-2] + (d[-2] - d[-3]) * h[-1] / h[-2]
    return d / 2

def _movmedian_outliers(v, k=20, thr=10.0):
    n = len(v)
    out = np.zeros(n, bool)
    before, after = k // 2, k // 2 - 1
    for i in range(n):
        w = v[max(0, i - before):min(n, i + after + 1)]
        m = np.median(w)
        out[i] = abs(v[i] - m) > thr * 1.4826 * np.median(np.abs(w - m))
    return out

def dc_transport(raw):
    """Extract resistivity and reproduce the deposited removal of spikes."""
    fn = sorted(glob.glob(os.path.join(raw, 'dc_transport', '*4probe*.dat')))[0]
    lines = Path(fn).read_text(encoding='latin-1').splitlines()
    k = lines.index('[Data]')
    t = pd.read_csv(io.StringIO('\n'.join(lines[k + 1:])))
    T, V, I = (t[c].to_numpy(float) for c in ('Temperature (K)', 'Volts ch2', 'Excitation (mA)'))
    ok = np.isfinite(T) & np.isfinite(V) & np.isfinite(I)
    T, V, I = T[ok], V[ok], I[ok]
    rho = V / (I * 1e-3) * (35.6e-7 * 0.48) / 0.15
    o = np.argsort(T, kind='stable')
    T, rho = T[o], rho[o]
    g = _gradient(rho, T)
    bad = _movmedian_outliers(_del2(rho, T))
    Tc, gc = T[~bad], g[~bad]
    rc = rho[0] + np.concatenate([[0.0], np.cumsum(np.diff(Tc) * (gc[1:] + gc[:-1]) / 2)])
    return xr.DataArray(rc, coords={'temperature_dc': Tc}, dims='temperature_dc', name='rho_dc',
                        attrs={'units': 'ohm cm'})

# ---------------------------------------------------------------- linear THz (LinearResponseAnalysisCRO214.m)
def _hanning(n):
    k = np.arange(1, n + 1)
    return 0.5 * (1 - np.cos(2 * np.pi * k / (n + 1)))

def _disc_ft(x, zp):
    n = len(x)
    mi = int(np.argmax(np.abs(x))) + 1
    if mi < n / 2:
        w = _hanning(2 * n - 2 * mi)[n - 2 * mi:]
    elif mi > n / 2:
        w = _hanning(2 * mi)[:n]
    else:
        w = _hanning(n)
    y = np.fft.fft(np.concatenate([w * x, np.zeros(zp - n)])) / zp
    p = y[:zp // 2 + 1].copy()
    p[1:-1] *= 2
    return np.conj(p)

def _zero_crossings(time, sig):
    a, b = int(np.argmax(sig)), int(np.argmin(sig))
    i, k = min(a, b), max(a, b)
    return CubicSpline(time[i:k + 1], sig[i:k + 1]).roots(extrapolate=False)

def _tlabel(s):
    return float(s.replace('p', '.'))

def _load_traces(folder, name):
    files = glob.glob(os.path.join(folder, f'{name}_*_*.csv'))
    keys = sorted({re.match(rf'{name}_(.+)_(\d+)\.csv$', os.path.basename(f)).groups() for f in files},
                  key=lambda k: (_tlabel(k[0]), int(k[1])))
    temps = sorted({_tlabel(t) for t, _ in keys})
    scans = sorted({int(s) for _, s in keys})
    first = pd.read_csv(os.path.join(folder, f'{name}_{keys[0][0]}_{keys[0][1]}.csv')).to_numpy(float)
    dt = first[1, 0] - first[0, 0]
    n = len(first)
    x = np.full((len(temps), len(scans), n), np.nan)
    for t, s in keys:
        m = pd.read_csv(os.path.join(folder, f'{name}_{t}_{s}.csv')).to_numpy(float)
        x[temps.index(_tlabel(t)), scans.index(int(s))] = m[:, 1] - m[:5, 1].mean()
    return xr.DataArray(x, coords={'temperature': temps, 'scan': scans, 'time': np.arange(n) * dt},
                        dims=('temperature', 'scan', 'time'))

def _spectra(tr):
    zp = 512
    while zp < tr.sizes['time']:
        zp *= 2
    dt = float(tr.time[1] - tr.time[0])
    freq = np.arange(zp // 2 + 1) / (dt * zp)
    F = np.apply_along_axis(_disc_ft, -1, tr.values, zp)
    return xr.DataArray(F, coords={'temperature': tr.temperature, 'scan': tr.scan, 'frequency': freq},
                        dims=('temperature', 'scan', 'frequency'))

def linear_conductivity(raw, *, align_each_sample=False):
    """Convert paired film and substrate waveforms to complex conductivity."""
    folder = sorted(glob.glob(os.path.join(raw, 'thz_linear_response', '*')))[0]
    ref, sam = _load_traces(folder, 'LSAO001'), _load_traces(folder, 'CRO214')
    sam = sam.sel(temperature=ref.temperature, scan=ref.scan)
    reference_fft, sample_fft = _spectra(ref), _spectra(sam)
    f = reference_fft.frequency
    time = ref.time.values
    def alignment_phase(traces):
        crossings = xr.apply_ufunc(
            lambda signal: float(np.mean(_zero_crossings(time, signal))),
            traces, input_core_dims=[['time']], vectorize=True,
        )
        return np.exp(1j * 2 * np.pi * f * (crossings.mean('scan') - crossings))

    reference_phase = alignment_phase(ref)
    reference_average = (reference_fft * reference_phase).mean('scan')
    if align_each_sample:
        sample_phase = alignment_phase(sam)
    else:
        # The deposited MATLAB loop uses reference crossings and updates only the last film scan.
        last = sample_fft.scan[-1]
        sample_phase = xr.where(sample_fft.scan == last, reference_phase.sel(scan=last), 1)
    trans = (sample_fft * sample_phase).mean('scan') / reference_average
    Z0, N, dL = 119.916 * np.pi, 4.2, -4.0
    cond = (np.exp(1j * 2 * np.pi * f * 1e12 / 3e8 * (N - 1) * dL * 1e-6) / trans - 1) * (1 + N) / Z0
    return cond / 35.6e-7

def _find_closest(v, x):
    return int(np.argmin(np.abs(np.asarray(v) - x)))

def _two_drude(p, f):
    s = 8.85419e-2 * (-(p[0] ** 2) / (1j * f - p[1]) - (p[2] ** 2) / (1j * f - p[3]) - 1j * (p[4] - 1) * f)
    return s.real, s.imag

def _fit(p0, lb, ub, f, yr, yi, w):
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    free = lb < ub
    p0 = np.clip(np.asarray(p0, float), lb, ub)
    def full(q):
        p = p0.copy()
        p[free] = q
        return p
    def res(q):
        r, i = _two_drude(full(q), f)
        return np.concatenate([np.sqrt(w) * (r - yr), np.sqrt(w) * (i - yi)])
    r = least_squares(res, p0[free], bounds=(lb[free], ub[free]), method='trf', ftol=1e-10, xtol=1e-10, gtol=1e-10,
                      max_nfev=400000)
    return full(r.x)

def drude_fits(sigma, rho):
    """Fit both Drude terms with the DC anchor and published bounds schedule."""
    freq = sigma.frequency.values
    T = sigma.temperature.values

    def dc(t):
        return float(np.interp(t, rho.temperature_dc.values, 1 / rho.values))

    c1, c2 = _find_closest(freq, 0.2), _find_closest(freq, 2)
    f = np.concatenate([[0], freq[c1:c2 + 1]])
    s290 = sigma.sel(temperature=290).values[c1:c2 + 1]
    w = np.ones(len(f))
    w[0] = 5
    li = np.array([400, 7, 200, 0.01, 0.23])
    p = _fit([350, 7, 80, 0.4, 10], li * [0.01, 0.01, 0.01, 0.01, 1], li * [100, 1000, 100, 100, 1],
             f, np.concatenate([[dc(290)], s290.real]), np.concatenate([[0], s290.imag]), w)
    G = _two_drude(p, 0)[0] / dc(290)
    c1 = _find_closest(freq, 0.4)
    f = np.concatenate([[0], freq[c1:c2 + 1]])
    guess = np.array([400, 7, 0.01, 0.01, 0.23])
    lb = guess * [0.01, 0.01, 0.9, 0.9, 0.01]
    ub = guess * [100, 100, 1.1, 1.1, 10]
    out = np.zeros((len(T), 5))
    for i in range(len(T) - 1, -1, -1):
        s = sigma.isel(temperature=i).values[c1:c2 + 1] * G
        w = np.ones(len(f))
        w[0] = 20
        p = _fit(guess, lb, ub, f, np.concatenate([[dc(T[i])], s.real]), np.concatenate([[0], s.imag]), w)
        out[i] = p
        guess = p.copy()
        if T[i] > 76:
            ub, lb = guess * [10, 2, 1.1, 1.1, 1.1], guess * [0.1, 0.1, 0.9, 0.9, 0.9]
        elif T[i] == 76:
            guess[2], guess[3] = 100, 2
            ub, lb = guess * [10, 1.1, 1000, 200, 1.1], guess * [0.9, 0.5, 0.01, 0.01, 0.9]
        else:
            ub, lb = guess * [10, 1.1, 1000, 1000, 1.1], guess * [0.9, 0.5, 0.1, 0.1, 0.9]
    par = xr.DataArray(out, coords={'temperature': T, 'parameter': ['wp_broad', 'gamma_broad', 'wp_narrow', 'gamma_narrow', 'eps_inf']},
                       dims=('temperature', 'parameter'))
    return par, G

# ---------------------------------------------------------------- pump-probe (advancedFittingCRO.m)
def _eos(d, L=0.5):
    n_thz, r, n0 = 3.2, 3.9, 2.8528
    tc = 2 / (n_thz + 1)
    E = (np.arcsin(d) * 3e8 / (2 * np.pi * 374.74057e12 * L / 1000)) / (n0 ** 3 * r * 1e-12 * tc)
    return E / 100 / 1000

def pump_probe(raw):
    """Fit the nonlinear pump–probe field to recover the energy decay rate."""
    folder = sorted(glob.glob(os.path.join(raw, 'thz_pump_probe', '*')))
    files = [f for d in folder for f in glob.glob(os.path.join(d, 'FluenceDepNoWG_WGA0_WGB35p6_*K_*_*.txt'))]
    groups = {}
    for f in files:
        t, _, n = re.search(r'_([0-9p]+)K_(\d+)_(\d+)\.txt$', f).groups()
        groups.setdefault(_tlabel(t), []).append((int(n), f))
    T = sorted(groups)
    gam = []
    C = []
    for t in T:
        A = []
        B = []
        AB = []
        for _, f in sorted(groups[t]):
            m = np.loadtxt(f)
            time = np.abs(m[:, 0] - m[0, 0])
            A.append(_eos(m[:, 1]))
            B.append(_eos(m[:, 2]))
            AB.append(_eos(m[:, 3]))
        A, B, AB = (np.mean(v, 0) for v in (A, B, AB))
        NL = AB - A - B
        y = (NL - NL[:5].mean()) / B
        sel = (time > 7) & (time < 15)
        x = time[sel]
        y0 = y[sel]
        yf = savgol_filter(y0, 7, 3) if len(y0) > 7 else y0
        mi = int(np.argmax(yf))
        mx, t0 = yf[mi], x[mi]
        k = min(5, len(yf) // 3)
        base = yf[-k - 1:].mean()
        lb = np.array([mx * 0.1, 0.05, base * 0.8])
        ub = np.array([mx * 3, 0.2, base * 1.2])
        lb, ub = np.minimum(lb, ub), np.maximum(lb, ub)
        def residual(p):
            return p[0] * np.exp(-2 * np.pi * (x - t0) * p[1]) + p[2] - yf

        rng = np.random.default_rng(0)
        best = None
        for s in [np.clip([mx, 0.1, base], lb, ub)] + [lb + (ub - lb) * rng.random(3) for _ in range(15)]:
            r = least_squares(residual, s, bounds=(lb, ub + 1e-15), method='trf',
                              xtol=1e-12, ftol=1e-12, gtol=1e-12)
            if best is None or r.cost < best.cost:
                best = r
        gam.append(best.x[1])
        C.append(best.x[2] * 100)
    return (xr.DataArray(gam, coords={'temperature_pp': T}, dims='temperature_pp', attrs={'units': 'THz'}),
            xr.DataArray(C, coords={'temperature_pp': T}, dims='temperature_pp', attrs={'units': 'percent'}))
