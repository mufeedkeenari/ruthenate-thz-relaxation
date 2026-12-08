"""Reproduce the Ca2RuO4 relaxation curves and compare two phase alignments."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import xarray as xr

from spectroscopy import dc_transport, drude_fits, linear_conductivity, pump_probe

SOURCE_ROOT = "Ca2RuO4_PRL_Zenodo"
SOURCE_SHA256 = "309ad153e26fe83c25774c7a51b3a12154d11ea365fa1da1316c15016f63128d"
CURIE_TEMPERATURE = 10
SOURCE_DOI = "10.5281/zenodo.13255790"


def analyze(raw):
    rho = dc_transport(raw)
    energy, offset = pump_probe(raw)
    data = xr.Dataset({"resistivity": rho, "energy_rate": energy, "pump_probe_offset": offset})
    for label, align_all in (("deposited", False), ("per_scan", True)):
        conductivity = linear_conductivity(raw, align_each_sample=align_all)
        drude, scale = drude_fits(conductivity, rho)
        data[f"drude_{label}"] = drude
        data[f"conductivity_real_{label}"] = conductivity.real * scale
        data[f"conductivity_imag_{label}"] = conductivity.imag * scale
        data.attrs[f"geometric_scale_{label}"] = float(scale)

    data.temperature_dc.attrs["units"] = "K"
    data.temperature_pp.attrs["units"] = "K"
    data.temperature.attrs["units"] = "K"
    data.frequency.attrs["units"] = "THz"
    for name in data:
        if name.startswith("conductivity_"):
            data[name].attrs["units"] = "S cm-1"
    data.attrs["source_doi"] = SOURCE_DOI
    return data


def select_rows(table, panel, series):
    return table[(table.panel == panel) & (table.series_name == series) & (table.y_side == "left")]


def compare(data, fig3, fig4, cleaned_dc):
    """Compare evaluated quantities against numerical exports from the paper."""
    def max_error(calculated, expected):
        return float(100 * np.max(np.abs(np.asarray(calculated) / np.asarray(expected) - 1)))

    cleaned_dc = cleaned_dc.sort_values("temp")
    np.testing.assert_allclose(data.temperature_dc.values, cleaned_dc.temp, rtol=0, atol=1e-6)
    energy_source = select_rows(fig4, "c", "Gamma_E")
    offset_source = select_rows(fig4, "b", "C")
    errors = {
        "resistivity": max_error(data.resistivity, cleaned_dc.rho),
        "energy_rate": max_error(data.energy_rate.sel(temperature_pp=energy_source.x.to_numpy()), energy_source.y),
        "pump_probe_offset": max_error(
            data.pump_probe_offset.sel(temperature_pp=offset_source.x.to_numpy()), offset_source.y
        ),
    }
    series = {
        "broad_spectral_weight": ("a", "Broad Drude", "wp_broad", 2),
        "narrow_spectral_weight": ("b", "Narrow Drude", "wp_narrow", 2),
        "broad_momentum_rate": ("c", "Broad Drude", "gamma_broad", 1),
        "narrow_momentum_rate": ("c", "Narrow Drude", "gamma_narrow", 1),
    }
    for label in ("deposited", "per_scan"):
        errors[label] = {}
        for quantity, (panel, name, parameter, power) in series.items():
            rows = select_rows(fig3, panel, name)
            fitted = data[f"drude_{label}"].sel(temperature=rows.x.to_numpy(), parameter=parameter)
            errors[label][quantity] = max_error(fitted**power, rows.y)
    return errors


def plot(data, fig3, fig4, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True)
    for ax in axes:
        ax.axvline(CURIE_TEMPERATURE, color="#aaa79d", lw=1.1, linestyle=":")
        ax.set(xlabel="Temperature (K)", xlim=(3.5, 12.5))
        ax.set_xticks([4, 6, 8, 10, 12])
        ax.spines[["top", "right"]].set_visible(False)
    color, alternative, source = "#007573", "#bd5e32", "#344652"
    rho = data.resistivity.sel(temperature_dc=slice(3.5, 12.5))
    axes[0].plot(rho.temperature_dc, rho * 1e3, color=color, lw=1.7)
    axes[0].set(ylabel="Resistivity (mΩ cm)", title="DC transport")
    axes[0].text(CURIE_TEMPERATURE - .35, .95, "$T_c$ = 10 K", color="#635e52",
                 transform=axes[0].get_xaxis_transform(), va="top", ha="right")

    published = select_rows(fig3, "c", "Narrow Drude")
    for label, style, line_color, text in (
        ("deposited", "-", color, "Reproduced fit"),
        ("per_scan", "--", alternative, "Per-scan film alignment"),
    ):
        rate = data[f"drude_{label}"].sel(parameter="gamma_narrow", temperature=published.x.to_numpy())
        axes[1].plot(rate.temperature, rate, linestyle=style, color=line_color, lw=1.65, label=text)
    axes[1].errorbar(published.x, published.y, yerr=published[["y_err_lower", "y_err_upper"]].abs().T,
                     color=source, ecolor="#a8b3b9", fmt="o", ms=3, lw=1, capsize=2,
                     label="Published fit and uncertainty")
    axes[1].set(ylabel="Narrow Drude rate (THz)", title="Momentum relaxation")

    published = select_rows(fig4, "c", "Gamma_E")
    published = published[published.x <= 12.5]
    energy = data.energy_rate.sel(temperature_pp=published.x.to_numpy())
    axes[2].plot(energy.temperature_pp, energy, color=color, lw=1.7)
    axes[2].errorbar(published.x, published.y, yerr=published[["y_err_lower", "y_err_upper"]].abs().T,
                     color=source, ecolor="#a8b3b9", fmt="o", ms=3, lw=1, capsize=2)
    axes[2].set(ylabel="Energy relaxation rate (THz)", title="Pump–probe relaxation")

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center", fontsize=9)
    fig.suptitle("Terahertz relaxation through the Curie transition in Ca₂RuO₄", weight="bold")
    fig.tight_layout(rect=(0, .08, 1, .96))
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Zenodo file Ca2RuO4_PRL_Zenodo.zip")
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()

    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SOURCE_SHA256:
            parser.error("Archive checksum differs from the pinned Zenodo file.")

    with ZipFile(args.archive) as archive, TemporaryDirectory() as folder:
        prefix = f"{SOURCE_ROOT}/raw_data/"
        archive.extractall(folder, [name for name in archive.namelist() if name.startswith(prefix)])
        data = analyze(Path(folder) / prefix)
        with archive.open(f"{SOURCE_ROOT}/figure_source_data/Fig3.csv") as handle:
            fig3 = pd.read_csv(handle)
        with archive.open(f"{SOURCE_ROOT}/figure_source_data/Fig4.csv") as handle:
            fig4 = pd.read_csv(handle)
        with archive.open(f"{SOURCE_ROOT}/processed_data/CRO_IQMPPMS_0616_Cleaned_DC_transport.csv") as handle:
            cleaned = pd.read_csv(handle)

    report = {
        "source_doi": SOURCE_DOI,
        "source_archive_sha256": SOURCE_SHA256,
        "curie_temperature_K": CURIE_TEMPERATURE,
        "max_relative_error_percent": compare(data, fig3, fig4, cleaned),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    data.to_netcdf(args.output / "relaxation.nc", engine="scipy")
    plot(data, fig3, fig4, args.output / "relaxation.png")
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "comparison.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
