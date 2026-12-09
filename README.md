# Terahertz relaxation in calcium ruthenate

A strained Ca₂RuO₄ film becomes ferromagnetic near 10 K. Cooling it through that transition narrows the Drude peak. Does the excited film also give up energy more slowly? I followed the authors’ MATLAB analysis from the terahertz waveforms to the momentum relaxation rate, then compared it with the energy relaxation rate from their pump–probe data.

![DC resistivity, narrow Drude momentum relaxation, and pump–probe energy relaxation near 10 K](docs/relaxation.png)

## Momentum and energy relaxation below 10 K

From 8 K to 5 K, the fitted narrow Drude rate falls from **0.324 to 0.231 THz**. The pump–probe rate goes from **0.071 to 0.068 THz**, within the uncertainty shown in the published fits. The plot zooms in on the transition. The analysis includes all the deposited fit temperatures.

| Compared with the authors' numerical exports | Maximum relative discrepancy |
| --- | ---: |
| Four-probe resistivity, 206 points | Below 0.000001% |
| Drude spectral weights and rates, broad and narrow terms | 0.216% |
| Pump–probe energy relaxation rate, 15 temperatures | 0.0048% |

The original MATLAB loop uses substrate zero crossings and changes the phase of only the last film scan at each temperature. The replay follows those steps. Aligning each film scan by its own zero crossings moves the broad Drude rate by up to **7.86%** relative to the published values. The narrow rate changes much less, by up to **1.63%** relative to the same reference. This comparison measures how sensitive the reanalysis is to one processing choice. The pump–probe fit uses a separate measurement. Its quoted uncertainties come from the source export.

## Run it

Use Python 3.11 or later. Download [the original Zenodo ZIP](https://zenodo.org/records/13255790/files/Ca2RuO4_PRL_Zenodo.zip?download=1) before running these commands.

```sh
python -m pip install -r requirements.txt
python study.py Ca2RuO4_PRL_Zenodo.zip
```

The script verifies the ZIP checksum and runs offline from that file. It writes the conductivity and fitted parameters to `output/relaxation.nc`, the comparisons to `output/comparison.json`, and the figure to `output/relaxation.png`. Measured traces are read from the archive. The published values enter only when evaluating the finished fits and drawing the figure.

## From time traces to rates

- **Transport.** Read voltage and excitation current from the four-probe measurement, remove resistivity spikes with the deposited moving-median rule, and use DC conductivity to anchor the optical fits at zero frequency.
- **Momentum.** Window and Fourier-transform the paired film and substrate pulses. Convert their transmission ratio to complex thin-film conductivity. Fit the two Drude terms in descending temperature order with the published bounds schedule.
- **Energy.** Convert the electro-optic signals, isolate the nonlinear field, divide by the probe field, and fit an exponential decay plus an offset over 7–15 ps.

## Source and credit

The data, numerical figure exports, and original analysis are by Rishi Bhandia, Tim Priessnitz, Jiahao Liang, Ksenia S. Rabinovich, Ralph Romero III, Kota Katsumi, Thi Thu Huong Tran, Georg Christiani, Gennady Logvenov, Bernhard Keimer, and N. P. Armitage. The authors' deposit is CC BY 4.0. This repository adapts their MATLAB analysis into Python, adds a comparison of the two phase alignments, and draws a new figure using the original source values and replayed fits. [Paper](https://doi.org/10.1103/jbt9-4d85) · [Data and original code](https://doi.org/10.5281/zenodo.13255790) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Software license

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

Bhandia et al.'s measurements, figure values, and deposited MATLAB code retain their CC BY 4.0 license. The credited Python adaptation in `spectroscopy.py` is also available under CC BY 4.0.
