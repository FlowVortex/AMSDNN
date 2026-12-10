<div align="center">

# AMSDNN

A pretrained Transformer for adaptive multivariate signal decomposition.

[![Python](https://img.shields.io/badge/python-3.11+-blue?logo=python)](https://www.python.org/)
[![PyPI version](https://badge.fury.io/py/amsdnn.svg)](https://pypi.org/project/amsdnn/)
[![huggingface](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models-FFD21E)](https://huggingface.co/FlowVortex/AMSDNN)
[![Docs](https://img.shields.io/readthedocs/amsdnn/latest?label=docs)](https://amsdnn.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-Apache--2.0-green.svg)](https://opensource.org/licenses/Apache-2.0)

[Installation](#installation) |
[Example Script](#example-script) |
[Results](#results) |
[Pretraining](#pretraining) |
[Acknowledgements](#acknowledgements)

</div>

Inspired by the universal approximation theorem for deep networks, we replace the iterative frequency-domain optimization of variational mode decomposition with one forward pass of a Transformer. The same pretrained checkpoint decomposes univariate and multivariate mixtures, estimates the number of modes by itself, and reaches a lower reconstruction error than the classical and neural baselines in our comparison.

<img src="docs/source/_static/figures/AMSDNN.png" alt="AMSDNN architecture: spectral patching, a two-axis Transformer, and mask prediction" width="100%"/>

## Installation

```bash
pip install amsdnn
```

Python 3.11 or newer is required. The install brings in PyTorch, the pretrained-model loader, and the classical decomposition libraries used alongside AMSDNN.

## Example Script

### Univariate decomposition

A three-tone mixture on one second, sampled at 1024 Hz:

$$f_n(t) = \cos(4\pi t) + \cos(48\pi t) + \cos(576\pi t) + \eta, \quad \eta \sim \mathcal{N}(0, 0.1^2).$$

The tones sit at 2 Hz, 24 Hz, and 288 Hz. The code below draws that mixture, loads the public checkpoint, and decomposes it. A univariate array must have a channel axis, so the call receives `signal[None, :]`.

```python
import numpy as np
from amsdnn.pipeline import AMSDNNPipeline

fs = 1024
t = np.arange(fs) / fs
rng = np.random.default_rng(0)
eta = rng.normal(0.0, 0.1, size=t.shape)
signal = (
    np.cos(4 * np.pi * t)
    + np.cos(48 * np.pi * t)
    + np.cos(576 * np.pi * t)
    + eta
)

pipeline = AMSDNNPipeline.from_pretrained("FlowVortex/AMSDNN")
result = pipeline.fit_transform(signal[None, :], sampling_rate=fs)

imfs = np.asarray(result.imfs)[0]          # shape (T, 7)
signal_modes = imfs[:, :6]
noise = imfs[:, 6]
print(result.num_effective_modes)
```

`imfs` has seven slots along the last axis. Slots 0 through 5 are signal modes, ordered by the shared masks. Slot 6 is noise. `num_effective_modes` counts the signal slots that rise above the empty-mode threshold. The figure compares the reference tones with EMD, VMD, and AMSDNN.

<img src="docs/source/_static/figures/amsdnn_univariate_signal.jpg" alt="Univariate three-tone decomposition compared with the reference, EMD, and VMD" width="100%"/>

### Multivariate decomposition

The same checkpoint decomposes several channels together. Modes that a channel does not contain are returned near zero, and a tone that several channels share is placed in the same slot. The four channels below use a quadratic chirp at instantaneous frequency $6t$ Hz, together with tones at 20 Hz and 40 Hz:

$$\begin{aligned} f_1(t) &= 2\cos(2\pi\, 3 t^2) + 1.7\cos(2\pi\, 20 t) + \cos(2\pi\, 40 t), \\ f_2(t) &= 1.5\cos(2\pi\, 3 t^2), \\ f_3(t) &= 2\cos\left(2\pi\, 20 t + \pi/3\right) + 1.8\cos(2\pi\, 40 t), \\ f_4(t) &= 1.8\cos(2\pi\, 3 t^2) + 2\cos(2\pi\, 40 t). \end{aligned}$$

```python
import numpy as np
from amsdnn.pipeline import AMSDNNPipeline

fs = 1024
t = np.arange(fs) / fs
f1 = (
    2 * np.cos(2 * np.pi * 3 * t**2)
    + 1.7 * np.cos(2 * np.pi * 20 * t)
    + np.cos(2 * np.pi * 40 * t)
)
f2 = 1.5 * np.cos(2 * np.pi * 3 * t**2)
f3 = (
    2 * np.cos(2 * np.pi * 20 * t + np.pi / 3)
    + 1.8 * np.cos(2 * np.pi * 40 * t)
)
f4 = 1.8 * np.cos(2 * np.pi * 3 * t**2) + 2 * np.cos(2 * np.pi * 40 * t)
signal = np.vstack([f1, f2, f3, f4])  # shape (C, T)

pipeline = AMSDNNPipeline.from_pretrained("FlowVortex/AMSDNN")
result = pipeline.fit_transform(signal, sampling_rate=fs)
imfs = np.asarray(result.imfs)  # shape (C, T, 7)
```

Channel 2 carries only the chirp, channel 3 carries the 20 Hz and 40 Hz tones, and channel 4 carries the chirp and the 40 Hz tone. The figure shows each observed channel, the three recovered modes, and the noise slot.

<img src="docs/source/_static/figures/amsdnn_multivariate_signal.png" alt="Four-channel decomposition into a chirp, a 20 Hz tone, a 40 Hz tone, and noise" width="100%"/>

## Results

### Decomposition accuracy

On ModeMaskGen records of length 2048, for every mode count from 2 to 6, AMSDNN has the lowest matched relative error $E_{\mathrm{mode}}$ among EMD, EEMD, ITD, LMD, VMD, SVMD, OVMD, EWT, RRCNN+, and IDSD. At six modes the mean error stays below 0.20.

<img src="docs/source/_static/figures/univariate_results.png" alt="Matched relative error of AMSDNN and ten baselines for mode counts 2 through 6" width="100%"/>

### Adaptive mode count

AMSDNN reads the mode count from the observation instead of taking $K$ as an input. On records of length 2048, that estimate is correct for 90.7% of one-channel records, 95.9% of three-channel records, and 95.8% of five-channel records. Most mistakes are off by one mode.

<img src="docs/source/_static/figures/adaptive_decomposition.jpg" alt="Confusion matrices of adaptive mode-count estimates for one, three, and five channels" width="100%"/>

## Pretraining

### Data generation

ModeMaskGen draws $K$ from 1 to 6, mixes sinusoids, AM/FM, chirps, and windowed bursts, shares each mode across channels or keeps it private, and adds noise. At every frequency bin it solves for one oracle mask used by all channels:

$$\mathbf{M}^{\star}[f] = \underset{\mathbf{m}\in\Delta}{\arg\min} \sum_{c=1}^{C} \sum_{k=1}^{K_{\mathrm{out}}} \lvert m_k X_c[f] - U_{c,k}[f] \rvert^2.$$

The gains in $\mathbf{m}$ are nonnegative and sum to one. Write the offline training and evaluation sets with:

```bash
bash scripts/data_generation.sh
```

### Training

Online training synthesizes each batch on the device that consumes it, so no dataset has to be written first. Offline training reads the set produced by the command above.

```bash
bash scripts/pretraining_online.sh
bash scripts/pretraining_offline.sh
```

## Acknowledgements

AMSDNN builds on the variational formulation of VMD and on the line of neural decompositions that learn spectral masks. Classical baselines in the experiments are run through [PySDKit](https://github.com/wwhenxuan/PySDKit). The model is trained with PyTorch.
