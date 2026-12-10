User guide
==========

What AMSDNN is
--------------

AMSDNN decomposes a mixture into a fixed set of modes. Slots 0 through 5
are signal modes. Slot 6 is the noise mode. Empty signal slots stay near
zero, so the number of active modes can change from one record to the
next without choosing ``K`` in advance.

A univariate record has shape ``[1, T]``. A multivariate record has shape
``[C, T]``. Several records can be stacked as ``[N, C, T]``. A rank-1
array of shape ``[T]`` is not a valid input.

The examples below load the public weights
``FlowVortex/AMSDNN`` from the Hugging Face Hub.

Install
-------

.. code-block:: bash

   pip install amsdnn

Univariate decomposition
------------------------

A three-tone mixture on one second, sampled at 1024 Hz:

.. math::

   f_n(t) = \cos(4\pi t) + \cos(48\pi t) + \cos(576\pi t) + \eta,
   \quad \eta \sim \mathcal{N}(0, 0.1^2).

The tones sit at 2 Hz, 24 Hz, and 288 Hz. A univariate array must have a
channel axis, so the call receives ``signal[None, :]``.

.. code-block:: python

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

   imfs = np.asarray(result.imfs)[0]  # shape (T, 7)
   signal_modes = imfs[:, :6]
   noise = imfs[:, 6]
   print(result.num_effective_modes)

``imfs`` has seven slots along the last axis. Slots 0 through 5 are
signal modes, ordered from higher frequency to lower frequency.
Slot 6 is noise.
``num_effective_modes`` counts the signal slots that rise above the
empty-mode threshold. The result is a
:class:`amsdnn.outputs.DecompositionOutputs`.

``empty_mode_ratio`` defaults to ``0.01``. Signal slots weaker than that
fraction of the mixture are folded into the noise slot. Pass
``empty_mode_ratio=None`` when the seven slots should be returned as the
model emitted them. ``sampling_rate`` is in hertz and sets the frequency
axis of the spectrum.

The figure compares the reference tones with EMD, VMD, and AMSDNN.

.. image:: ../_static/figures/amsdnn_univariate_signal.jpg
   :align: center
   :width: 100%
   :alt: Univariate three-tone decomposition compared with the reference, EMD, and VMD

Multivariate decomposition
--------------------------

The same loaded pipeline decomposes several channels together. Modes that
a channel does not contain are returned near zero, and a tone that
several channels share is placed in the same slot. The four channels
below use a quadratic chirp at instantaneous frequency :math:`6t` Hz,
together with tones at 20 Hz and 40 Hz:

.. math::

   \begin{aligned}
   f_1(t) &= 2\cos(2\pi\, 3 t^2) + 1.7\cos(2\pi\, 20 t) + \cos(2\pi\, 40 t), \\
   f_2(t) &= 1.5\cos(2\pi\, 3 t^2), \\
   f_3(t) &= 2\cos(2\pi\, 20 t + \pi/3) + 1.8\cos(2\pi\, 40 t), \\
   f_4(t) &= 1.8\cos(2\pi\, 3 t^2) + 2\cos(2\pi\, 40 t).
   \end{aligned}

.. code-block:: python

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

Channel 2 carries only the chirp, channel 3 carries the 20 Hz and 40 Hz
tones, and channel 4 carries the chirp and the 40 Hz tone. The figure
shows each observed channel, the three recovered modes, and the noise
slot.

.. image:: ../_static/figures/amsdnn_multivariate_signal.png
   :align: center
   :width: 100%
   :alt: Four-channel decomposition into a chirp, a 20 Hz tone, a 40 Hz tone, and noise

Mode slots
----------

AMSDNN always returns seven slots, ``K_out = K_max + 1``. The six
signal slots, ``K_max = 6``, hold the extracted adaptive modes and are
ordered from higher frequency to lower frequency. The seventh slot is
reserved for noise, so the noise is separated from those modes instead
of being left inside them. A record with fewer than six modes leaves
the unused signal slots inactive and near zero. Channels of one record
share the assignment: a component present on several channels occupies
the same slot.

=========  ======================================================
Index      Role
=========  ======================================================
0 – 5      Adaptive signal modes, higher frequency first
6          Noise
=========  ======================================================

The gains on each frequency bin are nonnegative and sum to one, so
adding all seven slots reconstructs the input, including the noise
that was in it. A denoised estimate drops slot 6.
