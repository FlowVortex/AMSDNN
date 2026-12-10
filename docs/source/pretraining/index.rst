Pretraining
===========

AMSDNN predicts a spectral mask :math:`M_k[f]` for each intrinsic mode
from the observed mixture in one forward pass. The network has three
stages. Stage 1 turns the input spectra into patch tokens. Stage 2 is a
two-axis Transformer. Stage 3 maps those features to shared adaptive
spectral filtering gains and, during training, evaluates the pretraining
losses. The targets come from ModeMaskGen, which synthesizes
multivariate mixtures and their oracle masks online.

Data generation
---------------

ModeMaskGen builds each mixture from known time-domain components, then
solves a simplex-constrained least-squares problem at every valid
frequency bin. The solution is one oracle mask shared by all channels.
Five steps produce the paired time-domain and frequency-domain targets.

Multivariate mixture synthesis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a record with :math:`C` channels and :math:`N` samples per channel,
the active mode count :math:`K` is drawn uniformly from
:math:`\{1,\ldots,K_{\max}\}` with :math:`K_{\max}=6`. Each component
:math:`u_{c,k}[n]` is a combination of sinusoids and nonsinusoidal
pieces: amplitude- and frequency-modulated tones, linear or quadratic
chirps, and intermittent oscillations under a smooth window. Those
modes are summed into a clean mixture, and noise is added to form the
observation.

Cross-channel alignment
~~~~~~~~~~~~~~~~~~~~~~~

A multivariate decomposition needs the same mode index to mean the same
oscillation on every channel. Each mode is assigned one of three
layouts: fully shared, partially shared, or private to a single
channel, with probabilities 50%, 30%, and 20%. Each channel then
receives its own gain, phase, and delay. Delays range from :math:`0` to
:math:`N/4` samples. Mode indices stay aligned across channels. Every
channel contains at least one mode, and every generated mode appears in
at least one channel.

Shared optimal mask
~~~~~~~~~~~~~~~~~~~

The network always emits :math:`K_{\mathrm{out}}=K_{\max}+1=7` slots.
Inactive signal slots are padded with zeros, and the noise
:math:`\varepsilon_c[n]` is placed in the last slot. A real FFT of the
observation and of every component gives :math:`X_c[f]` and
:math:`U_{c,k}[f]`. Because one filter bank is shared by the record, the
oracle gain vector at a frequency bin minimizes the recovery error on
all channels at once:

.. math::

   \mathbf{M}^{\star}[f]
   =
   \underset{\mathbf{m}\in\Delta_{K_{\mathrm{out}}}}{\arg\min}
   \sum_{c=1}^{C}\sum_{k=1}^{K_{\mathrm{out}}}
   \left|m_k X_c[f]-U_{c,k}[f]\right|^2.

Here :math:`\mathbf{m}=(m_1,\ldots,m_{K_{\mathrm{out}}})^{\mathsf T}` is
a candidate vector of real gains, and
:math:`\mathbf{M}^{\star}[f]` is the minimizer, with entries
:math:`M_k^{\star}[f]`. The gains lie on the probability simplex

.. math::

   \Delta_{K_{\mathrm{out}}}
   =
   \left\{
   \mathbf{m}\in\mathbb{R}^{K_{\mathrm{out}}}:
   m_k\ge 0,\ \sum_{k=1}^{K_{\mathrm{out}}} m_k=1
   \right\}.

Nonnegative gains that sum to one keep the mixture reconstruction and
force every channel to use the same filter. :math:`\mathbf{M}^{\star}[f]`
is the label for the mask the network predicts.

Optimal mask computation
~~~~~~~~~~~~~~~~~~~~~~~~

On bins whose cross-channel energy
:math:`A[f]=\sum_c |X_c[f]|^2` is positive, the unconstrained real gain
is the phase-sensitive correlation of each component with the mixture:

.. math::

   a_k[f]
   =
   \frac{
   \sum_{c=1}^{C}
   \operatorname{Re}\!\left(U_{c,k}[f]\, X_c^{*}[f]\right)
   }{
   A[f]
   }.

Collecting these gains in :math:`\mathbf{a}[f]` and completing the
square reduces the least-squares problem to a Euclidean projection onto
the simplex:

.. math::

   \mathbf{M}^{\star}[f]
   =
   \Pi_{\Delta_{K_{\mathrm{out}}}}\!\left(\mathbf{a}[f]\right),
   \qquad
   M_k^{\star}[f]
   =
   \max\!\left(a_k[f]-\tau[f], 0\right).

ModeMaskGen sorts the gains and chooses the threshold :math:`\tau[f]`
so that the projected gains sum to one. Those values are the oracle
labels. At inference, AMSDNN predicts :math:`\mathbf{M}[f]` directly and
does not solve this projection.

Noise
~~~~~

Thirty percent of records are noise-free. The other records are split
across three signal-to-noise ranges: :math:`[10, 30]` dB with
probability 40%, :math:`[0, 10]` dB with probability 20%, and
:math:`[-5, 0]` dB with probability 10%. The target ratio for a noisy
record is drawn uniformly inside the chosen range, and white Gaussian
noise is added at that level.

With the output width fixed, generating one record costs
:math:`\mathcal{O}(C K_{\max} N \log N)`. Since :math:`K_{\max}=6` and a
record has at most 64 channels, the cost in the length :math:`N` is
:math:`\mathcal{O}(N \log N)`. New records are drawn throughout
pretraining so the same mixture is not reused.

Model architecture
------------------

.. image:: ../_static/figures/AMSDNN.png
   :align: center
   :width: 100%
   :alt: AMSDNN architecture: spectral patching, a two-axis Transformer, and mask prediction

Records that share a length are packed into channel rows. A group id
marks which rows belong to the same record, so channel attention cannot
cross from one mixture to another. A real FFT produces the spectrum.
Its real part, imaginary part, and magnitude are cut into aligned
patches and embedded as tokens of a fixed width. Different lengths
therefore change how many tokens there are, not the width of a token.

The backbone is a pre-norm Transformer. Each layer runs frequency
attention, then channel attention, then one feed-forward network, with
RMSNorm before every sublayer and a residual around it. For an input
sequence :math:`\mathbf{Y}`, head :math:`r` forms

.. math::

   \mathbf{Q}_r = \mathbf{Y} W_{Q,r},
   \quad
   \mathbf{K}_r = \mathbf{Y} W_{K,r},
   \quad
   \mathbf{V}_r = \mathbf{Y} W_{V,r}.

Rotary positions are applied to the queries and keys of frequency
attention only. With an additive mask :math:`\mathbf{A}`, multi-head
attention is

.. math::

   \operatorname{head}_r
   =
   \operatorname{softmax}\!\left(
   \frac{\widetilde{\mathbf{Q}}_r \widetilde{\mathbf{K}}_r^{\mathsf{T}}}
   {\sqrt{d_k}}
   + \mathbf{A}
   \right)
   \mathbf{V}_r.

Frequency attention uses a zero mask, so every frequency token in a
channel can see the others. Channel attention is taken after swapping
the channel axis with the token axis. Its mask keeps only rows of the
same record:

.. math::

   (\mathbf{A}_{\mathrm{ch}})_{ij}
   =
   \begin{cases}
   0, & g_i = g_j, \\
   -\infty, & g_i \neq g_j.
   \end{cases}

The last hidden states are projected to seven gain logits per frequency
bin. A softmax makes the gains nonnegative and sum to one, and gains
that belong to the same record are averaged into one shared mask. Each
mask multiplies the complex spectrum, and an inverse FFT returns that
slot to the time domain.

Pretraining losses
------------------

Four losses supervise the reconstruction, the gains, the order of the
modes, and the spectrum of the noise. The first three are computed on
one record. The noise-spectrum term is computed on the batch. Their sum
is

.. math::

   \mathcal{L}
   =
   \mathcal{L}_{\mathrm{time}}
   + \mathcal{L}_{\mathrm{freq}}
   + \lambda_{\mathrm{order}} \mathcal{L}_{\mathrm{order}}
   + \lambda_{\mathrm{white}} \mathcal{L}_{\mathrm{white}},

with :math:`\lambda_{\mathrm{order}}=0.25` and
:math:`\lambda_{\mathrm{white}}=0.005`.

Time-domain reconstruction
~~~~~~~~~~~~~~~~~~~~~~~~~~

The reconstruction loss is the squared error of every channel and every
slot, divided by the energy of the ground-truth components:

.. math::

   \mathcal{L}_{\mathrm{time}}
   =
   \frac{
   \sum_{c=1}^{C}\sum_{k=1}^{K_{\mathrm{out}}}
   \left\|\widehat{u}_{c,k}-u_{c,k}\right\|_2^2
   }{
   \sum_{c=1}^{C}\sum_{k=1}^{K_{\mathrm{out}}}
   \left\|u_{c,k}\right\|_2^2+\epsilon
   }.

:math:`u_{c,k}` is the ground-truth component and
:math:`\widehat{u}_{c,k}` is the estimate. The last slot is the noise,
:math:`u_{c,K_{\mathrm{out}}}=\varepsilon_c`. A positive :math:`\epsilon`
keeps the denominator from vanishing. Empty slots and the noise slot of
a noise-free record are supervised toward zero, so the model does not
invent a component that was not in the mixture.

Oracle mask supervision
~~~~~~~~~~~~~~~~~~~~~~~

The frequency loss matches the predicted gains to the oracle masks from
ModeMaskGen:

.. math::

   \mathcal{L}_{\mathrm{freq}}
   =
   \frac{
   \sum_f v_f \sum_{k=1}^{K_{\mathrm{out}}}
   \left(M_k[f]-M_k^{\star}[f]\right)^2
   }{
   K_{\mathrm{out}} \max\!\left(\sum_f v_f, 1\right)
   }.

:math:`M_k[f]` is the predicted gain and :math:`M_k^{\star}[f]` is the
oracle label. The indicator :math:`v_f\in\{0,1\}` keeps only frequency
bins that have a reliable label. Because the mask is shared, this loss
is evaluated once per record rather than once per channel.

Mode-order regularization
~~~~~~~~~~~~~~~~~~~~~~~~~

Signal modes are encouraged to leave the network in descending frequency
order. The spectral energy of recovered mode :math:`k` is first summed
over channels:

.. math::

   P_k[f]
   =
   \gamma_f \sum_{c=1}^{C}
   \left|\widehat{U}_{c,k}[f]\right|^2,
   \qquad k=1,\ldots,K_{\max}.

:math:`\widehat{U}_{c,k}[f]` is the complex spectrum of that estimate.
The one-sided weight :math:`\gamma_f` equals 1 at DC and, when
:math:`N` is even, at the Nyquist bin. It equals 2 on the remaining
bins. The normalized spectral centroid of the mode is

.. math::

   \widehat{\mu}_k
   =
   \frac{
   \sum_f \nu_f P_k[f]
   }{
   \max\!\left(\sum_f P_k[f], \epsilon\right)
   },
   \qquad
   \nu_f = \frac{2f}{N}.

A pair of adjacent modes is penalized only when the higher-index mode
has the higher centroid:

.. math::

   \mathcal{L}_{\mathrm{order}}
   =
   \frac{
   \sum_{k=1}^{K_{\max}-1} r_k
   \left[\max\!\left(0, \widehat{\mu}_{k+1}-\widehat{\mu}_k\right)\right]^2
   }{
   \max\!\left(\sum_{k=1}^{K_{\max}-1} r_k, 1\right)
   }.

The indicator :math:`r_k\in\{0,1\}` is read from the labels. It is 1
only when both modes exist, both have enough energy, and both the true
components and the oracle reconstruction already decrease in centroid.
Noise, empty slots, and unreliable pairs are left out. If no pair
qualifies, the loss is zero.

White-noise spectral constraint
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

White noise has a flat spectrum, and that fact is used to keep signal
energy out of the noise slot. Under an orthonormal FFT, the predicted
noise power is averaged over the valid rows of the batch:

.. math::

   \overline{P}_{\widehat{\varepsilon}}[f]
   =
   \frac{1}{|\mathcal{I}_f|}
   \sum_{i\in\mathcal{I}_f}
   \left|\widehat{E}_i[f]\right|^2.

:math:`\widehat{E}_i[f]` is the predicted noise spectrum of channel row
:math:`i`, and :math:`\mathcal{I}_f` is the set of rows for which bin
:math:`f` is valid. The ground-truth noise variance
:math:`\sigma_{\varepsilon}^2`, pooled over valid time samples, defines
a flat reference. The loss is one minus a stabilized cosine similarity
between the predicted noise spectrum and that flat reference:

.. math::

   \mathcal{L}_{\mathrm{white}}
   =
   1
   -
   \operatorname{cosim}_{\epsilon}\!\left(
   \overline{\mathbf{P}}_{\widehat{\varepsilon}},
   \sigma_{\varepsilon}^2 \mathbf{1}
   \right).

This term controls the shape of the noise spectrum. The time-domain
loss controls its amplitude and its waveform.
