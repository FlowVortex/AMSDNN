"""Adaptive multivariate signal decomposition.

Load a checkpoint with :class:`amsdnn.pipeline.AMSDNNPipeline` and call
``fit_transform``. Slots 0 through 5 are signal modes. Slot 6 is noise.
A univariate mixture has shape ``[1, T]`` and a multivariate mixture has
shape ``[C, T]``.
"""
