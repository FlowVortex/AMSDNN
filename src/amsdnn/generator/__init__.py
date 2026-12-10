"""Adaptive Multivariate Signal Decomposition Neural Network record generator."""

from importlib.resources import files

from amsdnn.generator.config import AMSDNNGeneratorConfig
from amsdnn.generator.errors import ConfigError, GenerationError
from amsdnn.generator.generator import AMSDNNDataGenerator
from amsdnn.generator.job import draw_record

PACKAGED_GENERATOR_CONFIG = files("amsdnn.generator").joinpath("amsdnn_generator.json")

__all__ = [
    "AMSDNNDataGenerator",
    "AMSDNNGeneratorConfig",
    "ConfigError",
    "GenerationError",
    "PACKAGED_GENERATOR_CONFIG",
    "draw_record",
]
