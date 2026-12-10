"""Errors raised by the AMSDNN record generator."""


class ConfigError(ValueError):
    """The generator configuration or the batch job parameters are illegal."""


class GenerationError(RuntimeError):
    """A record could not be generated after the allowed number of attempts."""


class RetrySample(Exception):
    """The current attempt is degenerate and another attempt may be tried."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = str(reason)
