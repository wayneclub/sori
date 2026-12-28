"""Human-readable errors. CLI turns these into exit code 2 + message."""


class SoriError(Exception):
    """User-facing error: message says what is wrong and what to do next."""


class ConfigError(SoriError):
    pass


class StateError(SoriError):
    pass
