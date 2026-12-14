"""Exception hierarchy. Each class carries the process exit code used by the command-line interface."""


class NilouError(Exception):
    """Base class for all expected failures."""
    exit_code = 1


class InputContractError(NilouError):
    """An input file violates the documented input contract (IDs, columns, values)."""
    exit_code = 3


class ModelFormatError(NilouError):
    """A model file is missing required arrays, is malformed, or fails its integrity check."""
    exit_code = 4


class NumericalError(NilouError):
    """A numerical routine failed to converge or produced non-finite values."""
    exit_code = 5
