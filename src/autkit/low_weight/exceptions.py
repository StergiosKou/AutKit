"""Public exceptions for low-weight search representations."""


class RepresentationNotApplicableError(ValueError):
    """The requested search representation lacks a verified applicable structure.

    The message records the measured defect or bounded detection miss.
    """


class CompletionNotEstablishedError(RuntimeError):
    """Required class completion remains unproved.

    Attributes:
        stop_reason: Phase or limit that stopped completion.
        completion_mode: Attempted completion route.
    """

    def __init__(self, message: str, *, stop_reason: str, completion_mode: str) -> None:
        super().__init__(message)
        self.stop_reason = str(stop_reason)
        self.completion_mode = str(completion_mode)


class LowWeightValidationError(ValueError):
    """The requested validation policy is invalid for this result or store.

    Attributes:
        level: Requested validation level.
        context: Validation route that raised the error.
    """

    def __init__(self, message: str, *, level: str, context: str) -> None:
        super().__init__(message)
        self.level = str(level)
        self.context = str(context)


__all__ = [
    "CompletionNotEstablishedError",
    "LowWeightValidationError",
    "RepresentationNotApplicableError",
]
