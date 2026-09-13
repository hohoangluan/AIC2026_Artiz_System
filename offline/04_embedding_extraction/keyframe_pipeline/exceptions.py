class KeyframePipelineError(Exception):
    """Base exception for public pipeline failures."""


class InvalidArgumentError(KeyframePipelineError):
    pass


class DatasetLayoutError(KeyframePipelineError):
    pass


class InvalidKeyframeInputError(KeyframePipelineError):
    pass


class ModelConfigurationError(KeyframePipelineError):
    pass


class ModelInferenceError(KeyframePipelineError):
    pass


class ArtifactValidationError(KeyframePipelineError):
    pass


class OutputAlreadyExistsError(KeyframePipelineError):
    pass
