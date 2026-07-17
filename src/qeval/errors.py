"""Exceptions for fail-closed behavior.

Every error here represents a condition where the harness must stop rather than
continue with a degraded or ambiguous result (see AGENTS.md, "fail closed").
"""

from __future__ import annotations


class QEvalError(Exception):
    """Base class for all qeval errors."""


class ConfigError(QEvalError):
    """Configuration is missing, contains unknown keys, or fails validation."""


class ModelVerificationError(QEvalError):
    """A registered model failed hash, size, permission, or format verification."""


class EngineError(QEvalError):
    """An engine could not be started, inspected, or health-checked."""


class UnsupportedCapabilityError(EngineError):
    """An experiment requires a capability the selected engine does not declare."""


class VersionUnknownError(EngineError):
    """An engine's version or build identity could not be determined."""


class ResponseAssociationError(QEvalError):
    """A generation response could not be associated with its originating request."""


class RunDirectoryExistsError(QEvalError):
    """The selected run directory already contains output files."""


class ProvenanceError(QEvalError):
    """Required provenance information could not be collected."""
