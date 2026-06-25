from __future__ import annotations


class PatternFindError(Exception):
    """Base application exception."""


class NotFoundError(PatternFindError):
    """Raised when a requested entity does not exist."""


class ValidationError(PatternFindError):
    """Raised when a domain input is invalid."""


class ExternalServiceError(PatternFindError):
    """Raised when an upstream service cannot satisfy a request."""

