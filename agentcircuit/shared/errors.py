"""Service error codes. Messages never contain credentials or connection strings."""

from __future__ import annotations


class ServiceError(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}" if detail else code)


class RepositoryError(ServiceError):
    def __init__(self, detail: str = "", code: str = "REPOSITORY_ERROR") -> None:
        super().__init__(code, detail)


class ReadOnlyError(RepositoryError):
    def __init__(self, detail: str = "writes are only allowed inside repository.atomic") -> None:
        super().__init__(detail, code="READ_ONLY")
