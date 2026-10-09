"""Errors raised by schema validators."""


class SchemaError(Exception):
    """Raised when a shared file violates its schema."""

    def __init__(self, messages: list[str]) -> None:
        self.messages = messages
        super().__init__("; ".join(messages))
