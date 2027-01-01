"""Expected failures that the CLI can report without a traceback."""


class UserError(RuntimeError):
    """Use a separate CLI message for sensitive or already printed details."""

    def __init__(self, message: str, *, cli_message: str | None = None) -> None:
        super().__init__(message)
        self.cli_message = message if cli_message is None else cli_message


class UserInputError(ValueError):
    """Invalid input with a message suitable for display."""
