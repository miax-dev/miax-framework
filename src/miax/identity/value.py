"""The identity value.

An ``Identity`` is an immutable wrapper around a UUID or a caller-chosen name.
Anything may create one; no registry is involved. ``str(identity)`` is the form
that crosses storage, log and wire boundaries.
"""

from uuid import UUID, uuid4

MAX_LENGTH = 256


class Identity:
    """An immutable, hashable component identifier."""

    __slots__ = ('_text',)

    def __init__(self, text: 'str | Identity'):
        if isinstance(text, Identity):
            text = text._text
        if not isinstance(text, str) or not text or text.strip() != text or len(text) > MAX_LENGTH:
            raise ValueError(f'An identity must be 1-{MAX_LENGTH} characters without surrounding whitespace.')
        object.__setattr__(self, '_text', text)

    @classmethod
    def new(cls) -> 'Identity':
        """A fresh random (UUID4) identity."""
        return cls(str(uuid4()))

    @property
    def text(self) -> str:
        return self._text

    @property
    def uuid(self) -> UUID | None:
        """The UUID this identity wraps, or None for a named identity."""
        try:
            parsed = UUID(self._text)
        except ValueError:
            return None
        return parsed if str(parsed) == self._text.lower() else None

    def __setattr__(self, name, value):
        raise AttributeError('Identity is immutable.')

    def __delattr__(self, name):
        raise AttributeError('Identity is immutable.')

    def __reduce__(self):
        return Identity, (self._text,)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return f'Identity({self._text!r})'

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Identity) and self._text == other._text

    def __hash__(self) -> int:
        return hash((Identity, self._text))
