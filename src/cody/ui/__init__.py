from .base import UI, UIEvent
from .tui import TuiUI

# def __getattr__(name: str):
#     if name == "TuiUI":
#         from .tui import TuiUI
#         return TuiUI
#     raise AttributeError(name)


__all__ = ["UI", "UIEvent", "TuiUI"]
