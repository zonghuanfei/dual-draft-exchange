"""Conditional path allocation for distinct speculative drafts."""

from .path import PathPlan, draw_cps, proposal
from .tree import Allocation, allocate, next_depth

__version__ = "0.5.0"
__all__ = ["PathPlan", "draw_cps", "proposal", "Allocation", "allocate", "next_depth"]
