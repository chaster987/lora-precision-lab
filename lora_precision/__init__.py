"""Backend-independent allocation of a per-site LoRA precision budget."""

from .policy import Group, choose

__all__ = ["Group", "choose"]
