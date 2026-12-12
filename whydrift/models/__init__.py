"""Learned models implementing contracts.Model. M3 and M3s are available."""

from whydrift.models.m3 import HamiltonianNN
from whydrift.models.separable import SeparableHNN

__all__ = ["HamiltonianNN", "SeparableHNN"]
