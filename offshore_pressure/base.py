"""Shared physical constants and array operations."""

G = 9.80665e-6
FT = 0.3048
PSI = 0.006894757293168


def pick(z, ix):
    return {k: v[ix] for k, v in z.items()}
