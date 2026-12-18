"""Illustrative financial scenario, not estimates from the source dataset."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ExpectedLossAssumptions:
    """EAD is in the caller's monetary unit; LGD is a fraction in [0, 1]."""

    ead: float
    lgd: float

    def __post_init__(self):
        if not math.isfinite(self.ead) or self.ead < 0:
            raise ValueError("EAD must be finite and non-negative.")
        if not math.isfinite(self.lgd) or not 0 <= self.lgd <= 1:
            raise ValueError("LGD must be finite and between 0 and 1.")


# Example only: currency units per exposure and 45% loss severity.
# Neither value is inferred, calibrated, or justified by the source dataset.
ILLUSTRATIVE_ASSUMPTIONS = ExpectedLossAssumptions(ead=10_000.0, lgd=0.45)
