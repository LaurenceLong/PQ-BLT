"""Byte-weighted plateau feedback for the BPE Guided Linear controller."""

from dataclasses import dataclass


GAINS = (4.0, 12.0, 36.0)


@dataclass
class AdaptiveGuidedGain:
    level: int = 0
    updates: int = 0
    payload_bytes: int = 0
    bpe_positions: int = 0
    actual_positions: int = 0
    previous_rate: float | None = None
    previous_beta: float | None = None
    plateau_checks: int = 0

    @property
    def gain(self):
        return GAINS[self.level]

    def observe(self, *, payload_bytes, bpe_positions, actual_positions, beta, target, cap):
        self.updates += 1
        self.payload_bytes += payload_bytes
        self.bpe_positions += bpe_positions
        self.actual_positions += actual_positions
        if self.updates < 32:
            return None

        bpe_rate = self.bpe_positions / self.payload_bytes
        actual_rate = self.actual_positions / self.payload_bytes
        delta_rate = None if self.previous_rate is None else actual_rate - self.previous_rate
        delta_beta = None if self.previous_beta is None else beta - self.previous_beta
        change = "hold"

        if abs(actual_rate - target) <= 0.001:
            self.level = 0
            self.plateau_checks = 0
            change = "target_band"
        elif delta_rate is not None and delta_rate >= 0.0005:
            self.level = max(0, self.level - 1)
            self.plateau_checks = 0
            change = "rate_rising"
        elif (
            delta_rate is not None
            and bpe_rate > target
            and actual_rate < target - 0.002
            and delta_beta >= 5
            and beta < cap
        ):
            self.plateau_checks += 1
            if self.plateau_checks == 2:
                if self.level < len(GAINS) - 1:
                    self.level += 1
                    change = "plateau_gain_up"
                self.plateau_checks = 0
        else:
            self.plateau_checks = 0

        self.previous_rate = actual_rate
        self.previous_beta = beta
        self.updates = self.payload_bytes = self.bpe_positions = self.actual_positions = 0
        return dict(bpe_rate=bpe_rate, actual_rate=actual_rate, beta=beta,
                    delta_rate=delta_rate, delta_beta=delta_beta,
                    plateau_checks=self.plateau_checks, decision=change)
