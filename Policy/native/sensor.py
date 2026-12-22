"""Measurement interventions after noise and before actor feature extraction."""

from collections import deque


class ObjectStream:
    modes = ("live", "delay", "hold", "bias")

    def __init__(self, mode):
        if mode not in self.modes:
            raise ValueError(mode)
        self.mode = mode
        self.samples = deque(maxlen=11)

    def apply(self, x, tick):
        if self.mode == "bias":
            x[:, 115] += 0.03
        elif self.mode == "delay":
            self.samples.append(x[:, 115:].clone())
            x[:, 115:] = self.samples[0]
        elif self.mode == "hold":
            if tick == 74:
                self.samples.append(x[:, 115:].clone())
            if 75 <= tick < 125:
                x[:, 115:] = self.samples[0]
