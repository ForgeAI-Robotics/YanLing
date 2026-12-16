"""Prepare causal controller history at sampled pre-decision resets."""

import torch


def paired_reset_indices(ids, fault, times, delays=None):
    """Index the complete state of each pair before its first branch decision."""
    if delays is not None:
        # The pedal policy uses a different switch frame for each layout.
        times = torch.minimum(times, delays[ids].flatten().long() - 1)
    return 2 * ids + fault.long(), times


@torch.no_grad()
def reset_history(loop):
    """Warm the frozen controller with past sensor states only, during training."""
    bank = loop.bank
    n = bank.x.shape[0]
    dev = bank.x.device
    h = torch.zeros(10, n, 93, device=dev)
    last = torch.zeros(n, 29, device=dev)
    memory = torch.zeros(n, loop.student.memsize, device=dev)
    prev = torch.zeros(n, 41, device=dev)
    pre = torch.zeros_like(last)
    states = []
    for k in range(loop.student.decision):
        states.append((h, last, prev, pre))
        x = bank.x[:, k]
        prev, last, h, pre, memory = loop.student.act(
            x,
            last,
            h,
            torch.full((n,), k == 0, device=dev, dtype=torch.bool),
            prev,
            pre,
            memory,
        )
    return tuple(torch.stack(group) for group in zip(*states, strict=True))
