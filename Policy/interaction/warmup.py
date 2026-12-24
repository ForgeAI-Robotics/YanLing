"""Actor warm-up scheduling for an exact checkpoint continuation."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ActorWarmup:
    start_updates: int
    delay: int
    reward_reset: bool
    legacy_absolute: bool = False

    @property
    def critic_only(self):
        return self.reward_reset and not self.legacy_absolute and self.delay > 0

    @property
    def target(self):
        return self.start_updates + self.delay if self.critic_only else self.delay
