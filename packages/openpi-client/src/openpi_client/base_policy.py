import abc
from typing import Dict


class BasePolicy(abc.ABC):
    @abc.abstractmethod
    def infer(self, obs: Dict) -> Dict:
        """Infer actions from observations."""

    def infer_streaming(self, obs: Dict, *, on_actions_ready=None, early_stop_actions: int | None = None) -> Dict:
        """Infer actions from observations with streaming output."""
        raise NotImplementedError("Streaming inference is not implemented for this policy.")

    def reset(self) -> None:
        """Reset the policy to its initial state."""
        pass
