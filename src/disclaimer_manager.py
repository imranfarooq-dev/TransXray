"""Research disclaimer consent state (FR-6, IR-2)."""

DISCLAIMER_TEXT = (
    "TransXray is a research prototype built for a final year project. It is not a medical device "
    "and has not been clinically validated. Its outputs are model predictions for research and "
    "educational purposes only. They are not a diagnosis and must not be used to make clinical decisions."
)

BANNER_TEXT = "Research tool only. Not a medical diagnostic device. Predictions are not a diagnosis."


class DisclaimerManager:
    """Tracks whether the user has acknowledged the research disclaimer in this session."""

    KEY = "consent_acknowledged"

    def __init__(self, state):
        # `state` is st.session_state in the app; any dict works in tests.
        self.state = state

    def acknowledge(self) -> None:
        """Record that the user clicked "I Acknowledge"."""
        self.state[self.KEY] = True

    def is_acknowledged(self) -> bool:
        """True once the disclaimer has been acknowledged in this session."""
        return bool(self.state.get(self.KEY, False))

    def reset(self) -> None:
        """Require the disclaimer again on the next request."""
        self.state[self.KEY] = False
