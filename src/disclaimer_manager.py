"""Research disclaimer consent state (FR-6, IR-2)."""

DISCLAIMER_TEXT = (
    "TransXray is a research prototype built for a final year project. It is not a medical device "
    "and has not been clinically validated. Its outputs are model predictions for research and "
    "educational purposes only. They are not a diagnosis and must not be used to make clinical decisions."
)

BANNER_TEXT = "Research tool only. Not a medical diagnostic device. Predictions are not a diagnosis."


class DisclaimerManager:
    KEY = "consent_acknowledged"

    def __init__(self, state):
        # `state` is st.session_state in the app; any dict works in tests.
        self.state = state

    def acknowledge(self) -> None:
        self.state[self.KEY] = True

    def is_acknowledged(self) -> bool:
        return bool(self.state.get(self.KEY, False))

    def reset(self) -> None:
        self.state[self.KEY] = False
