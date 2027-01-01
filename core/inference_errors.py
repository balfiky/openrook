"""Signals that must reach the caller whole, separate from optional inference failures.

Research resource limits, and a model that cannot be given a person's images.
"""


class ResearchBudgetExceeded(RuntimeError):
    def __init__(self, resume_at: float):
        self.resume_at = resume_at
        super().__init__(f"Inference resource period exhausted; resumes at {resume_at:.0f}")


class ResearchStudyLimit(RuntimeError):
    """A permanent, recorded resource stop for one bounded study."""


class MultimodalNotSupportedError(RuntimeError):
    """The configured model cannot be given the images of this turn.

    It says no more than that and the status code: a server's own answer may repeat the request,
    images included.
    """

    def __init__(self, status_code: int | None = None):
        self.status_code = status_code
        status = "" if status_code is None else f" (status {status_code})"
        super().__init__(f"The configured language model did not accept the images{status}")
