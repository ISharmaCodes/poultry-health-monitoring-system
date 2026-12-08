class FramePolicy:
    """
    Controls how frequently incoming camera frames are analyzed.

    This is designed for the edge-based MVP so that the system
    does not need to run AI inference on every camera frame.
    """

    def __init__(self, interval_seconds=10):
        self.interval_seconds = interval_seconds
        self.last_processed_time = None

    def should_process(self, current_time):
        if self.last_processed_time is None:
            return True

        elapsed = (
            current_time - self.last_processed_time
        ).total_seconds()

        return elapsed >= self.interval_seconds

    def mark_processed(self, current_time):
        self.last_processed_time = current_time