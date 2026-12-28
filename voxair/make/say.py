"""Progress lines from a step to run.py."""


def progress(fraction, text=""):
    print(f"@@ {min(1.0, max(0.0, fraction)):.4f} {text}", flush=True)


class Stop(SystemExit):
    """End a step with a message for the user."""

    def __init__(self, text):
        self.text = text
        print("!! " + text, flush=True)
        super().__init__(3)
