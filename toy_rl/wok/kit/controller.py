class Controller:
    """Starting point: holds the wok still."""

    def __init__(self, arm):
        self.arm = arm

    def act(self, obs):
        return self.arm.home
