"""Opt-in buffered monotonic CSV events for the same-host ROS runtime."""
import csv
import os
from time import monotonic_ns, sleep, time_ns


class Trace:
    def __init__(self, component):
        directory = os.environ.get("ROBOFORGE_TRACE")
        self.stream = open(os.path.join(directory, component + ".csv"), "a", buffering=65536) if directory else None
        self.writer = csv.writer(self.stream, lineterminator="\n") if self.stream else None

    def event(self, name, episode, tick, a=0, b=0, stamp=None):
        if self.writer:
            self.writer.writerow((monotonic_ns() if stamp is None else stamp, name, episode, tick, int(a), int(b)))

    def flush(self):
        if self.stream:
            self.stream.flush()

    def close(self):
        if self.stream:
            self.stream.close()


def host():
    trace = Trace("host")
    period = 10_000_000
    deadline = monotonic_ns()
    try:
        while True:
            now = monotonic_ns()
            trace.event("heartbeat", 0, 0, deadline, time_ns(), stamp=now)
            deadline += ((now - deadline) // period + 1) * period
            sleep(max(0, deadline - monotonic_ns()) / 1e9)
    except KeyboardInterrupt:
        pass
    finally:
        trace.close()


if __name__ == "__main__":
    host()
