"""PCM format and clock shared by the Phase A probes."""
import time

RATE = 24_000
SAMPLES = 480                 # 20 ms of mono PCM
SIZE = SAMPLES * 2
PERIOD = SAMPLES / RATE
GROUP = 4                     # Reassemble one 80 ms neural frame.


def wait_until(deadline):
    remaining = deadline - time.monotonic()
    if remaining > 0:
        time.sleep(remaining)
