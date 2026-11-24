"""Phase A full-duplex PCM transport and paced codec probe."""
from experiments.runs import new_run_path

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import queue
import shutil
import subprocess
import sys
import threading
import time
import wave
from array import array
from contextlib import ExitStack, contextmanager

from experiments.audio import GROUP, PERIOD, RATE, SAMPLES, SIZE, wait_until

DELAY = 8                     # Default logical loopback delay in blocks.
BUFFER_SECONDS = 2            # WSLg delivered ~1.5 seconds of PCM in a startup burst.
SILENCE = bytes(SIZE)


def pcm_bytes(samples):
    data = array("h", samples)
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


def fixture(index):
    # Distinct blocks expose swaps, repeats, and discontinuities.
    start = index * SAMPLES
    return pcm_bytes(round(4000 * math.sin(2 * math.pi * 317 * n / RATE))
                     if (n // 4800) % 5 != 4 else 0
                     for n in range(start, start + SAMPLES))


@contextmanager
def pulse(mode, device):
    args = ["pacat", "--" + mode, "--raw", "--rate=24000", "--channels=1",
            "--format=s16le", "--latency-msec=40", "--process-time-msec=20",
            "--client-name=fluffy-audio-probe"]
    if device:
        args.extend(["--device", device])
    proc = subprocess.Popen(args, stdin=subprocess.PIPE if mode == "playback" else subprocess.DEVNULL,
                            stdout=subprocess.PIPE if mode == "record" else subprocess.DEVNULL)
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        for stream in (proc.stdin, proc.stdout):
            if stream:
                stream.close()


def submit(pipe, block):
    # A 960-byte nonblocking pipe write fits within Linux PIPE_BUF.
    if os.write(pipe.fileno(), block) != SIZE:
        raise OSError("short write to playback transport")


def write_wave(path, blocks):
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        for block in blocks:
            output.writeframesraw(block)


def run(count, read_block, send_block, codec=None, delay_blocks=DELAY):
    """Receive continuously on one thread while servicing a paced playback clock."""
    captured = []
    rendered = []
    arrivals = []
    ticks = []
    ready = queue.Queue(maxsize=math.ceil(BUFFER_SECONDS / (GROUP * PERIOD)))
    incoming = queue.Queue(maxsize=ready.maxsize) if codec else ready
    failures = []
    first = threading.Event()
    stopped = threading.Event()
    dropped = 0
    output_drops = 0
    codec_events = {}
    received_all = threading.Event()

    def receive():
        nonlocal dropped
        group = []
        try:
            for index in range(count):
                if stopped.is_set():
                    return
                block = read_block(index)
                if len(block) != SIZE:
                    raise OSError(f"capture ended during block {index}")
                arrivals.append(time.monotonic())
                captured.append(block)
                first.set()
                group.append(block)
                if len(group) == GROUP or index + 1 == count:
                    try:
                        incoming.put_nowait((index + 1 - len(group), group))
                    except queue.Full:
                        dropped += len(group)
                    group = []
        except Exception as exc:
            failures.append(exc)
            first.set()
        finally:
            received_all.set()

    def process():
        nonlocal output_drops
        next_index = 0
        try:
            with codec.stream():
                while not stopped.is_set():
                    try:
                        index, group = incoming.get(timeout=PERIOD)
                    except queue.Empty:
                        if received_all.is_set() and incoming.empty():
                            break
                        continue
                    if index != next_index:
                        codec.model.reset_streaming()
                    started = time.monotonic()
                    pcm, _ = codec.encode_decode(b"".join(group))
                    codec_events[index] = (started, time.monotonic())
                    if len(pcm) != len(group) * SIZE:
                        raise ValueError("codec returned the wrong number of samples")
                    next_index = index + len(group)
                    try:
                        ready.put_nowait((index, [pcm[i:i + SIZE] for i in range(0, len(pcm), SIZE)]))
                    except queue.Full:
                        output_drops += len(group)
        except Exception as exc:
            failures.append(exc)

    if codec:
        worker = threading.Thread(target=process, name="streaming-codec", daemon=True)
        worker.start()
    thread = threading.Thread(target=receive, name="pcm-capture", daemon=True)
    thread.start()
    missing = []
    active_start, active = -1, []
    try:
        if not first.wait(5):
            raise TimeoutError("no input within five seconds")
        if failures:
            raise failures[0]
        origin = arrivals[0]
        for slot in range(count + delay_blocks):
            deadline = origin + slot * PERIOD
            wait_until(deadline)
            if failures:
                raise failures[0]
            index = slot - delay_blocks
            block = SILENCE
            if index >= 0:
                while index >= active_start + len(active):
                    try:
                        active_start, active = ready.get_nowait()
                    except queue.Empty:
                        break
                if active_start <= index < active_start + len(active):
                    block = active[index - active_start]
                else:
                    missing.append(slot)
            send_block(block)
            ticks.append(time.monotonic())
            rendered.append(block)
        thread.join(timeout=1)
        if failures:
            raise failures[0]
        if len(captured) != count:
            raise TimeoutError(f"received {len(captured)} of {count} input blocks")
    finally:
        stopped.set()
        if codec:
            worker.join(timeout=5)
            if worker.is_alive():
                raise TimeoutError("codec worker failed to stop")
    if failures:
        raise failures[0]

    late = [(actual - origin - i * PERIOD) * 1000 for i, actual in enumerate(ticks)]
    missing_set = set(missing)
    delivered_ms = {i: (ticks[i + delay_blocks] - received) * 1000 for i, received in enumerate(arrivals)
                    if i + delay_blocks not in missing_set}
    report = {
        "captured_blocks": count, "submitted_blocks": len(rendered),
        "logical_delay_ms": round(delay_blocks * PERIOD * 1000),
        "max_capture_lead_ms": round(max(
            i * PERIOD - (received - origin) for i, received in enumerate(arrivals)
        ) * 1000, 3),
        "max_capture_to_submission_ms": round(max(delivered_ms.values()), 3) if delivered_ms else None,
        "capture_queue_dropped_blocks": dropped, "missing_playback_slots": missing,
        "submission_lateness_p95_ms": round(sorted(late)[math.ceil(len(late) * .95) - 1], 3),
        "submissions_at_least_one_block_late": sum(value >= PERIOD * 1000 for value in late),
        "bit_exact_delayed_output": rendered == [SILENCE] * delay_blocks + captured if not codec else None,
        "nonzero_input_blocks": sum(any(b) for b in captured),
        "overlapping_nonzero_blocks": sum(any(a) and any(b) for a, b in zip(captured, rendered)),
        "input_pcm_sha256": hashlib.sha256(b"".join(captured)).hexdigest(),
    }
    if codec:
        frame_times = [(end - start) * 1000 for start, end in codec_events.values()]
        report.update(codec=codec.metadata, codec_frames=len(frame_times),
                      codec_output_queue_dropped_blocks=output_drops,
                      codec_p95_ms=round(sorted(frame_times)[math.ceil(.95 * len(frame_times))-1], 3) if frame_times else None,
                      codec_max_ms=round(max(frame_times), 3) if frame_times else None,
                      codec_frames_over_80_ms=sum(ms > 80 for ms in frame_times))
    delivered = [ms for i, ms in delivered_ms.items() if i >= count - 50]
    report["final_second_mean_capture_to_submission_ms"] = round(sum(delivered) / len(delivered), 3) if delivered else None
    trace = [{"slot": i, "capture_ms": round((arrivals[i] - origin) * 1000, 3) if i < count else None,
              "submit_ms": round((t - origin) * 1000, 3)} for i, t in enumerate(ticks)]
    for index, (start, end) in codec_events.items():
        trace[index]["codec_start_ms"] = round((start - origin) * 1000, 3)
        trace[index]["codec_end_ms"] = round((end - origin) * 1000, 3)
    return report, trace, captured, rendered


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["replay", "live"])
    p.add_argument("--out", type=Path, default=new_run_path(__file__), help="new directory for recordings and timings")
    p.add_argument("--seconds", type=int, help="capture length (default 5, WAV uses its own length)")
    p.add_argument("--wav", type=Path, help="replay mono 24 kHz 16-bit PCM WAV")
    p.add_argument("--timing", type=Path, help="use captured arrival times from the WAV's timing.json")
    p.add_argument("--source", help="PulseAudio input device name")
    p.add_argument("--sink", help="PulseAudio output device name")
    p.add_argument("--playout-ms", type=int, default=DELAY * 20, help="logical playback delay, in 20 ms steps")
    p.add_argument("--mimi", action="store_true", help="play audio reconstructed by frozen Mimi")
    p.add_argument("--device", choices=["cpu", "cuda"], help="Mimi device (default cpu)")
    p.add_argument("--threads", type=int, help="Mimi CPU intra-op threads")
    p.add_argument("--cpu-bf16", action="store_true", help="use CPU bfloat16 autocast for Mimi")
    args = p.parse_args()
    seconds = 5 if args.seconds is None else args.seconds
    if not 1 <= seconds <= 300:
        p.error("--seconds must be between 1 and 300")
    if args.wav and (args.mode != "replay" or args.seconds is not None):
        p.error("--wav requires replay and uses the file duration")
    if args.timing and not args.wav:
        p.error("--timing requires the matching --wav")
    if args.mode == "replay" and (args.source or args.sink):
        p.error("--source and --sink apply to live mode")
    if args.playout_ms % 20 or not 20 <= args.playout_ms <= BUFFER_SECONDS * 1000:
        p.error("--playout-ms must be a multiple of 20 from 20 to 2000")
    if args.out.exists():
        p.error("--out must be a new directory")
    if (args.device or args.threads is not None or args.cpu_bf16) and not args.mimi:
        p.error("--device, --threads and --cpu-bf16 require --mimi")
    if args.threads is not None and args.threads < 1:
        p.error("--threads must be positive")
    codec = None
    if args.mimi:
        from experiments.phase_a.mimi_codec.code.codec import MimiCodec
        codec = MimiCodec(args.device or "cpu", args.threads, args.cpu_bf16)
        # Warm the kernels before opening the devices. Each stream starts with fresh codec state.
        with codec.stream():
            codec.encode_decode(SILENCE * GROUP)
    count = seconds * 50
    with ExitStack() as stack:
        if args.mode == "live":
            if not shutil.which("pacat"):
                p.error("install pulseaudio-utils for live mode")
            mic = stack.enter_context(pulse("record", args.source))
            speaker = stack.enter_context(pulse("playback", args.sink))
            os.set_blocking(speaker.stdin.fileno(), False)
            read = lambda i: mic.stdout.read(SIZE)
            send = lambda block: submit(speaker.stdin, block)
        else:
            if args.wav:
                wav = stack.enter_context(wave.open(str(args.wav), "rb"))
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
                    p.error("expected mono 16-bit PCM at 24000 Hz")
                count = math.ceil(wav.getnframes() / SAMPLES)
                if not 1 <= count <= 15000:
                    p.error("WAV duration must be positive and at most 300 seconds")
            offsets = None
            if args.timing:
                rows = json.loads(args.timing.read_text())
                offsets = [row["capture_ms"] / 1000 for row in rows if row["capture_ms"] is not None]
                if (len(offsets) != count or offsets[0] != 0 or
                        any(not math.isfinite(t) or not 0 <= t <= 300 for t in offsets) or
                        any(a > b for a, b in zip(offsets, offsets[1:]))):
                    p.error("capture times must match the WAV and increase from zero")
            start = time.monotonic()

            def read(i):
                wait_until(start + (offsets[i] if offsets is not None else i * PERIOD))
                return wav.readframes(SAMPLES).ljust(SIZE, b"\0") if args.wav else fixture(i)

            send = lambda block: None
        report, trace, captured, rendered = run(count, read, send, codec, args.playout_ms // 20)
        if args.mode == "live":
            speaker.stdin.close()
            if speaker.wait(timeout=5):
                raise OSError("playback transport failed")
    report.update(mode=args.mode, host=platform.node(), platform=platform.platform(),
                  input_device=args.source or ("default" if args.mode == "live" else None),
                  output_device=args.sink or ("default" if args.mode == "live" else None))
    report["transport_pass"] = (report["bit_exact_delayed_output"] is not False and
                                (codec is None or report["codec_frames"] == math.ceil(count / GROUP)) and
                                not report.get("codec_output_queue_dropped_blocks") and
                                not report["missing_playback_slots"] and
                                not report["capture_queue_dropped_blocks"] and
                                not report["submissions_at_least_one_block_late"])
    if args.mode == "live" and not report["overlapping_nonzero_blocks"]:
        report["live_observation"] = "Inconclusive. Speak continuously during the probe."
    args.out.mkdir(parents=True)
    write_wave(args.out / "input.wav", captured)
    write_wave(args.out / "output.wav", rendered)
    (args.out / "timing.json").write_text(json.dumps(trace) + "\n")
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Results saved to {args.out}", file=sys.stderr)
    print(json.dumps(report, indent=2))
    if not report["transport_pass"]:
        return 1
    return 2 if "live_observation" in report else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.TimeoutExpired, wave.Error, EOFError) as exc:
        sys.exit(f"audio probe: {exc}")
