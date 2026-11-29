"""A stream dropped without being closed stayed open in PortAudio, holding a
pointer to its callback - which Python had freed. After an audio hardware
error ("Unspecified Audio Hardware Error", the input stalling), stopping the
input stream raised, its close was skipped, and CoreAudio's next input cycle
called the freed callback: the app segfaulted (EXC_BAD_ACCESS in
AdaptingInputOnlyProcess -> ffi_closure). These cover streams always being
closed and kept, and the output never being closed under a write."""

import threading
import time

import numpy as np
import pytest

from sts.audio import devices
from sts.audio.capture import AudioCapture
from sts.audio.playback import AudioPlayback
from sts.config import AudioConfig


class _BrokenStream:
    """A stream whose device has failed: stopping it raises."""

    def __init__(self, start_error=None):
        self.closed = False
        self.start_error = start_error

    def start(self):
        if self.start_error:
            raise self.start_error

    def stop(self):
        raise RuntimeError("Internal PortAudio error -9986")

    def abort(self):
        raise RuntimeError("Internal PortAudio error -9986")

    def close(self, ignore_errors=True):
        self.closed = True


def test_an_input_stream_that_fails_to_stop_is_still_closed_and_kept():
    capture = AudioCapture(AudioConfig(source="alsa"))
    stream = capture._stream = _BrokenStream()
    capture.stop()
    assert stream.closed
    assert any(kept is stream for kept in devices._released)  # its callback stays alive


def test_an_input_stream_that_fails_to_start_is_closed_and_kept(monkeypatch):
    stream = _BrokenStream(start_error=RuntimeError("Error starting stream: Internal PortAudio error"))
    monkeypatch.setattr("sts.audio.capture.sd.InputStream", lambda **kw: stream)
    with pytest.raises(RuntimeError):
        AudioCapture(AudioConfig(source="alsa"))._open_stream(512)
    assert stream.closed
    assert any(kept is stream for kept in devices._released)


def test_only_the_newest_released_streams_are_kept():
    for _ in range(devices._RELEASED_KEPT + 5):
        devices.release_stream(_BrokenStream())
    assert len(devices._released) == devices._RELEASED_KEPT


class _SlowStream:
    """An output stream whose write takes as long as real playback would,
    recording whether it was ever written to after being closed."""

    def __init__(self, **kwargs):
        self.closed = False
        self.written_after_close = False

    def start(self):
        pass

    def abort(self):
        pass

    def close(self, ignore_errors=True):
        self.closed = True

    def write(self, samples):
        if self.closed:
            self.written_after_close = True
        time.sleep(len(samples) / 48_000)
        return False


def test_closing_the_output_from_another_thread_waits_for_the_write_in_progress(monkeypatch):
    streams = []
    monkeypatch.setattr("sts.audio.playback.sd.OutputStream", lambda **kw: streams.append(_SlowStream()) or streams[-1])
    monkeypatch.setattr("sts.audio.playback.sd.check_output_settings", lambda **kw: None)
    monkeypatch.setattr("sts.audio.playback.sd.query_devices", lambda device, kind: {"index": 0, "name": "Stub"})
    pb = AudioPlayback(AudioConfig())
    player = threading.Thread(target=pb.play, args=(np.zeros(48_000 * 3, dtype=np.float32), 48_000))
    player.start()
    time.sleep(0.2)  # mid-clip
    started = time.monotonic()
    pb.forget_devices()  # what re-initializing audio after a device error does, from the watchdog thread
    assert time.monotonic() - started < 0.5  # the write stopped at its next chunk, not after the whole clip
    player.join(timeout=1)
    assert not player.is_alive()
    assert streams[0].closed and not streams[0].written_after_close
