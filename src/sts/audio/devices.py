"""Lists the machine's audio devices for the configuration dialog, and checks a
device will open with the settings the pipeline needs before it is switched to."""

import sounddevice as sd

# Streams released by release_stream, kept alive (see there).
_released: list = []
_RELEASED_KEPT = 32


def describe_devices(input_device: int | None, output_device: int | None) -> dict:
    """Input and output devices (index + display name), the current selection
    (None = the system default), and which devices the system defaults are."""
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    show_api = len(hostapis) > 1  # on Windows the same card appears once per host API

    def label(device: dict) -> str:
        return f"{device['name']} ({hostapis[device['hostapi']]['name']})" if show_api else device["name"]

    def default_index(kind: str) -> int | None:
        try:
            return int(sd.query_devices(kind=kind)["index"])
        except Exception:
            return None

    return {
        "type": "devices",
        "inputs": [{"index": i, "name": label(d)} for i, d in enumerate(devices) if d["max_input_channels"] > 0],
        "outputs": [{"index": i, "name": label(d)} for i, d in enumerate(devices) if d["max_output_channels"] > 0],
        "input": input_device,
        "output": output_device,
        "default_input": default_index("input"),
        "default_output": default_index("output"),
    }


def check_input(device: int | None, sample_rate: int, channels: int) -> None:
    """Raises if the device can't capture at all - not necessarily at
    `sample_rate` exactly. PortAudio's raw ALSA "hw" access (no "plug"
    layer) means many real sound cards - an onboard Line-In codec, say -
    only accept a couple of fixed hardware rates like 44100/48000 and
    flatly reject an arbitrary one like the pipeline's 16kHz; AudioCapture
    falls back to the device's own rate and resamples, so this check
    should accept exactly what AudioCapture will actually end up doing."""
    try:
        sd.check_input_settings(device=device, channels=channels, samplerate=sample_rate, dtype="float32")
    except Exception:
        info = sd.query_devices(device, "input")
        sd.check_input_settings(device=device, channels=channels, samplerate=info["default_samplerate"], dtype="float32")


def check_output(device: int | None, sample_rate: int) -> None:
    """Raises if the device can't play mono audio at all - not necessarily
    at `sample_rate` exactly. Same reasoning as check_input: a real hardware
    codec's Line Out, opened via PortAudio's raw ALSA "hw" access, may only
    accept its own fixed rate (e.g. 44100/48000) and reject the TTS model's
    native rate outright; AudioPlayback._target_rate already resamples for
    exactly this case, so this check should accept whatever it will end up
    actually doing instead of failing before playback ever gets a chance to."""
    try:
        sd.check_output_settings(device=device, channels=1, samplerate=sample_rate, dtype="float32")
    except Exception:
        info = sd.query_devices(device, "output")
        sd.check_output_settings(device=device, channels=1, samplerate=info["default_samplerate"], dtype="float32")


def release_stream(stream) -> Exception | None:
    """Stops and closes a PortAudio stream that's being discarded - and keeps
    the Python object anyway. Returns what went wrong, if anything (closing
    goes ahead regardless).

    A stream's callback lives in its Python object (sounddevice's cffi
    closure), and nothing closes the PortAudio stream when the object is
    dropped. After an audio hardware error, stopping one has failed - and
    with the close skipped and the object dropped, CoreAudio called the
    freed callback on its next input cycle: a segfault (EXC_BAD_ACCESS in
    AdaptingInputOnlyProcess -> ffi_closure). So it's always closed, and the
    object kept, in case CoreAudio calls it once more on its way out."""
    error = None
    try:
        # Drops what's buffered (unlike stop(), doesn't wait for it to play
        # out); its own error - say, already stopped - doesn't matter.
        stream.abort()
    except Exception:
        pass
    try:
        stream.close(ignore_errors=False)
    except Exception as exc:
        error = exc
    _released.append(stream)
    del _released[:-_RELEASED_KEPT]
    return error


def reinitialize_audio_system() -> None:
    """Rebuilds PortAudio's view of the machine's audio devices.

    PortAudio enumerates devices once, when sounddevice is imported, and
    keeps using that snapshot. After the machine sleeps and wakes, or a
    device is plugged in/removed or the default output changes, the snapshot
    is stale: streams opened against it fail with errors like
    "Internal PortAudio error -9986", and an open input stream may just stop
    delivering. Terminating and re-initializing PortAudio re-enumerates
    everything (the same thing a restart of the process would do).

    Every stream must be closed *before* this is called - terminating
    invalidates them, and touching one afterwards can crash. Uses
    sounddevice's private _initialize/_terminate, which is the standard way
    to do this (there's no public API for it).
    """
    sd._terminate()
    sd._initialize()
