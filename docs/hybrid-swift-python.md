# Research: Swift app with Python model workers

Status: research only, nothing built. Written 2026-12-06. Follows
[native-swift-refactor.md](native-swift-refactor.md), which looked at Swift
for everything.

The idea: **Swift is the app**. It owns the UI, audio in and out, captions,
playback and settings. **Python runs only the models**, wherever Python has
the newest or best-quality version of a model. The three models stay
GigaAM-v4, MADLAD-400-10B and Qwen3-TTS, all on MLX.

## Why a hybrid

New models and their improvements reach Python first:

| Model | Python on MLX | Swift on MLX |
|---|---|---|
| GigaAM-v4 | `aystream/gigaam-mlx`, a port that matches the original's output | None (v3 only) |
| Qwen3-TTS | `mlx-audio`, the engine in use now and the reference others port from. Our 956-line `qwen3.py` voice logic is built on it | `speech-swift` / `mlx-audio-swift`: ports that follow it, with fewer options |
| MADLAD-400-10B | No ready package. `mlx-examples/t5` can convert T5 models but doesn't list MADLAD; the published MLX builds are 3B, quantized | `speech-swift`'s `MADLADTranslation` (3B weights published, 10B needs converting) |

So a fully Swift app either waits for ports or ports the models itself, and
our voice logic has to be rewritten. A hybrid keeps today's quality from day
one and moves a model to Swift only when a Swift version is as good.

This is the current app turned inside out. Today `src-mac` is a thin Swift
window (981 lines) around Python, which does everything, with a web page as
its UI. In the hybrid, Swift does everything except call the models.

## How Swift and Python talk

**Recommended: separate processes.** One Python worker process per model,
started and supervised by the app.

- This is already how sts runs today (`src/sts/worker.py`, `StageProcess`):
  each model stage has its own process. On an M5 Max this was measured to
  make captions update 30× faster with everything running, because each
  process gets its own GPU queue and its own GIL.
- If a worker crashes, the app keeps running: it shows "Voice restarting",
  starts the worker again and carries on. In-process, the same fault would
  take down the UI, like the segfault fixed in 04e24dc1.
- Each worker has its own Python packages. That matters: GigaAM-v4's original
  release asks for `transformers<5` and `mlx-audio` needs `>=5`.
- MLX in Python and MLX in Swift never share a process. Nothing published
  shows the two running in one process, and the two builds of MLX's GPU code
  (`mlx.metallib`) could clash.

**The link: a pipe, with small binary messages.** The app starts
`python -m sts.worker_server <model>` and talks over its stdin/stdout. Each
message is a length-prefixed frame: a small JSON header plus raw audio as
float32 bytes when there is audio. stderr goes to the app's console as today.

| Request (Swift → Python) | Replies (Python → Swift) |
|---|---|
| `load` (model, revision, settings) | `progress` (download/loading) …, then `ready` or `error` |
| `transcribe` (16 kHz audio) | `words` (text with start and end times) |
| `translate` (text, glossary) | `translation` |
| `synthesize` (id, text, voice, pace) | `audio` pieces as they're generated …, then `done` (or `dropped`: stall/ramble cut) |
| `cancel` (id) | stops after the current piece |
| `clone_voice` (audio, name) | `voice` |

The data is small: a second of 16 kHz audio is 64 KB, and a second of 24 kHz
voice is 96 KB. Passing it through a pipe costs well under a millisecond,
next to hundreds of milliseconds of model time.

Alternatives considered:

- **Python inside the app process** (PythonKit or Python's C API): one GIL
  for all models, no crash isolation, and the GPU-sharing problem
  `worker.py` was written to solve comes back. Rejected.
- **XPC**, Apple's own inter-process messaging: native in Swift, but Python
  has no maintained XPC binding. It would need a Swift helper that launches
  Python anyway, so it adds a layer without removing the pipe.
- **gRPC or HTTP on localhost**: works, but brings back a server and adds
  dependencies to both sides for what is one parent and its child processes.

## What runs where

| Part | Where | Notes |
|---|---|---|
| UI: operator window, audience window | Swift (SwiftUI) | Replaces `index.html` |
| Audio devices, capture, playback, catch-up speed | Swift (`AVAudioEngine`, Core Audio) | Replaces PortAudio and its failure modes |
| Caption timing, finalizing, text cleaning, glossary, Bible verses | Swift | ~1,000 lines to port |
| Pipeline: queues, backlog skipping, voice states | Swift | Port of `pipeline.py` |
| Settings, model versions and Update buttons | Swift | Downloads can stay in Python (`huggingface_hub`) or move to Swift |
| GigaAM-v4 | **Python** worker (`gigaam-mlx`) | Swift later, if a Swift port appears or we write one |
| MADLAD-400-10B | **Python or Swift**, decided by a quality test (below) | |
| Qwen3-TTS and our voice logic (hold/release, stall and ramble checks, pace, level and tone matching, English bridge, voice library, cloning) | **Python** worker (`mlx-audio` + `qwen3.py`) | Stays exactly as it is now |

Each model sits behind a Swift protocol (`SpeechRecognizer`, `Translator`,
`VoiceSynthesizer`) with a Python-backed implementation. A Swift-native
implementation can replace one later, per model, without touching the rest
of the app.

### MADLAD: Python or Swift?

For best quality, run the 10B model **unquantized (bf16, ~21 GB)**, as today
on PyTorch. On MLX:

- **Swift**, `speech-swift`: loads int8 and int4 only. bf16 would need a small
  change to its loader. Quantized runs are cheaper: int8 ≈ 11 GB.
- **Python**: adapt `mlx-examples/t5` to MADLAD's checkpoint layout. It has
  the same T5 architecture, and MLX loads bf16 directly.

Either way: convert the 10B weights once, then compare bf16 and int8 against
today's PyTorch output on real sermon text. Keep the glossary placeholders
and the repetition guard from `translate/translator.py`. If int8 holds up,
Swift is the simpler choice and saves ~10 GB of memory.

## Packaging

The app still carries a Python, built the same way as now
(python-build-standalone, see `src-mac/README.md`). But with PyTorch gone
(every model on MLX, no XTTS or Drama 3), its Python shrinks: PyTorch is most
of the current ~1.6 GB build. Need to check that `gigaam-mlx`'s preprocessing
doesn't pull PyTorch back in.

- The build becomes `xcodebuild` for the app plus the existing Python step.
- Signing and notarizing: unchanged; `sign_app.py` already signs every binary
  in the bundled Python.
- The caption page and its FastAPI server go away, unless phone listeners
  stay (see "The HTTP question" in the first document).

## Compared with all-Swift

| | Hybrid | All Swift |
|---|---|---|
| Model quality on day one | Same as today | Depends on ports; GigaAM-v4 must be written |
| Newest model versions | As soon as Python has them | When ported |
| Voice logic | Kept as is | Rewritten (~1,000 lines) |
| App size | ~300–500 MB (estimate) | ~50 MB |
| Moving parts | Two languages, worker processes, a message protocol | One language, one process |
| Crash isolation | Per model | One process; a fault kills the app |
| Effort | About 6–9 weeks | About 2–3 months |

The hybrid is also a path to all-Swift: each model can move to Swift on its
own when a Swift version is at least as good.

## A possible plan

1. **Protocol and one worker (1 week):** `sts.worker_server` in Python
   exposing today's Qwen3 synthesizer over the pipe; a Swift command-line
   client that plays its output. This proves the streaming and cancel paths.
2. **Model spikes (1–2 weeks, in parallel):** GigaAM-v4 MLX with word times in
   a worker; MADLAD-10B converted to MLX, bf16 vs int8 vs today's output.
3. **Swift app (4–6 weeks):** audio, captions, pipeline, SwiftUI windows,
   settings and updates, porting the existing tests as the spec.
4. **Packaging (≤1 week):** the slimmer Python, `xcodebuild`, signing.

## Decisions needed

- Same as before: phone listeners (keep a viewer server or not), and the
  minimum macOS version (14 with MLX Swift alone; 15 if `speech-swift` is used).
- MADLAD: bf16 for best quality (~21 GB), or int8 if the comparison shows no
  loss?
- Is it worth keeping a Python worker for a model once Swift has it, as a
  fallback?
