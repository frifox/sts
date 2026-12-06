# Plan: a native Swift app with Swift and Python model engines

Status: plan, no code yet. Updated 2026-12-06. Background research:
[native-swift-refactor.md](native-swift-refactor.md).

## Goal

A native macOS app written in Swift: native UI, native audio, no web server.
Three models, all on MLX:

- Speech recognition: **GigaAM-v4**
- Translation: **MADLAD-400-10B-MT**, at **full precision (bf16)**
- Voice: **Qwen3-TTS** (Base for cloning, CustomVoice for the presets)

Each model runs on one of two **engine types**:

- **Swift engine**: the model on MLX Swift, inside the app. The target for
  every model, because it integrates best.
- **Python engine**: the model on MLX in Python, in a worker process the app
  runs. Used only while no Swift version of that model matches it.

Once a model's Swift engine is as good as its Python engine, the Python engine
is removed. When the last one is gone, the app stops carrying Python.

## Decisions made (2026-12-06)

| Decision | Consequence |
|---|---|
| No phone listeners | No HTTP server, caption page, WebSockets or HTTPS certificates. No browser microphone: audio comes only from the Mac's own input devices. No remote control from another device |
| Listening may come back later | Through a dedicated app or a bare HTTP server for the output only. The design keeps one place where the finished output (captions + voice audio) passes, so a later server or app can tap it without touching the pipeline |
| MADLAD at full precision | bf16 weights, ~21 GB, the same as today. No int8/int4. Total model memory ≈ 27 GB, the same Macs as today |
| Python engine removed once Swift has the model | Each model sits behind one Swift interface, with interchangeable engines. Both engines exist side by side only during development, for comparing them. A release ships one engine per model |

## Starting engines

| Model | Swift on MLX today | Python on MLX today | Start with |
|---|---|---|---|
| GigaAM-v4 | Nothing (Swift code exists for v3 only) | `aystream/gigaam-mlx`, matches the original's output | **Python** |
| MADLAD-10B bf16 | `speech-swift`'s translator: right architecture, but its loader takes only int8/int4 weights, and 10B weights aren't published | Nothing ready: `mlx-examples/t5` would need adapting | **Swift**, if a small loader change gives bf16 that matches today's output. Otherwise Python |
| Qwen3-TTS | `speech-swift` and `mlx-audio-swift`, both ports of the Python one | `mlx-audio`, the engine in use now | **Python** |

## Where the logic lives

Engines do as little as possible: they run the model and nothing else.
Everything that isn't the model is written in Swift from the start. This
avoids writing it twice, once in a Python engine and again when that engine
moves to Swift.

| Part | Where |
|---|---|
| UI: operator window, audience window on a second display | Swift (SwiftUI) |
| Audio input and output, devices, catch-up speed | Swift (`AVAudioEngine`, Core Audio) |
| Captions: timing, finalizing, text cleaning, Bible verses | Swift |
| Translation: sentence handling, glossary placeholders, repetition guard | Swift |
| Voice: queue, backlog skipping, voice states, stall and ramble cut-offs, pace history, level and tone matching, voice library and cloning workflow | Swift |
| Settings, model versions, downloads and Update buttons | Swift |
| Running a model: audio → words with times, text → translation, text + voice → streamed audio | The engine (Swift or Python) |

The current Python app (`src/sts`) and its tests are the specification for
the Swift port. Where a part is tied closely to the model (for example how
`qwen3.py` builds the voice-cloning prompt, or the English-reference bridge
for Russian voices), the plan's first step decides which side of the line it
falls on.

## How the app talks to a Python engine

- One worker process per Python engine, started and supervised by the app,
  as sts already does today (`src/sts/worker.py`). Each process gets its own
  GPU queue. A crash restarts the worker; it doesn't take down the app.
- Messages over the worker's stdin/stdout: length-prefixed frames, a small
  JSON header plus raw float32 audio. The worker's stderr goes to the app's
  log.
- Messages: `load` (with download and loading progress), `transcribe`,
  `translate`, `synthesize` (audio streamed back in pieces), `cancel`.
- The bundled Python holds MLX and the model packages only: no PyTorch, no
  web server.

## The plan

### 1. Specification and references (about 1 week)

- Write down the three engine interfaces (recognize, translate, synthesize)
  and the worker message protocol.
- Decide which voice and translation logic is model-specific (it stays in the
  engine) and which isn't (it moves to Swift).
- Record a **reference set** from today's app on real sermon audio: captions
  with word times, translations, and voice output for a few voices. Every
  engine, Swift or Python, is measured against it, and so is every later
  switch of an engine from Python to Swift.

### 2. Engine spikes (2–3 weeks, the three in parallel)

- **Qwen3-TTS, Python:** a worker running today's synthesizer, and a Swift
  command-line client that plays its stream and cancels mid-sentence. Proves
  the protocol, streaming and cancelling.
- **GigaAM-v4, Python:** word times from the MLX port; compare v4 with
  today's v3 on the reference set. Check whether its preprocessing needs
  PyTorch; if it does, find an MLX replacement.
- **MADLAD-10B bf16:** convert the weights once. Try the Swift engine first
  (`speech-swift` with bf16 loading); fall back to Python if it can't match.
  Compare against today's PyTorch output on the reference set, and measure
  speed: a sentence should translate in about the same time as today
  (~1.2 s).

At the end: each model has a working engine, and the spikes confirm the time
estimates below or change them.

### 3. App core in Swift (3–4 weeks)

Audio input and output, the caption pipeline, translation handling, the voice
pipeline (all the Swift-side logic from the table above), settings and model
versions. It runs against the engines from step 2 and is tested against the
reference set and ports of today's tests.

### 4. UI (2–3 weeks)

- Operator window: caption panes with the paused overlays, the Caption /
  Translate / Voice switches, device pickers, the voice library, timers,
  verse banners, model updates.
- Audience window: full-screen captions on a second display.

### 5. Packaging (about 1 week)

`xcodebuild` for the app, the existing python-build-standalone step for the
Python engines (MLX only, much smaller without PyTorch), and signing and
notarizing as today.

### 6. Moving engines to Swift (ongoing, one model at a time)

A Python engine is replaced when a Swift engine for the same model:

1. gives the same output on the reference set (the same words for captions,
   the same translations, voice that sounds the same for the same voice and
   reference clip),
2. is at least as fast, and
3. has run the full pipeline for a real service without problems.

Then the Python engine is deleted. When none are left, the bundled Python and
the worker protocol go too.

Candidates, most likely first: Qwen3-TTS (two Swift ports exist), then
GigaAM-v4 (when a Swift port appears, or we write one from the v3 Swift code).

## Rough total

Steps 1–5: about 2–3 months. Step 6 follows as Swift versions become good
enough.

## Still open

- Minimum macOS version: 14 with MLX Swift alone, 15 if `speech-swift` is
  used.
- MADLAD's starting engine: decided by the bf16 spike in step 2.
- Where exactly the line falls for model-specific voice logic: step 1.
