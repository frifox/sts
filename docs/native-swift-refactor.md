# Research: Live Translate as a native macOS Swift app

Status: research only, nothing built. Written 2026-12-06. See also
[hybrid-swift-python.md](hybrid-swift-python.md): a Swift app with Python
model workers.

The goal: replace the Python backend and the HTTP caption page with one native
macOS app: Swift throughout, a native UI, and MLX for all three models.

- Speech recognition: **GigaAM-v4** (replacing v3).
- Translation: **MADLAD-400-10B-MT**.
- Voice: **Qwen3-TTS** (1.7B Base for cloning, CustomVoice for the presets).

Drama 3 and XTTS go away.

## Verdict

Feasible, and the models are the easy part. All three already run on MLX, and
two of them already have Swift implementations that cover what this app needs.
Most of the work is porting the app around the models: the caption pipeline,
the voice logic, audio I/O, and the operator UI.

The one decision that changes the design is what replaces the web page for
**listeners on phones and other screens**; see "The HTTP question" below.

## The three models in Swift

| Model | MLX weights | Swift code | Work needed |
|---|---|---|---|
| GigaAM-v4 (RNN-T, e2e) | `aystream/GigaAM-v4-e2e-rnnt-mlx`: a pure MLX port, MIT weights, same text as the PyTorch original, ~96x real time on an M2 Max | None for v4 yet. `kruatech/gigaam-v3-mlx` (MIT) is a native Swift runtime for **v3**. `spryka/gigaam-multilingual-v2-mlx-swift` shows the other route: graphs exported from Python, loaded in Swift with `importFunction` | **Medium.** Write the Zapformer encoder and RNN-T decoder in MLX Swift (~236M params: ConvNeXt front end, 3 stages, RoPE, RMSNorm, LSTM predictor), or export graphs. Needs per-token frame times for word timing |
| MADLAD-400-10B | None for 10B (3B only: `aufklarer/MADLAD400-3B-MT-MLX`) | `MADLADTranslation` in `soniqo/speech-swift` (Apache-2.0): T5 v1.1, reads `config.json`, takes any repo id | **Small.** 10B has the same architecture as 3B, but 32 heads instead of 16. Quantize the weights to the module's layout (group size 64): int8 ≈ 11 GB, int4 ≈ 6 GB, against ~21 GB bf16 today. Check translation quality and speed at int8 against today's bf16 |
| Qwen3-TTS 1.7B | `mlx-community/Qwen3-TTS-12Hz-1.7B-{Base,CustomVoice}-bf16`, the ones in use now | `Qwen3TTS` in `speech-swift` (ICL cloning, speaker encoder, `ReferenceAudioCache`) and in `Neywa-Labs/mlx-audio-swift` (MIT: cloning, CustomVoice, VoiceDesign, `generateStream` with 0.32 s chunks) | **Small to medium.** Pick one package. Check that it exposes what the app's voice logic needs: streaming pieces, sampling settings, a cached clone prompt |

Silero VAD, used today to cut speech segments for voice cloning, exists in both
packages.

### Which Swift packages

| Package | License | Has | Minimum macOS |
|---|---|---|---|
| `ml-explore/mlx-swift` | MIT | MLX itself | 14 |
| `soniqo/speech-swift` (1.3k★, active) | Apache-2.0 | Qwen3-TTS, MADLAD, Silero VAD, each its own SPM product | 15 (its CoreML pipelines use MLState) |
| `Neywa-Labs/mlx-audio-swift` (0.8k★) | MIT | Qwen3-TTS, Silero VAD; no MADLAD | 14 |

Recommendation: **`speech-swift`**, which covers TTS, translation and VAD in one
package with a single MLX Swift version. Two packages would each pin MLX Swift,
and their pins can conflict. GigaAM-v4 would be our own module.

`aystream/gigaam-mlx`, the Python MLX port of v4, has no clear license on
GitHub. Use it as a reference, or ask its author, before copying code.

## The HTTP question

Decided 2026-12-06: no phone listeners and no browser microphone; listening
may come back later as a dedicated app or a bare output-streaming server. See
the plan in [hybrid-swift-python.md](hybrid-swift-python.md).

Today the app serves its caption page over HTTP/HTTPS, and it does three jobs:

1. **Operator console:** toggles, devices, voices, timers, model updates. A
   native window replaces this cleanly.
2. **Audience display:** captions on a projector or TV. A native full-screen
   window on a second display replaces this, with no network needed.
3. **Remote listeners:** phones on the local network read captions and
   **hear the translated voice** (the page's audio stream), and a browser can
   be the microphone. **A native app with no server loses this.**

Options for job 3:

- **Drop it**, if nobody listens on phones.
- **Keep a minimal server inside the Swift app**: a read-only page that streams
  captions and voice over WebSocket (`Network.framework` or a small Swift
  server such as Hummingbird). The console stays native; only viewers use the
  web. This is the likely answer if phones matter.
- **A native iOS companion app** (Bonjour + `Network.framework`): more work,
  and it needs App Store distribution.

## What has to be ported

About 10,500 lines of Python plus a 2,800-line web page. With Drama 3, XTTS,
the benchmark, the CLI and the HTTP server gone, roughly 6,500 lines carry
over as logic.

| Area | Today (Python) | In Swift |
|---|---|---|
| Audio in/out | PortAudio via sounddevice, soxr resampling | `AVAudioEngine` (input tap, player node), `AVAudioConverter`, device choice and change notifications through Core Audio `AudioObject` listeners. Removes the PortAudio failure modes behind the -9986 errors and the crash fixed in 04e24dc1 |
| Catch-up speed-up | time-stretch in numpy | `AVAudioUnitTimePitch` |
| Captions | `transcript.py`: re-transcribes open audio, finalizes on end mark + unchanged / force / silence, joins lowercase continuations | Straight port. GigaAM-v4 also streams natively (160/320/640 ms), which could make the re-transcribe loop simpler. Worth testing separately |
| Text cleaning, glossary, Bible verse detection (with its data) | ~600 lines + data | Straight port (regexes become Swift `Regex`) |
| Voice pipeline | `qwen3.py` (956 lines): hold and release, stall and ramble checks, pace history, level and tone matching, English-reference bridge for Russian voices, voice library, cloning | Port on top of the Swift Qwen3-TTS. The checks need the streamed pieces as they're generated; the level and tone matching needs an FIR filter (`vDSP`) |
| Playback | queue, pauses, backlog skip, voice states, local plus browser stream | Native queue on `AVAudioPlayerNode`; the browser stream only if the viewer server stays |
| Stage isolation | separate processes for MPS stages | Not needed: MLX models share one process. Keep one serial queue per model and a GPU-scheduling lock |
| Model downloads, version pins, Update buttons | `huggingface_hub`, sts.db | `speech-swift`'s downloader or swift-transformers `Hub`; settings in `UserDefaults` or SQLite |
| Operator UI | `index.html` | SwiftUI: caption panes with paused overlays, toggles, device pickers, voice library, timers, verse banners |

## Gains and losses

Gains:
- A small app: about 50 MB plus models downloaded on first run, against
  ~500 MB today with its bundled Python.
- No Python runtime, PyTorch or `transformers` version conflicts (today's three
  virtual environments).
- Native audio devices: replugging, sleep and default-device changes handled by
  Core Audio's own notifications.
- Less memory: MADLAD at int8 is about half of today's bf16.
- Faster start: no Python, no process spawning.

Losses:
- **Linux and NVIDIA support.** The Python app also runs on Linux with CUDA.
  A Swift/MLX app is Apple Silicon only.
- **Drama 3 and XTTS**: dropped by choice.
- **Iteration speed**: model experiments are quicker in Python. Keep a small
  Python test bench for trying new models before porting them.

## Risks to check first

1. **GigaAM-v4 in Swift**: the only model without a Swift port. Prove it first,
   including word timing; captions are built from word times.
2. **MADLAD-10B quantized**: translation quality at int8 (and int4) against
   today's bf16 on real sermon text, and its decoding (greedy vs. what the
   Python side does).
3. **Qwen3-TTS parity**: same voice and pacing as the Python MLX build for the
   same reference clip; streaming pieces exposed early enough for the hold and
   stall logic.
4. **GPU sharing**: three models on one GPU from one process. Make sure
   recognition and translation never wait long behind voice generation.

## A possible plan

1. **Spikes (1–2 weeks):** GigaAM-v4 Swift transcription with word times;
   MADLAD-10B int8 conversion and a quality comparison; Qwen3-TTS streaming and
   cloning through `speech-swift`. Each is a command-line Swift tool.
2. **Engine (3–5 weeks):** audio I/O, captions, translation, voice pipeline,
   playback, ported with their existing tests as the spec.
3. **UI (2–3 weeks):** SwiftUI operator window and audience display, plus the
   viewer server if phones stay.
4. **Packaging (≤1 week):** reuse the signing and notarizing workflow; the
   build becomes `xcodebuild` (MLX Swift needs it to compile its Metal kernels).

Rough total: 2–3 months of focused work. The spikes in step 1 decide whether
that estimate holds.

## Decisions needed

- Phones and remote viewers: drop them, keep a viewer server, or build an iOS app?
- Is macOS 15 an acceptable minimum? (`speech-swift` requires it.)
- Is dropping Linux and NVIDIA support acceptable?
- MADLAD at int8 or int4, after the quality comparison?
