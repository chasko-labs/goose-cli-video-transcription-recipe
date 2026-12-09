# video transcription pipeline (goose-cli + rocm)

Contributor rules and the command list: [CONTRIBUTING.md](CONTRIBUTING.md).

5-stage video transcription pipeline with observability, resume, batch mode, and firecracker microvm dispatch. runs on amd gpu via rocm docker, triggered from mac mini over ssh.

refactored from [kiro-cli-custom-agent-screenpal-video-transcription](https://github.com/chasko-labs/kiro-cli-custom-agent-screenpal-video-transcription)

## architecture

```
mac mini (trigger) -> ssh -> rocm-aibox (processing)

stage 0: media-extract    fc-pool microvm (yt-dlp + ffmpeg) | fallback: whisper container
stage 1: whisper           gpu — audio transcription (large-v3-turbo via serve endpoint, 15x realtime)
stage 2: vision            gpu — instella-vl-1b frame analysis        } stages 1+2 run in parallel
stage 3: merge             correlate audio segments + visual frames by timestamp
stage 4: narrative         ollama llama3.1:8b weaves transcript + visuals into prose
```

## infrastructure

| component  | location                  | purpose                                                  |
| ---------- | ------------------------- | -------------------------------------------------------- |
| rocm-aibox | 192.168.4.53              | gpu processing, docker, ollama, fc-pool                  |
| fc-pool    | :8150                     | firecracker microvm bridge for cpu-only media extraction |
| jaeger     | :4318 (otlp), :16686 (ui) | distributed tracing — one trace per pipeline run         |
| ollama     | :11434                    | narrative generation (llama3.1:8b)                       |

## goose-session wiring

the sprint-1 recipes (`video-transcription-local.yaml`, `goose-cli-tutor.yaml`, `tidy.yaml`) run inside the dockerized gander goose-cli runtime. the container mounts this repo and `~/video-transcripts/` at `/home/goose/...` so `$HOME/code/projects/...` script paths and `~/video-transcripts/` data paths resolve unchanged.

bind mounts live in `~/code/heraldstack/gander-goose-cli/docker-compose.yml` under the `goose` service volumes block. future cross-repo recipes follow the two rules documented in `~/code/heraldstack/gander-goose-cli/KNOWLEDGE.md` ("Cross-Repo Recipes (Mount Pattern)"): (a) script repos mount at `/home/goose/code/.../`, (b) data dirs mount at `/home/goose/<dir>/`.

to open a goose-session scoped to this data dir: `cd ~/video-transcripts && goose-session`. recipes resolve via the `.goose/recipes/` symlink; hints load from `.goosehints`.

## usage

```bash
# single video
ssh rocm-aibox "bash ~/code/projects/goose-cli-video-transcription-recipe/scripts/transcribe-headless.sh <url> [model]"

# with flags
--force          re-run all stages (ignore existing outputs)
--dry-run        print plan without executing
--audio-only     skip vision, use audio-only download path (auto-inferred if omitted)

# batch mode
--batch <file>   process urls from file (one per line, # comments ok)
--parallel <N>   concurrent pipelines in batch mode (default: 1)

# env overrides
TIMEOUT_STAGE2=3600  extend vision timeout for long videos
FC_POOL_URL=...      custom fc-pool endpoint
NARRATIVE_MODEL=...  ollama model override (default: llama3.1:8b)
```

## observability

- **status.json** — written at each stage boundary, pollable via `ssh rocm-aibox "cat ~/video-transcripts/<slug>/status.json"`
- **jaeger tracing** — otlp http json via scripts/trace.py, viewable at http://rocm-aibox.local:16686
- **per-stage timing** — wall-clock seconds printed after each stage completes
- **resume** — stages skip automatically when output files exist

## output structure

```
~/video-transcripts/
  <slug>/
    videos/          downloaded mp4
    audio/           extracted wav (16khz mono pcm)
    frames/          scene-detected or interval png frames
    transcripts/
      metadata.json                   yt-dlp metadata
      <base>.json                     whisper segments
      <base>-frame-analysis.json      vision descriptions (stub if audio-only)
      <base>-tightened.json           filler-removed transcript
      <base>-combined.json            correlated audio + visual
      <base>-combined.md              human-readable merged doc
    status.json                       pipeline state
  narratives/
    <title-slug>.md                   llm-generated narrative
```

## scripts

| file                           | purpose                                                                  |
| ------------------------------ | ------------------------------------------------------------------------ |
| scripts/transcribe-headless.sh | main orchestrator — arg parsing, stage dispatch, timing, tracing, resume |
| scripts/batch.sh               | batch mode orchestration (sourced by main script)                        |
| scripts/trace.py               | otlp http json span sender for jaeger (stdlib only)                      |
| scripts/tighten.py             | filler removal (regex) + narrative prose tightening (ollama)             |
| scripts/merge-outputs.py       | stage 3 — correlate whisper segments + vision frames by timestamp        |
| scripts/generate-narrative.py  | stage 4 — build llm prompt, call ollama, write narrative md              |

## docker images

| image                                        | gpu  | purpose                          |
| -------------------------------------------- | ---- | -------------------------------- |
| goose-cli-video-transcription-recipe-whisper | rocm | openai-whisper + yt-dlp + ffmpeg |
| goose-cli-video-transcription-recipe-vision  | rocm | transformers + instella-vl-1b    |

built automatically on first run if missing

## tightener

two-pass filler removal runs automatically on every pipeline execution:

- **pass 1 (regex, instant)**: strips filler words (um, uh, you know, I mean, repeated words) from whisper transcript, writes `<base>-tightened.json`. merge prefers this over raw transcript
- **pass 2 (ollama, ~5-10s)**: sends narrative through llm to remove formulaic transitions and padding. tightens in place

## audio-only mode

for podcasts and direct audio urls:

- `--audio-only` flag explicitly skips vision
- auto-inferred from: url pattern (.mp3, .wav, podcast), yt-dlp vcodec=none, podcast tags in metadata, zero frames after extraction
- dedicated audio-only stage 0: yt-dlp download + ffmpeg wav conversion (bypasses container transcribe.sh which expects video)
- creates stub frame-analysis.json so merge proceeds with 0 frames
- tested with aws podcast rss feed, omny podcast episodes

## known gaps

see [docs/pipeline-gaps-2026-07-12.md](docs/pipeline-gaps-2026-07-12.md) for detailed analysis from a real 64-min podcast transcription. key issues:

- **no speaker diarization** — whisper transcribes words but not who said them. multi-speaker content requires manual attribution.
- **serve-first routing missing** — the docker fallback path is slower (medium model, ~realtime) and has permission issues. whisper-serve (large-v3-turbo, 15x realtime) should be checked first.
- **timeout doesn't scale with duration** — 900s default times out on anything over ~40 minutes.
- **vision overkill for podcasts** — 373 frames × 19s = 2 hours of GPU time that produces "person talking" 373 times. needs content-type detection to skip.
- **name accuracy** — whisper phonetically mangles proper nouns. no automated verification step exists.

## roadmap

1. serve-first routing (check :8108 before docker fallback)
2. speaker diarization stage (pyannote.audio or whisperX)
3. podcast/content-type detection (skip vision for talking-heads)
4. duration-scaled timeouts
5. named-entity verification pass
6. user-match permissions in docker stages
7. rss feed ingestion (parse feed, batch episodes)

## narrative

published transcripts live in [`narrative/`](narrative/). first entry:

- [Yells at Cloud Ep. 01 — Generally Available](narrative/2026-07-12-yells-at-cloud-ep1-generally-available.md) (64-min podcast, 5 speakers, transcribed in 4m14s)

## setup

see [docs/setup-guide.md](docs/setup-guide.md) — step-by-step build order from single-stage whisper test to full pipeline with fc-pool. each step is independently testable. includes known constraints, design decisions, and gpu memory considerations

## whisper model

see [docs/whisper-model.md](docs/whisper-model.md) — model selection (large-v3-turbo primary, medium fallback), serve endpoint API, performance benchmarks (4m14s for 64-min video = 15x realtime), VRAM budget, and fallback behavior

## lineage

originally [kiro-cli-custom-agent-screenpal-video-transcription](https://github.com/chasko-labs/kiro-cli-custom-agent-screenpal-video-transcription). migrated to goose-cli recipes for headless ssh dispatch and recipe-based orchestration. original kiro-cli code preserved in `reference/kiro-original/`
