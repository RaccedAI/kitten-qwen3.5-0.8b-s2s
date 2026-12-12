---
license: apache-2.0
language:
- en
pipeline_tag: audio-to-audio
tags:
- speech-to-speech
- voice-assistant
- cascaded
- automatic-speech-recognition
- text-to-speech
- llama.cpp
- on-device
---

<p align="center"><img src="https://huggingface.co/RaccedAI/kitten-qwen3.5-0.8b-s2s/resolve/main/logo.webp" alt="kitten-qwen, voice-to-voice LLM" width="300"></p>

# Kitten + Qwen3.5-0.8B speech-to-speech

A small voice assistant that runs entirely on a laptop: you talk (or type), it answers out loud.

**This is a pipeline of existing models, not one end-to-end speech model.** [Kitten ASR Small Enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) turns your speech into text, [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) (a Q4_K_M GGUF served by llama.cpp) writes a short reply, and [KittenTTS 2 nano](https://huggingface.co/KittenML/kitten-tts-2-nano) speaks it. [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) and Silero VAD decide when you have finished talking. All the weights are in this repository (about 2.2 GB), with the code that chains them.

*Unofficial community project. Not affiliated with or endorsed by KittenML, Alibaba/Qwen, bartowski or Daily.*

## Listen

A question, and the pipeline's spoken answer to it (both clips are synthetic; the question uses another KittenTTS voice):

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen3.5-0.8b-s2s/resolve/main/samples/question.wav" type="audio/wav"></audio>

> Hey, what should I pack for a day at the beach?

<audio controls><source src="https://huggingface.co/RaccedAI/kitten-qwen3.5-0.8b-s2s/resolve/main/samples/reply.wav" type="audio/wav"></audio>

> Get a quick change of clothes and a waterproof bag for your phone. Pack a reusable water bottle and snacks for a sunny day.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and llama.cpp's `llama-server`: `brew install llama.cpp` on a Mac, or a [CUDA build](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#cuda) on Linux with an NVIDIA GPU. Tested on an M1 Pro Mac, and on Linux with an NVIDIA V100 from recordings and typed text.

```sh
hf download RaccedAI/kitten-qwen3.5-0.8b-s2s --local-dir kitten-s2s
cd kitten-s2s
bash run.sh                                          # talk, or type a line; Ctrl-C quits
bash run.sh --headphones                             # same, and talking over the reply interrupts it
bash run.sh samples/question.wav reply.wav           # one turn from a recording, no mic needed
bash run.sh "What should I cook tonight?" reply.wav  # one turn from typed text
```

The first run creates `.venv` and installs the pinned packages; after that nothing is downloaded. On the first live run macOS asks for microphone access for your terminal app.

On Linux with an NVIDIA GPU the ASR also needs gcc: torch compiles a small helper with it on the first run. A V100, or another NVIDIA GPU older than Turing, needs one more step. The pinned torch 2.15 has no kernels for it (`CUDA error: no kernel image is available`), so after the first run replace it with 2.14.1, the newest torch that still has them:

```sh
uv pip install -p .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
```

From Python, in the same folder (the LLM server must be running; `run.sh` starts one, or set `S2S_LLM`):

```python
import numpy as np, soundfile as sf
from s2s import S2S

bot = S2S()
audio, sr = sf.read("samples/question.wav", dtype="float32")
chunks = [wav for sentence, wav in bot.reply((audio, sr))]  # or bot.reply("typed text")
sf.write("reply.wav", np.concatenate(chunks), bot.sample_rate)
```

## What is inside

| Job | Model | Where | Size | License |
|---|---|---|---|---|
| Hears | Kitten ASR Small Enhanced (780M parameters) | `models/kitten-asr-small-enhanced/` | 1.58 GB | Apache-2.0 |
| Thinks | Qwen3.5-0.8B, Q4_K_M GGUF by bartowski | `models/Qwen_Qwen3.5-0.8B-Q4_K_M.gguf` | 580 MB | Apache-2.0 |
| Speaks | KittenTTS 2 nano, English | `models/kitten-tts-2-nano/` | 29 MB | Apache-2.0 |
| Knows when you are done | Smart Turn v3.2 | `models/smart-turn-v3.2-cpu.onnx` | 8.7 MB | BSD-2-Clause |

Silero VAD comes with its pip package (MIT). `config.json` records the source repository and revision of every bundled file.

The "Use this model" buttons the Hub shows for llama.cpp, Ollama or LM Studio run only the text model in this repo, not the voice pipeline.

## How it stays responsive

- **It starts answering before it is sure you are done.** After 0.2 s of silence the speech is transcribed and the reply is prepared in the background. If you keep talking, that attempt is dropped; if you stay quiet, the reply is ready to play.
- **It judges whether you sound finished.** Smart Turn listens to how the turn ended: 0.8 s of silence ends a turn that sounds complete, 2 s one that does not, so a pause mid-thought is less likely to be cut off.
- **Speech starts with the first clause.** The first chunk sent to the voice may end at a comma, and later sentences are spoken as the LLM writes them, through one continuous audio stream.
- **You can interrupt it** with `--headphones`: half a second of your speech stops the reply, and the assistant remembers only the part you actually heard.
- **`--aec` (experimental)** does the same on speakers, using WebRTC echo cancellation so it does not hear itself. See the limitations.

## Measured

On an M1 Pro (32 GB), December 2026, replaying the sample question as if it came from the mic, seven runs per row (`bash run.sh bench/bench_latency.py 7`):

| From the end of your speech to the first reply audio | Median | Range |
|---|---|---|
| Fixed 0.7 s endpoint, then start working (the previous logic) | 1.72 s | 1.60–1.85 s |
| Head start after 0.2 s, whole first sentence | 1.28 s | 1.10–1.41 s |
| Head start, first chunk may end at a comma (the default) | 1.18 s | 1.04–1.36 s |

With a 1.2 s pause in the middle of a question, the fixed endpoint answered only the first half, and in most runs it started speaking before the speaker had finished (median 0.56 s early). The current logic waited and answered the whole question, 2.0 s after it ended: Smart Turn judged that clip unfinished, so it waited the full 2 s.

Stage by stage: the ASR takes about 0.65 s for the 3.7 s sample clip (Apple GPU, half precision), the LLM writes about 120 tokens a second, the voice needs 0.15 s for a six-word opening and 0.35 s for a 25-word sentence, and Smart Turn takes 17 ms.

On a rented NVIDIA V100 (16 GB, Linux), the same benchmark gave a median of 2.55 s (2.36–2.78 s) with the default logic, and the paused question was again answered whole, 2.75 s after it ended. The GPU is not what sets the pace there. The LLM writes about 220 tokens a second, but that server's CPU (a 2014 Xeon E5-2699 v3, capped at 11.5 cores) slows everything that runs on it: the voice needs 0.74 s for a six-word opening, Smart Turn 0.2 s, and the ASR 1.3 s for the sample clip (in single precision; most of that time goes to Python launching GPU work).

Two other models were measured but are not included. `KittenML/kitten-asr-tiny` is faster (0.48 s on the same kind of clip) but its authors have not declared a license for the weights. `KittenML/kitten-tts-2` (1.7B) is a much larger voice model; it ran at only 2× real time here and has a restrictive license.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `S2S_VOICE` | `Eleanor` | one of the nano voices: Eleanor, Martha, Serena, Iris, Grace, Edith, Otis, Vincent, Max, Danny |
| `S2S_LLM` | `http://127.0.0.1:8091/v1/chat/completions` | any OpenAI-compatible chat endpoint |
| `S2S_MODEL` | `qwen3.5:0.8b` | model name sent to that endpoint (llama-server ignores it) |
| `S2S_ASR`, `S2S_TTS` | the bundled folders | another model folder or Hugging Face repo id |
| `S2S_ASR_URL` | unset: the ASR runs in torch | chat-completions URL of a llama-server holding the ASR as GGUF, which then transcribes instead (`run.sh` sets this when given the two files below) |
| `MODEL` (for `run.sh`) | the bundled GGUF | another GGUF for llama-server |
| `ASR_MODEL`, `ASR_MMPROJ` (for `run.sh`) | unset | optional: the ASR as two GGUF files, language model and audio projector (not included; the top of `run.sh` says how to convert them). `run.sh` then serves the ASR from llama.cpp as well, in about half the ASR time on an M1 Pro |

The turn-taking knobs are constants at the top of `s2s.py`. Raise `DONE_S` if it answers too eagerly; lower `MORE_S` if it waits too long after you finish; raise `VAD_ON` in a noisy room; set `FIRST_WORDS = 0` if the comma break sounds choppy.

The LLM stage should work with Ollama (`S2S_LLM=http://localhost:11434/v1/chat/completions`) or LM Studio, since the request is a plain chat completion. That has not been tested; only llama-server has.

## Limitations

- **English only.** The bundled voice files are English, and the ASR is told to expect English.
- **A 0.8B LLM often gets facts wrong.** Treat it as a demo of the loop, not a source of answers.
- **Barge-in needs headphones.** Without them the assistant does not listen while it speaks.
- **`--aec` is experimental.** It plays at 16 kHz, needs 0.8 s of your speech to interrupt, and only works if your voice reaches the mic louder than the speakers do.
- `transformers` must stay below 5: Kitten-ASR in kittenml 0.9.9 crashes on 5.x.

## Checks

```sh
.venv/bin/python test_s2s.py           # turn-taking, playback and history logic; no mic, about 15 s
bash run.sh bench/bench_latency.py     # the latency table above
.venv/bin/python bench/bench_asr.py models/kitten-asr-small-enhanced mps
```

## Licenses and credits

The code, this card and the samples are Apache-2.0. The bundled models are redistributed unmodified under their own licenses, listed above and in `NOTICE`:

- [KittenML/kitten-asr-small-enhanced](https://huggingface.co/KittenML/kitten-asr-small-enhanced) and [KittenML/kitten-tts-2-nano](https://huggingface.co/KittenML/kitten-tts-2-nano) by KittenML, Apache-2.0
- [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) by the Qwen team, in [bartowski's GGUF quantization](https://huggingface.co/bartowski/Qwen_Qwen3.5-0.8B-GGUF), Apache-2.0
- [pipecat-ai/smart-turn-v3](https://huggingface.co/pipecat-ai/smart-turn-v3) by Daily, BSD-2-Clause

The turn-taking ideas come from [huggingface/speech-to-speech](https://github.com/huggingface/speech-to-speech), LiveKit Agents, Pipecat and Kyutai's Unmute.
