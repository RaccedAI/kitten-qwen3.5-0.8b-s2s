"""Time Kitten-ASR on the sample clips. Usage (from the folder root): .venv/bin/python bench/bench_asr.py MODEL DEVICE [int8|int4]

MODEL is a folder (models/kitten-asr-small-enhanced) or a Hugging Face repo id; DEVICE is mps, cuda or cpu.
"""
import sys, time
import soundfile as sf
from kittenml.kittenasr import KittenASR

repo, device = sys.argv[1], sys.argv[2]
quant = sys.argv[3] if len(sys.argv) > 3 else None

t = time.perf_counter()
asr = KittenASR(repo, device=device, quantization=quant)
print(f"{repo} device={device} quant={quant} load={time.perf_counter() - t:.1f}s")

clips = ["samples/question.wav", "samples/reply.wav"]
wav = lambda f: sf.read(f, dtype="float32")
asr.transcribe(wav(clips[0]))  # warm-up
for f in clips:
    a, sr = wav(f)
    t = time.perf_counter()
    text = asr.transcribe((a, sr))
    print(f"  {len(a) / sr:4.1f}s clip -> {time.perf_counter() - t:.2f}s  {text!r}")
