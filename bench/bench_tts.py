"""Time KittenTTS variants on a typical short assistant reply. Usage (from the folder root): .venv/bin/python bench/bench_tts.py REPO [backend] [voice]"""
import sys, time
from kittenml import KittenTTS

TEXT = "Sure. Paris is the capital of France, and it has been for over a thousand years. Anything else you'd like to know?"
repo = sys.argv[1]
backend = (sys.argv[2] if len(sys.argv) > 2 else None) or None

t = time.perf_counter()
m = KittenTTS(repo, backend=backend) if backend else KittenTTS(repo)
load = time.perf_counter() - t
voices = list(m.available_voices)
voice = sys.argv[3] if len(sys.argv) > 3 else voices[0]
print(f"{repo} backend={backend} load={load:.1f}s sr={m.sample_rate} voices={len(voices)} e.g. {voices[:6]}")

m.generate("Warm up.", voice=voice)  # first call compiles/allocates
runs = []
for _ in range(3):
    t = time.perf_counter()
    audio = m.generate(TEXT, voice=voice)
    runs.append((time.perf_counter() - t, len(audio) / m.sample_rate))
for gen, dur in runs:
    print(f"  gen={gen:.2f}s audio={dur:.2f}s RTF={gen/dur:.3f}")
import soundfile as sf
sf.write(f"samples/bench_{repo.split('/')[-1]}_{backend or 'default'}.wav", audio, m.sample_rate)
