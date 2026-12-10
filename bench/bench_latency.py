"""How long after you stop talking does the reply start? Replays a recording as if it came from the mic, in real
time, through the whole pipeline (no audio devices), with the old fixed endpoint and with the current turn-taking.

Usage (from the folder root; run.sh starts the LLM server first): bash run.sh bench/bench_latency.py [RUNS]
"""
import sys, threading, time
from pathlib import Path

import numpy as np, soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import s2s
from s2s import BLOCK, MIC_SR, Player, S2S, converse, silero, smart_turn

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
bot, prob, complete = S2S(), silero(), smart_turn()
rng = np.random.default_rng(0)
room = lambda seconds: rng.normal(0, 0.001, int(seconds * MIC_SR)).astype(np.float32)


def at_16k(wav, sr):
    return resample_poly(wav, MIC_SR, sr).astype(np.float32)


def trim(x):
    """Cut the silence off both ends, so "stopped talking" is where the voice really ends."""
    voiced = np.flatnonzero(np.abs(x) > 0.02 * np.abs(x).max())
    return x[voiced[0]:voiced[-1] + 1]


def replay(mic, stopped, **policy):
    """One conversation over `mic`. Returns (seconds from `stopped` to the first reply sample, what was said)."""
    bot.history[1:] = []
    player, done = Player(bot.sample_rate), threading.Event()
    t0 = time.monotonic() + 0.1

    def card():  # drains the player in real time, like a sound card
        out, t = np.empty(player.sr // 100, np.float32), t0
        while not done.is_set():
            player.fill(out)
            t += 0.01
            time.sleep(max(0.0, t - time.monotonic()))

    def frames():
        for i in range(0, len(mic) - BLOCK + 1, BLOCK):
            time.sleep(max(0.0, t0 + (i + BLOCK) / MIC_SR - time.monotonic()))  # a block exists once it is recorded
            yield mic[i:i + BLOCK], prob(mic[i:i + BLOCK])

    threading.Thread(target=card, daemon=True).start()
    converse(bot, frames(), player, **policy)
    done.set()
    latency = player.t_first - (t0 + stopped / MIC_SR) if player.t_first else None
    return latency, [m["content"] for m in bot.history[1:]]


def report(label, mic, stopped, **policy):
    got = [replay(mic, stopped, **policy) for _ in range(RUNS)]
    times = sorted(t for t, _ in got if t is not None)
    print(f"{label:46s} median {np.median(times):.2f}s  (min {times[0]:.2f}, max {times[-1]:.2f}, {len(times)}/{RUNS} replied)")
    return got


question = trim(at_16k(*sf.read("samples/question.wav", dtype="float32")))
mic = np.concatenate([room(1), question, room(4)])
stopped = MIC_SR + len(question)
print(f"question: {len(question) / MIC_SR:.2f}s of speech; {RUNS} runs each\n")
report("old: fixed 0.7 s endpoint, then start", mic, stopped, soft=0.7, done=0, more=0)
first, s2s.FIRST_WORDS = s2s.FIRST_WORDS, 0
report("speculative start, whole first sentence", mic, stopped, complete=complete)
s2s.FIRST_WORDS = first
report("speculative start, first chunk may end at a comma", mic, stopped, complete=complete)

# A long pause in the middle of a thought: the answer must be to the whole question, not to its first half.
PAUSE = 1.2
say = lambda text: trim(at_16k(bot.tts.generate(text, voice="Grace"), bot.sample_rate))
a, b = say("What is the capital of France, and"), say("why is it famous?")
mic = np.concatenate([room(1), a, room(PAUSE), b, room(4)])
stopped = MIC_SR + len(a) + int(PAUSE * MIC_SR) + len(b)
print(f"\nwith a {PAUSE} s pause after \"...France, and\":")
for label, policy in (("old: fixed 0.7 s endpoint", dict(soft=0.7, done=0, more=0)), ("current", dict(complete=complete))):
    got = report(label, mic, stopped, **policy)
    print(f"  answered: {sorted({said[0] for _, said in got})}")
