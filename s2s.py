"""Local speech-to-speech: mic or text -> Kitten-ASR -> Qwen3.5-0.8B (llama-server) -> KittenTTS -> speakers.

  bash run.sh                      talk through the system mic (Ctrl-C quits); typed lines are answered too
  bash run.sh --headphones         same, and talking over the reply interrupts it (headphones: it must not hear itself)
  bash run.sh --aec                the same on speakers, with echo cancellation (experimental)
  bash run.sh IN.wav OUT.wav       one turn from a recording, with timings
  bash run.sh "question" OUT.wav   one turn from typed text
Env: S2S_VOICE, S2S_ASR and S2S_TTS (a model folder or Hugging Face repo id), S2S_LLM (chat-completions URL), S2S_MODEL
     and S2S_ASR_URL (chat-completions URL of a llama-server holding the ASR as GGUF: it transcribes instead of torch)
"""
import base64, collections, io, itertools, json, math, os, queue, re, sys, threading, time
from pathlib import Path

import httpx, numpy as np, soundfile as sf

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text())
ASR = os.environ.get("S2S_ASR") or str(ROOT / CFG["asr"]["path"])
ASR_URL = os.environ.get("S2S_ASR_URL")  # set: that server transcribes and the torch ASR is not loaded
TTS = os.environ.get("S2S_TTS") or str(ROOT / CFG["tts"]["path"])
VOICE = os.environ.get("S2S_VOICE") or CFG["tts"]["voice"]
LLM = os.environ.get("S2S_LLM", "http://127.0.0.1:8091/v1/chat/completions")
MODEL = os.environ.get("S2S_MODEL", "qwen3.5:0.8b")  # llama-server ignores the name; Ollama and LM Studio need one
LANGUAGE = "English"  # the bundled voice is English; telling the ASR saves it a guess
SYSTEM = ("You are a voice assistant. You hear the user through speech recognition, so their words may contain small "
          "mistakes, and your reply is read aloud. Answer in two or three short spoken sentences. "
          "No lists, no markdown, no emoji.")
KEEP = 12        # past messages sent along with each turn
FIRST_WORDS = 4  # the reply's first chunk may end at a comma after this many words, so audio starts sooner; 0 = never
PAUSE_S = 0.15   # silence after each spoken sentence (a third of it after a comma)

# Turn-taking knobs. Raise SOFT_S / DONE_S if it answers too eagerly, VAD_ON in a noisy room.
MIC_SR = 16000
BLOCK = 512                  # 32 ms: the only block size Silero VAD takes at 16 kHz
VAD_ON, VAD_OFF = 0.5, 0.35  # speech starts above ON and lasts until it drops below OFF (Silero's defaults)
MIN_SPEECH_S = 0.25          # shorter bursts (clicks, coughs) are not a turn
PRE_S = 0.3                  # audio kept from just before speech was detected
SOFT_S = 0.2                 # this much quiet and the reply is started in the background, on the bet that you are done
DONE_S, MORE_S = 0.8, 2.0    # quiet that ends your turn when you sound finished / unfinished
BARGE_S = 0.5                # this much speech over the reply interrupts it (--headphones)...
AEC_BARGE_S = 0.8            # ...more with --aec: leftover echo comes in shorter bursts than a real interruption...
GUARD_S = 0.3                # ...and never while the reply is only just starting
TAIL_S = 0.3                 # the room still echoes the reply for this long after it ends


def llm_tokens(messages, max_tokens=200):
    body = {"model": MODEL, "messages": messages, "stream": True, "temperature": 0.7, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},  # no thinking: llama.cpp's switch...
            "reasoning_effort": "none"}                          # ...and the one Ollama and others read
    with httpx.stream("POST", LLM, json=body, timeout=60) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                for choice in json.loads(line[6:]).get("choices") or []:
                    if tok := choice["delta"].get("content"):
                        yield tok


def sentences(tokens):
    """Yield each sentence as soon as the LLM finishes it, so speech starts before the reply is done.

    The very first chunk may also end at a comma: a short opening clause gets audio out sooner.
    """
    buf, first = "", True
    for tok in tokens:
        buf += tok
        while True:
            cut = next((m.end() for m in re.finditer(r"([.!?,;:])\s+", buf) if m[1] in ".!?"
                        or first and FIRST_WORDS and len(buf[:m.start()].split()) >= FIRST_WORDS), None)
            if cut is None:
                break
            if re.search(r"\w", buf[:cut]):  # a stray "." is not something to say
                yield buf[:cut].strip()
                first = False
            buf = buf[cut:]
    if re.search(r"\w", buf):
        yield buf.strip()


def turns(frames, complete=lambda audio: True, barge=0.0, soft=SOFT_S, done=DONE_S, more=MORE_S):
    """Turn-taking over (block, speech_probability, bot_is_speaking) frames. Yields
      ("soft", audio)   the user paused: start answering this audio in the background
      ("cancel", None)  ...but they kept talking: drop that attempt
      ("commit", None)  ...and they stayed quiet: let the answer play
      ("barge", None)   they talked over the bot for `barge` seconds: stop it (0: the bot cannot be interrupted)
    `complete(audio)` says whether the turn sounds finished, which picks the wait: `done` or `more` seconds of quiet.
    """
    n = lambda seconds: round(seconds * MIC_SR / BLOCK)
    pre = collections.deque(maxlen=n(PRE_S))
    buf = grace = None  # buf: the turn's blocks so far; grace: quiet blocks that end it, set once it has paused
    loud = quiet = bot = 0
    over = False        # the turn began while the bot was speaking
    for x, p, speaking in frames:
        bot = bot + 1 if speaking else 0
        if buf is None:  # idle: wait for speech
            pre.append(x)
            if p >= VAD_ON and (not speaking or barge and bot > n(GUARD_S)):
                buf, grace, loud, quiet, over = list(pre), None, 1, 0, speaking
            continue
        buf.append(x)
        over = over and speaking
        if grace is None:  # speech: wait for a pause
            loud, quiet = (loud + 1, 0) if p >= VAD_OFF else (loud, quiet + 1)
            if over and loud >= n(barge):
                yield "barge", None
                over = False
            if quiet < max(1, n(soft)):
                continue
            if over or loud < n(MIN_SPEECH_S):  # an "mm-hm" over the bot, or a click: not a turn
                buf = None
                pre.clear()
                continue
            audio = np.concatenate(buf)
            yield "soft", audio
            grace = n(done if complete(audio) else more)
        elif p >= VAD_ON:  # paused, but they kept talking
            yield "cancel", None
            grace, quiet, loud = None, 0, loud + 1
            continue
        else:
            quiet += 1
        if quiet >= grace:  # quiet for long enough: the turn is over
            yield "commit", None
            buf = None
            pre.clear()


def resample(wav, sr, to):
    """float32 audio at `sr` Hz -> at `to` Hz."""
    if sr == to:
        return wav
    from scipy.signal import resample_poly
    g = math.gcd(sr, to)
    return resample_poly(wav, to // g, sr // g).astype(np.float32)


def silero():
    """speech(block) -> the probability that a BLOCK-sample block of 16 kHz audio contains speech (Silero VAD).
    speech.reset() forgets the audio heard so far, before a new recording."""
    import torch
    threads = torch.get_num_threads()
    from silero_vad import load_silero_vad  # importing it sets torch to one thread, which would slow the ASR: undo
    torch.set_num_threads(threads)
    model = load_silero_vad(onnx=True)
    speech = lambda block: model(torch.from_numpy(np.ascontiguousarray(block)), MIC_SR).item()
    speech.reset = model.reset_states
    return speech


def smart_turn():
    """complete(audio) -> whether a 16 kHz turn sounds finished, judged on its last 8 s by Smart Turn v3.2."""
    import onnxruntime as ort
    from transformers import WhisperFeatureExtractor
    features = WhisperFeatureExtractor(chunk_length=8)
    session = ort.InferenceSession(str(ROOT / CFG["turn"]["path"]), providers=["CPUExecutionProvider"])
    window = 8 * MIC_SR

    def complete(audio):
        audio = np.pad(audio[-window:], (max(0, window - len(audio)), 0))  # the model wants the silence in front
        x = features(audio, sampling_rate=MIC_SR, return_tensors="np", padding="max_length", max_length=window,
                     truncation=True, do_normalize=True).input_features.astype(np.float32)
        return float(session.run(None, {"input_features": x})[0].ravel()[0]) > 0.5
    return complete


class Player:
    """One continuous output stream. Every reply attempt has a number; only the committed one is heard.

    Audio can be queued for an attempt before anyone knows whether the user has finished: it is held until
    commit(), dropped once a newer attempt exists, and cut off by flush().
    """

    def __init__(self, sr):
        self.sr, self.lock, self.q = sr, threading.Lock(), collections.deque()
        self.gen = 0            # the newest attempt; older ones are stale
        self.gate = None        # the attempt allowed to play
        self.committed = set()
        self.pending = set()    # attempts handed to the worker that it has not finished
        self.heard = {}         # attempt -> its sentences that reached the speakers, for said()
        self.lines = []         # (attempt, text) lines to print once the attempt is committed
        self.t_first = None     # when the committed attempt's first sample went out
        self.t_last = 0.0       # when the latest sample went out
        self.tail = np.zeros(0, np.float32)  # the fade-out of a sentence flush() cut short, still to play

    def push(self, gen, text, wav):
        with self.lock:
            self.q.append([gen, text, wav, 0])

    def say(self, gen, line):
        """Print a line belonging to an attempt: now if it is committed, otherwise when it is."""
        with self.lock:
            held = gen not in self.committed
            if held:
                self.lines.append((gen, line))
        if not held:
            print(line)

    def commit(self, gen):
        with self.lock:
            if gen in self.committed:
                return
            self.gate, self.t_first = gen, None
            self.committed.add(gen)
            lines, self.lines = [line for g, line in self.lines if g == gen], []
        for line in lines:
            print(line)

    def flush(self):
        with self.lock:
            if self.q and self.q[0][0] == self.gate and self.q[0][3]:  # mid-sentence: a hard stop clicks, fade it out
                _, _, wav, pos = self.q[0]
                tail = wav[pos:pos + self.sr // 100]                  # 10 ms
                self.tail = tail * np.linspace(1, 0, len(tail), dtype=np.float32)
            self.q.clear()
            self.gate = None

    def fill(self, out):
        """The audio callback: write the next len(out) samples, silence where nothing may play."""
        out[:] = 0
        with self.lock:
            i = j = min(len(out), len(self.tail))  # what is left of a fade-out goes first
            out[:i], self.tail = self.tail[:i], self.tail[i:]
            while i < len(out) and self.q:
                item = self.q[0]
                gen, _, wav, pos = item
                if gen != self.gate:
                    if gen >= self.gen:
                        break            # the newest attempt, not committed yet: hold it
                    self.q.popleft()     # stale
                    continue
                if pos == 0:
                    self.heard.setdefault(gen, []).append(item)
                k = min(len(out) - i, len(wav) - pos)
                out[i:i + k] = wav[pos:pos + k]
                item[3], i = pos + k, i + k
                if item[3] == len(wav):
                    self.q.popleft()
            if i:
                self.t_last = time.monotonic()
            if i > j:  # a fade-out belongs to the attempt that was cut, not to the one now committed
                self.t_first = self.t_first or self.t_last

    def speaking(self):
        """True while the committed reply is being generated or played, and for TAIL_S after its last sample."""
        with self.lock:
            busy = self.gate is not None and (self.gate in self.pending or any(i[0] == self.gate for i in self.q))
        return busy or time.monotonic() - self.t_last < TAIL_S

    def said(self, gen):
        """What was actually played of attempt `gen`.

        ponytail: the TTS gives no word timings, so an interrupted sentence is cut in proportion to its audio.
        """
        with self.lock:
            words = []
            for _, text, wav, pos in self.heard.pop(gen, []):
                w = text.split()
                k = len(w) if pos >= len(wav) else round(len(w) * pos / len(wav))
                words += w[:k] + ["—"] * (0 < k < len(w))
        return " ".join(words)


class S2S:
    """The three models and the conversation so far.

        bot = S2S()                                  # needs the LLM server (run.sh starts one)
        for sentence, wav in bot.reply("Hello!"):    # or bot.reply((waveform, sample_rate))
            ...                                      # wav: float32 at bot.sample_rate
    """

    def __init__(self, voice=VOICE, device=None):
        import torch
        from kittenml import KittenTTS
        from kittenml.kittenasr import KittenASR  # needs transformers<5 (kittenml 0.9.9 breaks on 5.x)
        device = device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        # Same transcripts in every precision. Half on the Apple GPU: about 20% faster. kittenml's CUDA default,
        # bfloat16, is only emulated before Ampere: a V100 transcribes twice as fast in float32.
        old_gpu = device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.float16 if device == "mps" else torch.float32 if old_gpu else None
        self.asr = None if ASR_URL else KittenASR(ASR, device=device, dtype=dtype)
        self.tts, self.voice = KittenTTS(TTS), voice
        self.sample_rate = self.tts.sample_rate
        self.speech = silero()  # for hear(): the ASR makes up words for audio with no speech in it
        self.history = [{"role": "system", "content": SYSTEM}]
        # The first call of each model pays one-time setup (seconds for the TTS): pay it now, not mid-turn.
        self.tts.generate("Ready.", voice=voice)
        try:
            self.transcribe(np.zeros(MIC_SR, np.float32))
        except httpx.ConnectError:
            raise SystemExit(f"No ASR server at {ASR_URL}: run.sh starts one from ASR_MODEL and ASR_MMPROJ.") from None
        try:
            for _ in llm_tokens(self.history + [{"role": "user", "content": "Hi"}], max_tokens=1):
                pass  # the server now has the system prompt cached
        except httpx.ConnectError:
            raise SystemExit(f"No LLM server at {LLM}: `bash run.sh` starts one, or point S2S_LLM at yours.") from None

    def hear(self, audio, sr=MIC_SR):
        """Speech (a float32 waveform) -> text; "" when Silero VAD hears no speech in it (the ASR would invent some)."""
        x = resample(audio.mean(1) if audio.ndim > 1 else audio, sr, MIC_SR)
        self.speech.reset()
        voiced = any(self.speech(x[i:i + BLOCK]) >= VAD_ON for i in range(0, len(x) - BLOCK + 1, BLOCK))
        return self.transcribe(audio, sr) if voiced else ""

    def transcribe(self, audio, sr=MIC_SR):
        """Any audio -> text, even silence."""
        if not ASR_URL:
            return self.asr.transcribe((audio, sr), language=LANGUAGE).strip()
        # The server is sent the prompt kittenml builds (system turn, audio, the language prefilled) and its answer
        # gets kittenml's own clean-up, so both routes give the same text.
        # ponytail: the enriched checkpoint only; a plain Kitten-ASR GGUF wants an empty system turn and no plain_text.
        from kittenml.kittenasr import plain_text, reference_context
        from kittenml.kittenasr.audio import parse_asr_output
        wav = io.BytesIO()
        sf.write(wav, audio, sr, format="WAV", subtype="PCM_16")
        messages = [{"role": "system", "content": reference_context()},
                    {"role": "user", "content": [{"type": "input_audio", "input_audio": {
                        "data": base64.b64encode(wav.getvalue()).decode(), "format": "wav"}}]},
                    {"role": "assistant", "content": f"language {LANGUAGE}<asr_text>"}]
        r = httpx.post(ASR_URL, json={"messages": messages, "temperature": 0, "max_tokens": 448}, timeout=60)
        r.raise_for_status()
        return plain_text(parse_asr_output(r.json()["choices"][0]["message"]["content"], LANGUAGE)[1])

    def reply(self, x, stop=lambda: False):
        """Answer `x`: text, or speech as (waveform, sample_rate). Yields (sentence, wav) as each one is ready.

        Both sides of the exchange go into self.history. `stop` is polled so a caller can abandon the reply.
        """
        heard = x if isinstance(x, str) else self.hear(*x)
        if not heard or stop():
            return
        del self.history[1:-KEEP]
        self.history += [{"role": "user", "content": heard}, (bot := {"role": "assistant", "content": ""})]
        for s in sentences(itertools.takewhile(lambda _: not stop(), llm_tokens(self.history[:-1]))):
            if stop():
                return
            wav = self.tts.generate(s, voice=self.voice)
            if stop():
                return
            bot["content"] = f"{bot['content']} {s}".strip()
            pause = PAUSE_S if s[-1] in ".!?" else PAUSE_S / 3
            yield s, np.concatenate([wav, np.zeros(int(pause * self.sample_rate), np.float32)])


def converse(bot, frames, player, complete=lambda audio: True, barge=0.0, typed=None, **policy):
    """Hold a conversation over (block, speech_probability) frames until they end. Opens no audio devices.

    One worker thread does all the hearing, thinking and speaking, one attempt at a time. An attempt that is
    overtaken (player.gen moved on) stops at its next checkpoint; the ASR itself cannot be interrupted.
    """
    jobs = queue.Queue()

    def work():
        prev = before = None  # the last attempt, and the history as it was before it
        while (job := jobs.get()) is not None:
            gen, x = job
            if prev is not None:  # settle the last attempt before starting another
                if prev not in player.committed:
                    bot.history[:] = before  # nobody heard it: forget it
                elif bot.history[-1] is not before[-1]:  # it did add a reply (it adds nothing if it heard nothing)
                    bot.history[-1]["content"] = player.said(prev)  # remember only what was played
                    if not bot.history[-1]["content"]:
                        bot.history.pop()
                prev = None
            if gen == player.gen:  # otherwise the user kept talking: already stale
                prev, before = gen, list(bot.history)
                try:
                    t = time.perf_counter()
                    heard = x if isinstance(x, str) else bot.hear(x)
                    if not isinstance(x, str):
                        player.say(gen, f"you: {heard}  [ASR {time.perf_counter() - t:.2f}s]")
                    for s, wav in bot.reply(heard, stop=lambda: gen != player.gen):
                        player.say(gen, f"bot: {s}")
                        player.push(gen, s, resample(wav, bot.sample_rate, player.sr))
                except Exception as e:  # one failed turn must not end the conversation
                    print(f"[turn failed: {e!r}]")
            player.pending.discard(gen)

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    t_end = None  # when the user stopped talking, until the reply to it has started

    def attempt(x):
        """Start answering `x`. Whatever was playing or in the works is over."""
        player.gen += 1
        player.flush()
        player.pending.add(player.gen)
        jobs.put((player.gen, x))

    def tagged():
        nonlocal t_end
        for x, p in frames:
            while typed is not None and not typed.empty():  # a typed line is a finished turn
                attempt(typed.get())
                player.commit(player.gen)
            if t_end and player.gate == player.gen and player.t_first:  # this turn's reply has started
                print(f"     [first audio {player.t_first - t_end:.2f}s after you stopped]")
                t_end = None
            yield x, p, player.speaking()

    for event, audio in turns(tagged(), complete, barge, **policy):
        if event == "soft":
            attempt(audio)
            t_end = time.monotonic() - policy.get("soft", SOFT_S)
        elif event == "commit":
            player.commit(player.gen)
        else:  # cancel, barge: the attempt in the works is stale
            player.gen += 1
            if event == "barge":
                player.flush()
                print("     [interrupted]")
    jobs.put(None)
    worker.join()


def mic_blocks():
    import sounddevice as sd
    with sd.InputStream(samplerate=MIC_SR, channels=1, dtype="float32", blocksize=BLOCK) as mic:
        dead = 0
        while True:
            x = mic.read(BLOCK)[0][:, 0]
            dead = 0 if x.any() else dead + 1
            if dead * BLOCK >= MIC_SR:  # a full second of exact zeros is a blocked mic, not a quiet room
                sys.exit("The mic gives pure silence: allow microphone access for this terminal app in "
                         "System Settings > Privacy & Security > Microphone, then restart the app.")
            yield x


def cancelled(pairs, delay_ms=0):
    """Echo-cancelled mic blocks from (mic, played) pairs of 16 kHz audio, each a multiple of 10 ms long."""
    from pywebrtc_audio import EchoCanceller  # WebRTC's canceller, the one browsers use for calls
    aec, buf = EchoCanceller(MIC_SR, stream_delay_ms=delay_ms), np.zeros(0, np.float32)
    for near, far in pairs:
        buf = np.concatenate([buf, aec.process(near, far)])
        while len(buf) >= BLOCK:
            yield buf[:BLOCK]
            buf = buf[BLOCK:]


def duplex_blocks(player):
    """Mic blocks with the reply's own echo removed (--aec): mic and speakers share one 16 kHz stream, so the
    canceller is told exactly what was played.

    ponytail: 16 kHz playback costs the voice its top octave; run the stream at 48 kHz and decimate the mic to fix it.
    """
    import sounddevice as sd
    pairs = queue.Queue()

    def callback(mic, out, n, t, status):
        player.fill(out[:, 0])
        pairs.put((mic[:, 0].copy(), out[:, 0].copy()))

    with sd.Stream(samplerate=MIC_SR, blocksize=480, channels=1, dtype="float32", callback=callback) as stream:
        yield from cancelled(iter(pairs.get, None), round(1000 * sum(stream.latency)))


def main():
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    args = [a for a in sys.argv[1:] if a not in flags]
    if len(args) not in (0, 2) or flags - {"--headphones", "--aec"}:
        sys.exit(__doc__)
    print("loading models...")
    bot = S2S()

    if args:  # one turn: a recording or a typed question in, a wav out
        src, dst = args
        spoken = os.path.isfile(src)
        if spoken:
            audio, sr = sf.read(src, dtype="float32")
            audio = audio.mean(1) if audio.ndim > 1 else audio  # stereo -> mono
            bot.transcribe(np.zeros(sr, np.float32), sr)  # a new sample rate sets up a resampler once: not this turn's cost
            bot.hear(np.zeros(sr, np.float32), sr)        # ...and so does the speech check in hear()
        t0 = time.perf_counter()
        heard = bot.hear(audio, sr) if spoken else src
        print(f"you: {heard}" + (f"  [ASR {time.perf_counter() - t0:.2f}s]" if spoken else ""))
        chunks = []
        for s, wav in bot.reply(heard):
            if not chunks:
                print(f"     [first audio {time.perf_counter() - t0:.2f}s after the input ended]")
            print(f"bot: {s}")
            chunks.append(wav)
        if chunks:
            sf.write(dst, np.concatenate(chunks), bot.sample_rate)
            print(f"-> {dst}")
        return

    import sounddevice as sd
    typed = queue.Queue()
    threading.Thread(target=lambda: [typed.put(line.strip()) for line in sys.stdin if line.strip()],
                     daemon=True).start()
    speech, complete = silero(), smart_turn()
    print("ready. Talk, or type a line and press Enter; Ctrl-C quits.")
    if "--aec" in flags:
        player = Player(MIC_SR)
        converse(bot, ((x, speech(x)) for x in duplex_blocks(player)), player, complete, barge=AEC_BARGE_S, typed=typed)
        return
    player = Player(bot.sample_rate)
    # A fixed block size: left to PortAudio, Mac speakers get a 14-sample buffer and this Python callback must win the
    # GIL every 0.6 ms; each time the mic's VAD holds it longer, a cycle is dropped and the reply clicks.
    with sd.OutputStream(samplerate=player.sr, channels=1, dtype="float32", blocksize=1024,
                         callback=lambda out, n, t, status: player.fill(out[:, 0])):
        converse(bot, ((x, speech(x)) for x in mic_blocks()), player, complete,
                 barge=BARGE_S if "--headphones" in flags else 0, typed=typed)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
