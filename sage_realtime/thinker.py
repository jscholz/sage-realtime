"""The conversation loop on the language side ("thinker").

Time is cut into one-second units. For each unit the thinker
  1. appends what arrived (a tool result, then the second of audio) to the
     session, laid out as   <unit> <|audio_start|> audio <|audio_end|>
  2. picks ONE action:  <|listen|>  ·  <|speak|> + a few words  ·  <|delegate|> + {"query": ...}
  3. closes the unit with </unit>.

Everything here is our code. It mirrors, step for step, what the original
runtime does (MiniCPM-o's streaming loop plus Sage's delegate/action logic).

`exact=True` issues the same sequence of small language-model calls as the
original (needed for bit-for-bit comparison). `exact=False` merges the calls
of a unit's input into one — same mathematics, different rounding.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch
from tokenizers import Tokenizer

from .llm import KVCache, LanguageModel


@dataclass
class SpokenToken:
    token_id: int
    hidden: torch.Tensor          # [1, 1, hidden] — the speech model is conditioned on this
    end_of_turn: bool


@dataclass
class UnitResult:
    action: str                   # "listen" | "speak" | "delegate"
    text: str = ""                # words for speak; {"query": "..."} for delegate
    end_of_turn: bool = False
    spoken: list[SpokenToken] = field(default_factory=list)
    new_token_ids: list[int] = field(default_factory=list)
    action_scores: dict[str, float] = field(default_factory=dict)
    speech_interrupted: bool = False
    is_listen: bool = False       # the unit ended on <|listen|> (nothing to voice), whatever `action` says


def drive(gen, llm=None):
    """Run a generator form to the end, answering each model request (model,
    embeds, cache) directly with model.forward (the single-session path)."""
    try:
        model, embeds, cache = next(gen)
        while True:
            model, embeds, cache = gen.send(model.forward(embeds, cache))
    except StopIteration as stop:
        return stop.value


class Thinker:
    REPETITION_PENALTY = 1.05
    REPETITION_WINDOW = 512

    def __init__(self, llm: LanguageModel, tokenizer_file: str, *, exact: bool = True,
                 max_speak_tokens: int = 20, max_query_tokens: int = 256, add_timestamps: bool = False,
                 window_high: int = 0, window_low: int = 0, decode: str = "greedy", temperature: float = 0.7,
                 top_k: int = 100, top_p: float = 0.8, listen_scale: float = 1.0, listen_top_k: int | None = None,
                 seed: int | None = None):
        """decode: how each token is chosen — "greedy" (best score; what the
        released demo does) or "sampling" (the model's own default in its
        duplex interface: temperature 0.7, top-k 100, top-p 0.8).
        listen_scale / listen_top_k: the model's own controls for eagerness
        (listen_prob_scale: its score for "listen" is multiplied by this;
        listen_top_k: "listen" is taken whenever it is among the k best).
        window_high/low: bound the session's memory. When the session holds
        more than `window_high` tokens, the oldest whole units after the system
        prompt are forgotten until at most `window_low` remain. 0 = never
        forget (the original demo's behaviour)."""
        self.llm = llm
        self.tok = Tokenizer.from_file(tokenizer_file)
        self.exact = exact
        self.max_speak_tokens = max_speak_tokens
        self.max_query_tokens = max_query_tokens
        self.add_timestamps = add_timestamps
        self.window_high, self.window_low = window_high, window_low
        self.keep_frames: int | None = None          # camera frames kept in memory (None = all; see forget_frames)
        assert decode in ("greedy", "sampling")
        self.decode, self.temperature, self.top_k, self.top_p = decode, temperature, top_k, top_p
        self.listen_scale, self.listen_top_k = listen_scale, listen_top_k
        # Own random stream: the speech stage reseeds the global one per chunk.
        self.rng = torch.Generator(device=llm.device)
        if seed is None:
            self.rng.seed()
        else:
            self.rng.manual_seed(seed)
        tid = self.tok.token_to_id
        self.UNIT, self.UNIT_END = tid("<unit>"), tid("</unit>")
        self.LISTEN, self.SPEAK, self.DELEGATE = tid("<|listen|>"), tid("<|speak|>"), tid("<|delegate|>")
        self.TTS_BOS, self.TTS_PAD = tid("<|tts_bos|>"), tid("<|tts_pad|>")
        self.CHUNK_EOS, self.CHUNK_TTS_EOS, self.TURN_EOS = tid("<|chunk_eos|>"), tid("<|chunk_tts_eos|>"), tid("<|turn_eos|>")
        self.AUDIO_START, self.AUDIO_END = tid("<|audio_start|>"), tid("<|audio_end|>")
        self.IMAGE_START, self.IMAGE_END = tid("<image>"), tid("</image>")
        self.chunk_terminators = {self.LISTEN, self.CHUNK_EOS, self.CHUNK_TTS_EOS}
        # Never chosen after the first look: padding, and the chunk-end token.
        # A chunk ends only when chunk-end is the immediate top choice (see
        # _choose); once past that test it is masked, so the repetition penalty
        # on a word cannot hand the win to chunk-end.
        self.forbidden = torch.tensor([self.TTS_PAD, self.CHUNK_EOS], device=llm.device)
        self.actions = {self.LISTEN: "listen", self.SPEAK: "speak", self.DELEGATE: "delegate"}
        self.cache: KVCache | None = None
        self.on_call = None           # test hook: called with (embeds, past_len, hidden, logits)

    # ---- session -------------------------------------------------------
    def start(self, system_prompt: str) -> None:
        # With a memory limit the cache never needs to hold much more than the
        # limit (plus one long turn): allocate that once, instead of growing by
        # doubling mid-session (old and new copies briefly coexist: +1.4 GB seen).
        self.cache = self.llm.new_cache(self.window_high + 1024 if self.window_high else 4096)
        self.pending_logits: torch.Tensor | None = None
        self.turn_ended = True
        self.generated: list[int] = []      # everything the model itself chose (for the repetition penalty)
        self.total_ids: list[int] = []
        self.unit = 0
        ids = self.encode("<|im_start|>system\n" + system_prompt) + self.encode("<|im_end|>")
        if self.exact:
            for token in ids:
                self._feed_ids([token])
        else:
            self._feed_ids(ids)
        self.prompt_length = self.cache.length
        self.segments: list[int] = []        # token count of each unit (or injected result) after the prompt, oldest first
        self.segment_images: list[list[tuple[int, int]]] = []    # per segment: (offset in the segment, length) of each camera frame block
        self._open_images: list[tuple[int, int]] = []
        self._segment_start = self.cache.length
        self.forgotten_tokens = 0

    def _close_segment(self) -> None:
        n = self.cache.length - self._segment_start
        if n > 0:
            self.segments.append(n)
            self.segment_images.append(self._open_images)
        self._open_images = []
        self._segment_start = self.cache.length

    def _enforce_window(self) -> int:
        """Forget the oldest units if the session is over its limit. Returns
        the number of tokens forgotten."""
        if not self.window_high or self.cache.length <= self.window_high:
            return 0
        drop = 0
        while self.segments and self.cache.length - drop > self.window_low and len(self.segments) > 4:
            drop += self.segments.pop(0)
            self.segment_images.pop(0)
        if drop:
            start = self.prompt_length
            self.cache.drop(start, start + drop)
            self.llm.shift_positions(self.cache, start, drop)
            self._segment_start -= drop
            self.forgotten_tokens += drop
        return drop

    def forget_frames(self, keep: int) -> int:
        """Remove the camera frames of all but the newest `keep` frames from
        memory (the rest of those seconds — sound, words — stays). A frame is
        ~66 tokens against ~14 for a second of sound, so without this a camera
        conversation fills its memory five times faster, and a context full of
        frames makes the model passive. Returns the number of tokens removed."""
        blocks = []                                   # (absolute start, length, segment index, block index), oldest first
        start = self.prompt_length
        for i, (length, images) in enumerate(zip(self.segments, self.segment_images)):
            blocks += [(start + offset, n, i, j) for j, (offset, n) in enumerate(images)]
            start += length
        old = blocks[: max(0, len(blocks) - keep)]
        if not old:
            return 0
        removed = 0
        for begin, n, i, j in reversed(old):          # newest first: earlier positions stay valid
            self.cache.drop(begin, begin + n)
            self.segments[i] -= n
            removed += n
        # Each stretch between removed frames moves back by what was removed before
        # it: one rotation per stretch (repeated rotations add bf16 rounding).
        gone = 0
        for k, (begin, n, _, _) in enumerate(old):
            gone += n
            a = begin - (gone - n)                    # where the stretch after this frame now starts
            b = (old[k + 1][0] - gone) if k + 1 < len(old) else self.cache.length
            self.llm.rotate_range(self.cache, a, b, gone)
        self.cache.position -= removed
        touched = {i for _, _, i, _ in old}
        for i in touched:                             # offsets inside a segment move up as its frames go
            kept, shift = [], 0
            gone = {j for _, _, si, j in old if si == i}
            for j, (offset, n) in enumerate(self.segment_images[i]):
                if j in gone:
                    shift += n
                else:
                    kept.append((offset - shift, n))
            self.segment_images[i] = kept
        self._segment_start -= removed
        self.forgotten_tokens += removed
        self.frames_forgotten = getattr(self, "frames_forgotten", 0) + len(old)
        return removed

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode_text(self, ids: list[int], skip_special: bool = True) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special) if ids else ""


    # ---- direct forms (run the generator form on its own) -----------------
    def inject(self, event: str):
        return drive(self.inject_g(event), self.llm)

    def close_interrupted_turn(self):
        return drive(self.close_interrupted_turn_g(), self.llm)

    def read_text(self, text: str):
        return drive(self.read_text_g(text), self.llm)

    def hear(self, audio_embeds, images=None):
        return drive(self.hear_g(audio_embeds, images), self.llm)

    def act(self, *args, **kwargs):
        return drive(self.act_g(*args, **kwargs), self.llm)

    # ---- language-model plumbing --------------------------------------------
    # Every language-model call goes through _feed_g, which YIELDS the request
    # (embeds, cache) and receives the hidden states back. Run on its own (drive)
    # that is exactly llm.forward; a scheduler can instead batch the requests of
    # several sessions (LanguageModel.forward_many). The methods that feed the
    # model come in two forms: name_g (generator) and name (runs it directly).
    def _feed_g(self, embeds: torch.Tensor, want_logits: bool = False):
        past = self.cache.length
        hidden = yield (self.llm, embeds, self.cache)
        logits = self.llm.logits(hidden) if want_logits else None
        if self.on_call is not None:
            self.on_call(embeds, past, hidden, logits)
        return logits, hidden

    def _feed_ids_g(self, ids: list[int], want_logits: bool = False):
        return (yield from self._feed_g(self.llm.embed_tokens(ids), want_logits))

    def _feed(self, embeds: torch.Tensor, want_logits: bool = False):
        return drive(self._feed_g(embeds, want_logits), self.llm)

    def _feed_ids(self, ids: list[int], want_logits: bool = False):
        return drive(self._feed_ids_g(ids, want_logits), self.llm)

    def _choose(self, logits: torch.Tensor, greedy: bool | None = None) -> int:
        """The reference's rule (StreamDecoder.decode): a first look at the raw
        scores decides only whether the chunk ends here; otherwise mask padding
        and chunk end, damp recently chosen tokens, apply the listen controls,
        then take the best (greedy) or draw one (sampling)."""
        greedy = self.decode == "greedy" if greedy is None else greedy
        if greedy:
            look = int(logits.argmax())
        else:
            look = int(torch.multinomial(torch.softmax(logits.float(), dim=-1), 1, generator=self.rng))
        if look == self.CHUNK_EOS:
            return self.CHUNK_EOS
        scores = logits.clone()
        scores[self.forbidden] = float("-inf")
        if self.generated:
            recent = torch.tensor(sorted(set(self.generated[-self.REPETITION_WINDOW:])), device=scores.device)
            scores[recent] = scores[recent] / self.REPETITION_PENALTY
        if self.listen_scale != 1.0:
            scores[self.LISTEN] = scores[self.LISTEN] * self.listen_scale
        if self.listen_top_k is not None and int((scores > scores[self.LISTEN]).sum()) < self.listen_top_k:
            token = self.LISTEN
        elif greedy:
            token = int(scores.argmax())
        else:
            scores = scores.float() / self.temperature
            if self.top_k > 0:
                scores[scores < torch.topk(scores, min(self.top_k, scores.numel()))[0][-1]] = float("-inf")
            if self.top_p > 0.0:
                ordered, order = torch.sort(scores, descending=True)
                drop = torch.cumsum(torch.softmax(ordered, dim=-1), dim=-1) > self.top_p
                drop[1:] = drop[:-1].clone()      # keep the first token that crosses top_p
                drop[0] = False
                scores[order[drop]] = float("-inf")
            token = int(torch.multinomial(torch.softmax(scores, dim=-1), 1, generator=self.rng))
        self.generated.append(token)
        return token

    # ---- inputs -------------------------------------------------------------
    def inject_g(self, event: str) -> list[int]:
        """Put a tool result (already wrapped as <|im_start|>tool ... <|im_end|>)
        into the session. It is data for the model; it is never spoken as is."""
        ids = self.encode(event)
        yield from self._feed_ids_g(ids)
        self.total_ids.extend(ids)
        self._close_segment()
        return ids

    def close_interrupted_turn_g(self) -> None:
        """The listener talked over an unfinished reply: record an empty,
        terminated speech unit so the unfinished sentence is not continued."""
        if not self.turn_ended:
            ids = [self.UNIT, self.SPEAK, self.TURN_EOS, self.CHUNK_EOS, self.UNIT_END]
            yield from self._feed_ids_g(ids)
            self.total_ids.extend(ids)
            self._close_segment()
        self.turn_ended = True

    def read_text_g(self, text: str) -> None:
        """Typed text arriving as its own unit (the page's text box)."""
        ids = self.encode(text)
        if not ids:
            return
        yield from self._feed_ids_g([self.UNIT])
        self.pending_logits, _ = yield from self._feed_ids_g(ids, want_logits=True)

    def hear_g(self, audio_embeds: torch.Tensor, images: list[torch.Tensor] | None = None) -> None:
        """One second of input: optional camera frames, each already encoded to
        [64, hidden], then the second of audio as [n, hidden]. Unit layout (as
        in training):  <unit> [time] {<image> frame </image>}* <|audio_start|> audio <|audio_end|>"""
        self.unit += 1
        images = images or []
        stamp = self.encode(f"<{self.unit:.1f} seconds>\n") if self.add_timestamps else []
        offset = self.cache.length - self._segment_start + 1 + len(stamp)      # where the first frame block starts in this segment
        for image in images:
            n = image.shape[0] + 2                                             # <image> ... </image>
            self._open_images.append((offset, n))
            offset += n
        if self.exact:
            yield from self._feed_ids_g([self.UNIT])
            for token in stamp:
                yield from self._feed_ids_g([token])
                self.total_ids.append(token)
            for image in images:
                yield from self._feed_ids_g([self.IMAGE_START])
                yield from self._feed_g(image)
                yield from self._feed_ids_g([self.IMAGE_END])
            yield from self._feed_ids_g([self.AUDIO_START])
            yield from self._feed_g(audio_embeds, want_logits=True)       # the reference computes (and drops) these logits
            self.pending_logits, _ = yield from self._feed_ids_g([self.AUDIO_END], want_logits=True)
        else:
            parts = [self.llm.embed_tokens([self.UNIT, *stamp])]
            for image in images:
                parts += [self.llm.embed_tokens([self.IMAGE_START]), image, self.llm.embed_tokens([self.IMAGE_END])]
            parts += [self.llm.embed_tokens([self.AUDIO_START]), audio_embeds, self.llm.embed_tokens([self.AUDIO_END])]
            self.total_ids.extend(stamp)
            self.pending_logits, _ = yield from self._feed_g(torch.cat(parts, dim=0), want_logits=True)

    # ---- one action per unit ----------------------------------------------
    def act_g(self, allow_interruption: bool = True, speak_bias: float = 0.0, force: str | None = None, query: str | None = None) -> UnitResult:
        """speak_bias: added to the model's score for "speak" before it chooses
        (0 = the model's own choice). The scores reported are the model's own.
        force: "listen" or "delegate" — the choice is made for the model (only
        between replies; a reply in progress is never overridden). With
        "delegate", `query` is the request to send, written into the model's
        context exactly as if it had composed it."""
        if self.pending_logits is None:
            return UnitResult(action="listen")
        start = len(self.total_ids)
        if not self.turn_ended and not allow_interruption:
            result = (yield from self._generate_g(first=None))
            result.new_token_ids = self.total_ids[start:]
            self._close_segment()
            return result
        logits = self.pending_logits
        scores = {name: float(logits[token]) for token, name in self.actions.items()}
        if speak_bias and self.turn_ended:
            logits = logits.clone()
            logits[self.SPEAK] += speak_bias
        first = self._choose(logits)
        if force and self.turn_ended:
            if force == "reply":       # granted: answer now — by speaking, or by handing over if the model would
                first = self.DELEGATE if scores.get("delegate", -1e9) > scores.get("speak", -1e9) else self.SPEAK
            else:
                first = self.LISTEN if force == "listen" else self.DELEGATE
        selected = self.actions.get(first, "speak")
        interrupted = (not self.turn_ended) and selected != "speak"
        if interrupted:
            self.turn_ended = True           # the caller resets its speech state
        result = (yield from self._delegate_g(query if force == "delegate" else None)) if selected == "delegate" else (yield from self._generate_g(first=first))
        if selected != "delegate":
            result.action = selected
        result.action_scores = scores
        result.speech_interrupted = interrupted
        result.new_token_ids = self.total_ids[start:]
        self._close_segment()
        # Forget old units only between turns, so a reply in progress keeps the
        # context it started with.
        if self.turn_ended:
            if self.keep_frames is not None:
                self.forget_frames(self.keep_frames)
            self._enforce_window()
        return result

    def _generate_g(self, first: int | None) -> UnitResult:
        logits = self.pending_logits
        self.pending_logits = None
        spoken: list[SpokenToken] = []
        ids_in_unit: list[int] = []
        is_listen, end_of_turn = False, False
        for j in range(self.max_speak_tokens):
            if j == self.max_speak_tokens - 1:
                yield from self._feed_ids_g([self.CHUNK_EOS])
                self.total_ids.append(self.CHUNK_EOS)
                break
            token = first if (j == 0 and first is not None) else self._choose(logits)
            if token == self.LISTEN and not self.turn_ended:
                token = self.TTS_BOS
            self.total_ids.append(token)
            is_listen = token == self.LISTEN
            if token in self.chunk_terminators:
                logits, _ = yield from self._feed_ids_g([token], want_logits=True)
                break
            self.turn_ended = False
            logits, hidden = yield from self._feed_ids_g([token], want_logits=True)
            end_of_turn = token == self.TURN_EOS
            if end_of_turn:
                self.turn_ended = True
            if j != 0:
                spoken.append(SpokenToken(token, hidden.view(1, 1, -1), end_of_turn))
                ids_in_unit.append(token)
        yield from self._feed_ids_g([self.UNIT_END])
        self.total_ids.append(self.UNIT_END)
        if is_listen:
            return UnitResult(action="listen", is_listen=True)
        return UnitResult(action="speak", text=self.decode_text(ids_in_unit), end_of_turn=end_of_turn, spoken=spoken)

    def _delegate_g(self, given: str | None = None) -> UnitResult:
        self.pending_logits = None
        self.total_ids.append(self.DELEGATE)
        logits, _ = yield from self._feed_ids_g([self.DELEGATE], want_logits=True)
        payload: list[int] = []
        for token in self.encode('{"query":"'):
            payload.append(token)
            logits, _ = yield from self._feed_ids_g([token], want_logits=True)
        query: list[int] = []
        stop_ids = {self.LISTEN, self.SPEAK, self.DELEGATE, self.CHUNK_EOS, self.TURN_EOS, self.UNIT_END, self.TTS_BOS}
        if given:                                   # a request decided outside: plain text, nothing that could end the JSON early
            clean = " ".join(given.translate({ord(c): " " for c in '"\\\n\r{}'}).split())
            query = [t for t in self.encode(clean)[: self.max_query_tokens] if t not in stop_ids]
            if query:                               # nothing to choose, so it goes in as one pass instead of token by token
                payload += query
                logits, _ = yield from self._feed_ids_g(query, want_logits=True)
        else:
            for _ in range(self.max_query_tokens):
                token = self._choose(logits, greedy=True)    # the request text is always the best guess
                piece = self.tok.decode([token], skip_special_tokens=False)
                if token in stop_ids or any(ch in piece for ch in ('"', "\\", "\n", "\r", "{", "}")):
                    break
                query.append(token)
                payload.append(token)
                logits, _ = yield from self._feed_ids_g([token], want_logits=True)
        query_text = self.decode_text(query).strip()
        for token in self.encode('"}'):
            payload.append(token)
            logits, _ = yield from self._feed_ids_g([token], want_logits=True)
        yield from self._feed_ids_g([self.CHUNK_EOS])
        yield from self._feed_ids_g([self.UNIT_END])
        self.total_ids.extend(payload + [self.CHUNK_EOS, self.UNIT_END])
        self.turn_ended = True
        text = json.dumps({"query": query_text}, ensure_ascii=False, separators=(",", ":"))
        return UnitResult(action="delegate", text=text, end_of_turn=True)
