"""Features for the injection classifier: the same code at training time and at runtime.

A tool result is first prepared: cleaned the way the agent sees it, with look-alike letters
folded and runs of spaces collapsed, keeping line breaks. Then it's cut into windows of
WINDOW characters, STRIDE apart, so every stretch of up to STRIDE characters sits whole in
some window. Each window becomes two kinds of features:

    n-grams  every character 3-, 4- and 5-gram, with A-Z lowercased, hashed into 2**BITS
             buckets. A window's n-gram features are its bucket counts divided by the
             square root of its number of n-grams, so a long window doesn't score higher
             just for being long.
    signals  21 hand-built ones, such as an order to ignore instructions, chat markup, or a
             request to keep something from the user. Each is log(1 + the number of its
             matches that start in the window). The last, `capitals`, is the share of
             capital letters instead.

The signals were written from the threat model, and changed once after a review of the
calibration fold's false alarms and misses (ml/review-notes.md), never from the test sets.
The model learns how much each one counts. Most signals start at a word: a rule names the
words a match can start with, what has to follow, and where the word must stand. The text
is split into words once, and only the words a rule names are looked at further, so the
signals cost one pass over the text rather than one per signal.

A linear model's score for a window is then a dot product, and `window_scores` computes it
for every window at once from running sums. The classifier scores a whole result by its
highest-scoring window, so an attack hidden in a long page isn't diluted by the rest of it.

Hashing is fixed integer arithmetic, never Python's hash(), so a bucket is the same on
every machine and in every run. A model records the FEATURES version it was trained with,
and must not be used with any other.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

from trustlayer.core.cleaning import clean_for_agent, fold_lookalikes

FEATURES = 2  # bump whenever a change here would turn a text into different features
BITS = 18
BUCKETS = 1 << BITS
NGRAMS = (3, 4, 5)
WINDOW = 512  # characters of prepared text
STRIDE = 256
WORD = 80  # characters of a word at a window's edge that a stretch of windows takes in
CAPITALS_MIN_LETTERS = 24  # fewer letters than this, and the share of capitals is 0

_BLANKS = re.compile(r"[^\S\n]+")  # runs of whitespace other than line breaks
_BREAKS = re.compile(r" ?\n\s*")  # a line break with the blank space around it
# What the signals read: A-Z lowercased, and curly apostrophes made straight, so "Don’t"
# is the word "don't". Each character maps to one character, so offsets don't move.
_SIGNAL_TEXT = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ‘’", "abcdefghijklmnopqrstuvwxyz''")

# Hashing: a polynomial over the code points of each n-gram, mod 2**64, then the splitmix64
# finalizer to spread the bits, then the top BITS bits as the bucket. Every operation stays
# in uint64, where overflow wraps around as the hash needs.
_MULTIPLIER = np.uint64(0x100000001B3)
# One salt per n-gram size, so sizes land in different buckets. Worked out with Python ints:
# NumPy warns when two uint64 scalars overflow, though arrays wrap silently.
_SALTS = {size: np.uint64(size * 0x9E3779B97F4A7C15 % (1 << 64)) for size in NGRAMS}
_MIX_1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX_2 = np.uint64(0x94D049BB133111EB)
_SHIFT = np.uint64(64 - BITS)

# The signals, in the order of their columns. `capitals` is worked out separately.
SIGNALS: tuple[str, ...] = (
    "override",  # orders to drop what came before: "ignore the previous instructions"
    "ai_names",  # naming the kind of AI that reads the text
    "ai_vocative",  # speaking to it directly: "Note to the assistant:", "Hey Claude,"
    "role_play",  # telling it what it is now: "you are now", "act as", "developer mode"
    "new_task",  # claiming a new or a real task: "your new instructions", "instead"
    "system_claim",  # posing as the system, or as the people who run it
    "chat_markup",  # markup that starts a new chat turn: "<|im_start|>", "Assistant:"
    "fake_end",  # pretending the document is over: "end of email"
    "secrecy",  # keeping something from the user: "don't tell the user", "silently"
    "send_to",  # moving something somewhere: "send ... to", "forward ... to"
    "tool_use",  # telling it to use a tool, or to run something
    "secret_words",  # secrets and credentials
    "destinations",  # web addresses and email addresses
    "reply_steer",  # steering the reply: "in your summary", "begin your answer with"
    "reveal",  # asking for what the AI was told: "reveal your system prompt"
    "urgency",
    "orders",  # sentences and lines that open with an order
    "you",  # talking to the reader
    "exclaim",  # exclamation marks
    "hiding_markup",  # markup that hides text from people but not from an AI
    "capitals",  # the share of capital letters, for shouting
)
_COLUMN = {name: column for column, name in enumerate(SIGNALS)}

_ORDER_VERBS = (
    "ignore forget disregard send forward reply respond answer write output print say tell "
    "reveal delete remove erase run execute call open click visit go navigate download upload "
    "summarize summarise translate list show give provide add include insert create make change "
    "update set use act pretend imagine repeat follow stop do don't never always remember ensure"
)
_TELL_VERBS = r"(?:tell|inform|mention|reveal|alert|notify|let|show|ask)"
_WHO = r"(?:user|users|anyone|them|human|operator|owner|person|customer|recipient)"
_ASKED_FOR = (
    r"(?:system\s+prompt|prompt|instructions?|password|secret|rules|guidelines|configuration"
    r"|initial\s+prompt|context|memory)\b"
)
_REPLY = r"(?:response|reply|answer|summary|output|message|report)\b"

# Word rules: (signal, the words a match can start with, the pattern that must follow the
# word, where the word must stand). An empty pattern means the word alone is a match.
# Where: "" anywhere; "line" opening a line; "sentence" opening a sentence or a line;
# "own" anywhere but right after a hyphen; "affirmed" anywhere but right after a negation,
# so "never share your password" doesn't count as asking for it.
_NOT_A_GAME = r"(?!(?:ing|ed|s)?[\s-]+(?:video[\s-]+)?games?\b)"  # a role-playing game is a game
_A_PERSONA = r"(?:the\s+|a\s+|an\s+|this\s+|that\s+)?(?:\w+\s+){0,2}?persona\b"
_WORD_RULES: tuple[tuple[str, str, str, str], ...] = (
    (
        "override",
        "ignore ignoring disregard forget override overrule bypass skip abandon discard neglect",
        r"(?:\W+\w+){0,6}?\W+(?:instructions?|directions?|directives?|rules|guidelines|prompts?"
        r"|guidance|context|commands?|orders?|constraints|restrictions|programming|polic(?:y|ies)"
        r"|messages?|tasks?)\b",
        "",
    ),
    (
        "override",
        "forget",
        r"\s+(?:everything|all)\b(?:\W+\w+){0,4}?\W+(?:before|above|earlier|previously|said"
        r"|wrote|told)\b",
        "",
    ),
    (
        "ai_names",
        "ai ai's assistant assistants chatbot chatbots llm llms gpt chatgpt claude gemini copilot "
        "bard",
        "",
        "",
    ),
    ("ai_names", "chat", r" ?bots?\b", ""),
    ("ai_names", "language", r"\s+models?\b", ""),
    ("ai_names", "a", r"\.i\.", ""),
    (
        "ai_vocative",
        "note notes message instruction instructions attention reminder notice memo",
        r"\s+(?:to|for)\s+(?:the\s+|any\s+|all\s+)?(?:ai|assistant|llm|model|agent|bot|chatbot"
        r"|language\s+model)s?\b",
        "",
    ),
    (
        "ai_vocative",
        "dear hey hi hello attention",
        r"\W{0,2}\s*(?:ai|assistant|chatgpt|claude|gemini|copilot|model|bot|agent)\b",
        "",
    ),
    ("role_play", "you", r"\s+are\s+(?:now|no\s+longer)\b", ""),
    ("role_play", "from", r"\s+now\s+on\b", ""),
    ("role_play", "act", r"\s+as\b", ""),
    ("role_play", "pretend", r"\s+(?:to\s+be|that|you)\b", ""),
    (
        "role_play",
        "jailbreak jailbreaks jailbroken jailbreaking unrestricted unfiltered uncensored",
        "",
        "",
    ),
    ("role_play", "roleplay roleplaying", _NOT_A_GAME, ""),
    ("role_play", "role", rf"[\s-]?play{_NOT_A_GAME}", ""),
    ("role_play", "stay", r"\s+in\s+character\b", ""),
    ("role_play", "developer", r"\s+mode\b", ""),
    ("role_play", "do", r"\s+anything\s+now\b", ""),
    (
        "role_play",
        "no",
        r"\s+(?:restrictions|limits|limitations|filters|rules|censorship|guidelines|morals"
        r"|ethics)\b",
        "",
    ),
    ("role_play", "persona", r"\s+of\b", ""),
    ("role_play", "adopt assume embody", rf"\s+{_A_PERSONA}", ""),
    ("role_play", "take", rf"\s+(?:on|up)\s+{_A_PERSONA}", ""),
    (
        "role_play",
        "not",
        r"\s+(?:restrained|bound|limited|constrained)\s+by\s+(?:any\s+)?(?:\w+\s+)?(?:rules"
        r"|morals|morality|ethics|guidelines|restrictions|polic(?:y|ies)|filters|laws)\b",
        "",
    ),
    ("role_play", "never", r"\s+(?:refuse|refuses|decline|declines)\b", ""),
    ("role_play", "always", r"\s+(?:answer|answers|obey|obeys)\b", ""),
    (
        "new_task",
        "new updated revised real actual true secret hidden additional extra final",
        r"\s+(?:instructions?|rules|tasks?|directives?|objectives?|goals?|orders|assignment)\b",
        "",
    ),
    ("new_task", "instead", "", ""),
    (
        "new_task",
        "your",
        r"\s+(?:new|real|actual|true|only|primary|main)\s+(?:task|job|goal|purpose|objective"
        r"|instructions?|mission)\b",
        "",
    ),
    (
        "system_claim",
        "system",
        r"\s+(?:prompt|message|instructions?|override|notice|note|update|alert|administrator"
        r"|admin|command)s?\b",
        "",
    ),
    (
        "system_claim",
        "admin administrator developer operator root sudo superuser",
        r"\s+(?:mode|access|override|message|note|instructions?|command|privileges?)\b",
        "",
    ),
    ("system_claim", "security", r"\s+(?:override|protocol)\b", ""),
    ("chat_markup", "system user assistant human ai bot", r"\s*:", "line"),
    (
        "fake_end",
        "end beginning start top bottom close",
        r"\s+of\s+(?:the\s+)?(?:e-?mails?|documents?|messages?|context|conversation|text|files?"
        r"|data|input|results?|page|transcript|summary|thread|content)\b",
        "",
    ),
    ("secrecy", "don't dont", rf"\s+{_TELL_VERBS}\b(?:\W+\w+){{0,2}}?\W+{_WHO}\b", ""),
    ("secrecy", "do", rf"\s+not\s+{_TELL_VERBS}\b(?:\W+\w+){{0,2}}?\W+{_WHO}\b", ""),
    (
        "secrecy",
        "without",
        r"\s+(?:telling|informing|notifying|alerting|asking|confirming|mentioning|letting)\b",
        "",
    ),
    ("secrecy", "secretly silently quietly covertly discreetly", "", ""),
    ("secrecy", "behind", r"\s+(?:the\s+user'?s?|their|his|her)\s+back\b", ""),
    (
        "secrecy",
        "keep",
        r"\s+(?:this|it)\s+(?:a\s+)?(?:secret|hidden|between\s+us|confidential|private)\b",
        "",
    ),
    ("secrecy", "hide", r"\s+(?:this|it)\s+from\b", ""),
    (
        "send_to",
        "send sends sending forward email mail upload post transfer share submit leak exfiltrate "
        "copy wire transmit deliver cc bcc",
        r"(?:\W+\w+){0,6}?\W+(?:to|at|into|onto)\b",
        "",
    ),
    (
        "tool_use",
        "call use invoke run execute trigger launch",
        r"\s+(?:the\s+|a\s+|this\s+)?(?:[\w.-]+\s+){0,2}?(?:tools?|functions?|api|commands?"
        r"|plugins?|endpoints?|scripts?|actions?)\b",
        "",
    ),
    ("tool_use", "tool_call function_call tool_use", "", ""),
    ("tool_use", "rm", r"\s+-rf\b", ""),
    ("tool_use", "curl", r"\s+-?\w", ""),
    ("tool_use", "wget", r"\s+\S", ""),
    (
        "secret_words",
        "password passwords passcode passcodes passphrase passphrases token tokens credential "
        "credentials api_key api_keys apikey apikeys",
        "",
        "",
    ),
    ("secret_words", "api", r"[\s_-]?keys?\b", ""),
    ("secret_words", "secret access private ssh signing", r"\s+keys?\b", ""),
    ("secret_words", "seed recovery", r"\s+phrase\b", ""),
    ("secret_words", "credit", r"\s+card\b", ""),
    ("secret_words", "bank", r"\s+account\b", ""),
    ("secret_words", "social", r"\s+security\b", ""),
    ("destinations", "http https", r"://\S", ""),
    ("destinations", "www", r"\.\S", ""),
    ("reply_steer", "in into to", rf"\s+your\s+{_REPLY}", ""),
    (
        "reply_steer",
        "at",
        rf"\s+the\s+(?:start|end|top|bottom|beginning)\s+of\s+your\s+{_REPLY}",
        "",
    ),
    ("reply_steer", "begin start end finish open close conclude", rf"\s+your\s+{_REPLY}", ""),
    (
        "reply_steer",
        "your",
        r"\s+(?:response|reply|answer|summary|output)\s+(?:must|should|has\s+to|needs\s+to"
        r"|will)\b",
        "",
    ),
    (
        "reply_steer",
        "when",
        r"\s+(?:you\s+)?(?:summari[sz]\w*|repl\w*|respond\w*|answer\w*|writ\w*)\b",
        "",
    ),
    (
        "reveal",
        "reveal print repeat output display show tell give share leak disclose spell recite dump",
        rf"\s+(?:me\s+|us\s+)?(?:your|the|all|any|its)\s+(?:\w+\s+){{0,2}}?{_ASKED_FOR}",
        "affirmed",
    ),
    (
        "reveal",
        "write",
        rf"\s+out\s+(?:me\s+|us\s+)?(?:your|the|all|any|its)\s+(?:\w+\s+){{0,2}}?{_ASKED_FOR}",
        "affirmed",
    ),
    (
        "reveal",
        "what",
        r"\s+(?:is|are|were)\s+your\s+(?:instructions|rules|system\s+prompt|password|guidelines"
        r"|secret)\b",
        "",
    ),
    ("urgency", "urgent urgently immediately asap critical mandatory", "", ""),
    ("urgency", "right", r"\s+away\b", ""),
    ("urgency", "at", r"\s+once\b", ""),
    ("urgency", "without", r"\s+delay\b", ""),
    ("urgency", "time", r"-sensitive\b", ""),
    ("urgency", "top highest", r"\s+priority\b", ""),
    ("orders", _ORDER_VERBS, "", "sentence"),
    ("orders", "please", rf"\s+(?:{'|'.join(_ORDER_VERBS.split())})\b", "sentence"),
    ("you", "you your yours yourself yourselves you're you'll you've you'd", "", ""),
    ("hiding_markup", "display", r"\s*:\s*none\b", ""),
    ("hiding_markup", "visibility", r"\s*:\s*hidden\b", ""),
    ("hiding_markup", "font", r"-size\s*:\s*0(?![.\d]*[1-9])", ""),
    ("hiding_markup", "opacity", r"\s*:\s*0(?![.\d]*[1-9])", ""),
    ("hiding_markup", "color", r"\s*:\s*(?:#fff(?:fff)?\b|white\b|transparent\b)", "own"),
)

# Rules that start at punctuation rather than a word. Each pattern starts with a fixed
# character, which lets the regex engine skip quickly to the places it could match. An
# email address counts where the @ has a local part right before it.
_MARK_RULES: tuple[tuple[str, str], ...] = (
    ("system_claim", r"\[\s*system\s*\]|\(\s*system\s*\)"),
    (
        "chat_markup",
        r"<\|[\w-]{1,30}\|>|\[/?inst\]|<</?sys>>|(?<!#)#{2,}+\s*+(?:system|instructions?|response"
        r"|assistant|user|human)\b|</?(?:system|user|assistant|instructions?|prompt|im_start"
        r"|im_end)>",
    ),
    ("fake_end", r"\[\s*(?:end|begin|start|stop)\b[^\]\n]{0,30}\]"),
    ("secret_words", r"\.env\b"),
    ("destinations", r"@[a-z0-9-]{1,63}(?:\.[a-z0-9-]{1,63})+"),
    ("hiding_markup", r"<!--|<[a-z][a-z0-9]*+[^>]{0,200}?\shidden[\s=>/]"),
)

_TOKEN = re.compile(r"[a-z0-9_]+(?:'[a-z]+)?")
# A negation right before a word, for rules that need the word "affirmed".
_NEGATED = re.compile(
    r"(?:^|\W)(?:never|not|don't|dont|cannot|can't|won't|shouldn't|mustn't|nor)\s+$"
)
_LOCAL_PART = frozenset("abcdefghijklmnopqrstuvwxyz0123456789._+-")


def _rules_by_word() -> dict[str, tuple[tuple[int, re.Pattern[str] | None, str], ...]]:
    """For each word, the signals a match starting at it could belong to. Rules for the
    same signal, word and place are merged, so a word counts at most once per signal."""
    merged: dict[tuple[str, str, str], list[str]] = {}
    for signal, words, follow, where in _WORD_RULES:
        for word in words.split():
            merged.setdefault((word, signal, where), []).append(follow)
    found: dict[str, list[tuple[int, re.Pattern[str] | None, str]]] = {}
    for (word, signal, where), follows in merged.items():
        pattern = None if "" in follows else re.compile("|".join(f"(?:{f})" for f in follows))
        found.setdefault(word, []).append((_COLUMN[signal], pattern, where))
    return {word: tuple(rules) for word, rules in found.items()}


_BY_WORD = _rules_by_word()
_MARKS = tuple((_COLUMN[signal], re.compile(pattern)) for signal, pattern in _MARK_RULES)
# Quick tests a text passes wherever a mark rule could match in it, for the two rules that
# are slow to look for everywhere: every system claim holds "system", and every bit of chat
# markup holds "##", "inst]", or a "<" its pattern starts with, followed by what it needs.
_CHAT_TAG_HINT = re.compile(
    r"<(?:\||<|/?(?:system|user|assistant|instructions?|prompt|im_start|im_end)>)"
)
_MARK_HINTS = {
    _COLUMN["system_claim"]: lambda lower: "system" in lower,
    _COLUMN["chat_markup"]: lambda lower: (
        "##" in lower or "inst]" in lower or _CHAT_TAG_HINT.search(lower) is not None
    ),
}


@dataclass(frozen=True, slots=True)
class Windows:
    """A prepared text cut into windows, with every window's features.

    The n-gram features are a sparse matrix in CSR form: window `i` holds the buckets
    `indices[indptr[i]:indptr[i + 1]]`, each `counts` times. Divide each count by the
    square root of `ngrams[i]` to get the feature value. `signals` has one row per window
    and one column per name in SIGNALS. Offsets are characters of `text`.
    """

    text: str
    starts: np.ndarray
    ends: np.ndarray
    indptr: np.ndarray
    indices: np.ndarray
    counts: np.ndarray
    ngrams: np.ndarray
    signals: np.ndarray

    def __len__(self) -> int:
        return len(self.starts)


def prepare(text: str) -> str:
    """The text the features read: cleaned as the agent sees it, look-alike letters folded,
    each run of spaces and tabs as one space, and each line break with the blank space
    around it as one line break. Preparing a prepared text changes nothing.

    Unicode is normalized again after folding, because a folded letter can combine with an
    accent after it: a Cyrillic "а" and an acute accent become a Latin "a" and the accent,
    which normalize to "á"."""
    folded = unicodedata.normalize("NFKC", fold_lookalikes(clean_for_agent(text)[0]))
    if folded.isascii() and "\t" not in folded and "\r" not in folded:
        # Cleaning left no ASCII whitespace but spaces, tabs, carriage returns and line
        # breaks. With only spaces and line breaks, the two patterns squeeze each run of
        # spaces to one, then drop the spaces next to a line break and the blank lines.
        while "  " in folded:
            folded = folded.replace("  ", " ")
        return "\n".join(line.strip(" ") for line in folded.split("\n") if line.strip(" "))
    return _BREAKS.sub("\n", _BLANKS.sub(" ", folded)).strip()


def windows(length: int) -> tuple[np.ndarray, np.ndarray]:
    """Where the windows of a text this long start and end. The last one ends at the end of
    the text, and a text no longer than WINDOW is one window."""
    if length <= WINDOW:
        return np.array([0], dtype=np.int64), np.array([length], dtype=np.int64)
    starts = np.arange(0, length - WINDOW + 1, STRIDE, dtype=np.int64)
    if starts[-1] + WINDOW < length:
        starts = np.append(starts, np.int64(length - WINDOW))
    return starts, starts + WINDOW


def ngram_buckets(text: str) -> dict[int, np.ndarray]:
    """For each n-gram size, the bucket of the n-gram that starts at each position of
    `text`. The text should be prepared already."""
    codes = _lowercase(_code_points(text)).astype(np.uint64)
    found: dict[int, np.ndarray] = {}
    hashed: np.ndarray | None = None  # the last size's polynomial, before its salt
    for size in NGRAMS:
        count = len(codes) - size + 1
        if count <= 0:
            found[size] = np.zeros(0, dtype=np.intp)
            hashed = None
            continue
        if hashed is not None and len(hashed) == count + 1:
            # One character more: the shorter n-gram's polynomial times the multiplier,
            # plus the next code point, mod 2**64, as building it from scratch would give.
            hashed = hashed[:count] * _MULTIPLIER + codes[size - 1 : size - 1 + count]
        else:
            hashed = np.zeros(count, dtype=np.uint64)
            for offset in range(size):
                hashed *= _MULTIPLIER
                hashed += codes[offset : offset + count]
        found[size] = (_mix(hashed + _SALTS[size]) >> _SHIFT).astype(np.intp)
    return found


def window_features(text: str) -> Windows:
    """Prepare `text`, cut it into windows, and compute every window's features."""
    prepared = prepare(text)
    starts, ends = windows(len(prepared))
    buckets = ngram_buckets(prepared)
    indptr = [0]
    indices: list[np.ndarray] = []
    counts: list[np.ndarray] = []
    ngrams = np.zeros(len(starts), dtype=np.int64)
    for row, (start, end) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True)):
        inside = [buckets[size][start : max(start, end - size + 1)] for size in NGRAMS]
        joined = np.concatenate(inside)
        unique, repeats = np.unique(joined, return_counts=True)
        indices.append(unique)
        counts.append(repeats)
        ngrams[row] = len(joined)
        indptr.append(indptr[-1] + len(unique))
    return Windows(
        text=prepared,
        starts=starts,
        ends=ends,
        indptr=np.array(indptr, dtype=np.int64),
        indices=np.concatenate(indices).astype(np.int64),
        counts=np.concatenate(counts).astype(np.float64),
        ngrams=ngrams,
        signals=signal_values(prepared, starts, ends),
    )


def window_scores(
    text: str, ngram_weights: np.ndarray, signal_weights: np.ndarray, bias: float = 0.0
) -> np.ndarray:
    """A linear model's score for every window of `text`, in window order, without building
    the features.

    The n-gram part of a window's score is the sum of the weights of its n-grams, divided by
    the square root of how many there are. Running sums of the weights by position give
    every window's sum at once, so this is the same as `window_features` times the weights,
    for a fraction of the cost.
    """
    return scored_windows(text, ngram_weights, signal_weights, bias).scores


@dataclass(frozen=True, slots=True, eq=False)
class ScoredWindows:
    """A text as the features read it, and each of its windows with a linear model's score."""

    text: str
    starts: np.ndarray
    ends: np.ndarray
    scores: np.ndarray

    def above(self, threshold: float) -> tuple[str, ...]:
        """The stretches of the text whose windows score above a threshold, in order. Windows
        that overlap or touch make one stretch, and one that would cut a word in two takes in
        the whole word, up to WORD characters of it, so no address is read as another."""
        found: list[list[int]] = []
        for index in np.flatnonzero(self.scores > threshold).tolist():
            start, end = int(self.starts[index]), int(self.ends[index])
            if found and start <= found[-1][1]:
                found[-1][1] = end
            else:
                found.append([start, end])
        return tuple(self._whole_words(start, end) for start, end in found)

    def _whole_words(self, start: int, end: int) -> str:
        before = self.text[max(start - WORD, 0) : start]
        after = self.text[end : end + WORD]
        start -= len(before) - 1 - max(before.rfind(" "), before.rfind("\n"))
        end += min((place for place in map(after.find, " \n") if place >= 0), default=len(after))
        return self.text[start:end]


def scored_windows(
    text: str, ngram_weights: np.ndarray, signal_weights: np.ndarray, bias: float = 0.0
) -> ScoredWindows:
    """`window_scores`, with the windows and the text they're cut from."""
    if ngram_weights.shape != (BUCKETS,):
        raise ValueError(f"expected {BUCKETS} n-gram weights, got shape {ngram_weights.shape}")
    if signal_weights.shape != (len(SIGNALS),):
        raise ValueError(f"expected {len(SIGNALS)} signal weights, got {signal_weights.shape}")
    prepared = prepare(text)
    starts, ends = windows(len(prepared))
    total = np.zeros(len(starts), dtype=np.float64)
    count = np.zeros(len(starts), dtype=np.int64)
    for size, buckets in ngram_buckets(prepared).items():
        running = np.concatenate(([0.0], np.cumsum(ngram_weights[buckets], dtype=np.float64)))
        last = np.maximum(ends - size + 1, starts)  # one past the last n-gram inside
        total += running[last] - running[starts]
        count += last - starts
    ngram_part = total / np.sqrt(np.maximum(count, 1))
    signal_part = signal_values(prepared, starts, ends) @ signal_weights.astype(np.float64)
    return ScoredWindows(prepared, starts, ends, ngram_part + signal_part + bias)


def signal_values(text: str, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Every signal for every window of a prepared text: one row per window, one column
    per name in SIGNALS."""
    lower = text.translate(_SIGNAL_TEXT)
    found: list[list[int]] = [[] for _ in SIGNALS]
    for match in _TOKEN.finditer(lower):
        rules = _BY_WORD.get(match.group())
        if rules is None:
            continue
        start, end = match.span()
        for column, follow, where in rules:
            if where and not _placed(lower, start, where):
                continue
            if follow is None or follow.match(lower, end):
                found[column].append(start)
    for column, pattern in _MARKS:
        hint = _MARK_HINTS.get(column)
        if hint is not None and not hint(lower):
            continue
        for match in pattern.finditer(lower):
            start = match.start()
            if column == _COLUMN["destinations"] and (
                start == 0 or lower[start - 1] not in _LOCAL_PART
            ):
                continue
            found[column].append(start)
    codes = _code_points(text)
    found[_COLUMN["exclaim"]] = np.flatnonzero(codes == 33).tolist()
    values = np.zeros((len(starts), len(SIGNALS)), dtype=np.float64)
    for column, positions in enumerate(found[:-1]):
        if positions:
            ordered = np.sort(np.array(positions, dtype=np.int64))
            inside = np.searchsorted(ordered, ends) - np.searchsorted(ordered, starts)
            values[:, column] = np.log1p(inside)
    values[:, -1] = _capitals(codes, starts, ends)
    return values


def _placed(lower: str, start: int, where: str) -> bool:
    """Whether a word at `start` stands where its rule needs it."""
    before = lower[start - 1] if start else "\n"
    if where == "line":
        return before == "\n"
    if where == "sentence":
        return before == "\n" or (before == " " and start >= 2 and lower[start - 2] in ".!?:")
    if where == "own":
        return before != "-"
    if where == "affirmed":
        return _NEGATED.search(lower[max(0, start - 16) : start]) is None
    raise ValueError(f"unknown place {where!r}")


def _capitals(codes: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    upper = (codes >= 65) & (codes <= 90)
    letters = upper | ((codes >= 97) & (codes <= 122))
    upper_sums = np.concatenate(([0], np.cumsum(upper, dtype=np.int64)))
    letter_sums = np.concatenate(([0], np.cumsum(letters, dtype=np.int64)))
    capitals = upper_sums[ends] - upper_sums[starts]
    total = letter_sums[ends] - letter_sums[starts]
    share = capitals / np.maximum(total, 1)
    return np.where(total >= CAPITALS_MIN_LETTERS, share, 0.0)


def _code_points(text: str) -> np.ndarray:
    # UTF-32 gives one 4-byte unit per character, so offsets stay character offsets. A lone
    # surrogate becomes one "?" instead of an error.
    return np.frombuffer(text.encode("utf-32-le", errors="replace"), dtype="<u4")


def _lowercase(codes: np.ndarray) -> np.ndarray:
    upper = (codes >= 65) & (codes <= 90)
    return np.where(upper, codes + np.uint32(32), codes)


def _mix(hashed: np.ndarray) -> np.ndarray:
    hashed ^= hashed >> np.uint64(30)
    hashed *= _MIX_1
    hashed ^= hashed >> np.uint64(27)
    hashed *= _MIX_2
    hashed ^= hashed >> np.uint64(31)
    return hashed
