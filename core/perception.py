"""What is known about a message before, or without, the model's reading.

Social meaning comes only from the reading (``core/appraisal.py``). This module
holds the language-independent pieces around it: the observation that stands in
when no reading exists, and the verbatim-quotation check that ties a claimed
span to what was actually written. It matches no vocabulary in any language,
confers no permission, prescribes no stance and cannot change personality.
"""

from __future__ import annotations

import unicodedata
from typing import Iterable

from core.willingness import Evidence, Perception, RequestComponent

UNREAD_REF = "reading:unavailable"
# Orthography, not vocabulary: code points of characters that only stretch a
# written word (tatweel and its N'Ko counterpart), and quotation marks that
# Unicode does not class as opening or closing quotes.
_EXTENDERS = (0x0640, 0x07FA)
_QUOTE_MARKS = "\"'`\u2032\u2033\u201a\u201e\u300c\u300d\u300e\u300f\u301d\u301e\u301f"
# Code-point ranges of marks that are optional in ordinary writing: the pointing
# of Hebrew, Arabic and Syriac, which the same text is commonly written without.
# Vowel signs that spell a word, as in Indic or South-East Asian scripts, are
# not here: dropping them would make different words compare equal.
_OPTIONAL_POINTING = ((0x0591, 0x05C7), (0x0610, 0x061A), (0x064B, 0x0652), (0x0656, 0x065F),
                      (0x0670, 0x0670), (0x06D6, 0x06ED), (0x0711, 0x0711), (0x0730, 0x074A),
                      (0x08D3, 0x08FF))
# Code-point ranges of scripts written without spaces between words.
_UNSPACED = ((0x0E00, 0x0EFF), (0x0F00, 0x0FFF), (0x1000, 0x109F), (0x1780, 0x17FF), (0x3040, 0x30FF),
             (0x31F0, 0x31FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x3FFFF))
# Code-point ranges of scripts that write short function words onto the word
# they go with (a conjunction, a preposition, a possessive): Hebrew and the
# Arabic script. A property of the writing system, not a list of particles.
_ATTACHING = ((0x0590, 0x05FF), (0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF))
MAX_ATTACHED = 2             # letters such a word may carry on an outer edge of a quotation
# Letters of those scripts that have their own shape at the end of a word, by
# code point: the five Hebrew final forms and the Arabic ta marbuta. With
# something attached after it, the same letter is written in its ordinary form.
_WORD_FINAL = {0x05DA: 0x05DB, 0x05DD: 0x05DE, 0x05DF: 0x05E0, 0x05E3: 0x05E4, 0x05E5: 0x05E6,
               0x0629: 0x062A}
MIN_QUOTATION = 3            # characters a quotation needs before it can back a claim
MIN_UNSPACED_QUOTATION = 2   # the same, where a script writes a word in one or two characters
# Marks that end a sentence, by code point: the full stop, question and
# exclamation marks of the Latin, Arabic, Indic, Ethiopic and Armenian scripts,
# and those of scripts written without spaces. Orthography, not vocabulary.
_SENTENCE_END = ".!?\u2026\u203c\u2047\u2048\u2049\u061f\u06d4\u0964\u0965\u1362\u0589"
_SENTENCE_END_UNSPACED = "\u3002\uff01\uff1f\uff61\uff0e"
# Marks that end a clause inside a sentence, in the same scripts: commas and
# semicolons. A colon introduces what follows it, so a label and the figure it
# announces stay one clause.
_CLAUSE_END = ",;\u060c\u061b\uff0c\uff1b\u3001"
UNSPACED_WORD = 0.5          # how much of a word one character of an unspaced script is
# Words in a row (see ``weight``) that a short account of a message shares with a part of it before it
# says that part again: in a part of ordinary length, and in a long text, which has most of the short
# runs of its language in it anyway. A text is long from about where the reader stops copying it whole.
SAID_AGAIN = 2
SAID_AGAIN_LONG = 4
LONG_TEXT = 40
# The marks that introduce what follows them, by code point. One stands after a written unit only
# when white space, the end of the text or a script written without spaces comes next; elsewhere
# it is part of what it joins.
_INTRODUCES = ":\uff1a"


def _within(char: str, ranges: tuple[tuple[int, int], ...]) -> bool:
    point = ord(char)
    return any(low <= point <= high for low, high in ranges)


def fold(text: str) -> str:
    """What a piece of writing has in common with every faithful copy of it.

    A copy can differ from its source in ways that carry no wording: letter
    case, composed or decomposed accents, invisible direction and joining
    marks, soft hyphens, stretched letters, optional pointing, runs of spaces,
    and which quotation marks or dashes were typed. Those are removed or
    unified. Everything that spells a word is kept, including accents and the
    vowel signs of scripts that write vowels as marks.
    """
    composed = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text or "").casefold())
    kept = []
    for char in composed:
        category = unicodedata.category(char)
        if category == "Cf" or ord(char) in _EXTENDERS or (category == "Mn" and _within(char, _OPTIONAL_POINTING)):
            continue
        if char.isspace():
            kept.append(" ")
        elif category in ("Pi", "Pf") or char in _QUOTE_MARKS:
            kept.append("'")
        elif category == "Pd":
            kept.append("-")
        else:
            kept.append(char)
    return " ".join("".join(kept).split())


def is_unspaced(token: str) -> bool:
    """A single character of a script that does not put spaces between words."""
    return bool(token) and _within(token[0], _UNSPACED)


def tokens(text: str) -> tuple[str, ...]:
    """The words of a piece of writing, as its script delimits them.

    Where a script separates words with spaces, a token is what stands between
    spaces, without the punctuation at its edges. Where it does not, each
    character (with its marks) is a token, so spacing that a copy adds or
    removes there makes no difference.
    """
    found: list[str] = []
    current: list[str] = []
    single = False

    def close() -> None:
        token = "".join(current)
        while token and unicodedata.category(token[0])[0] == "P":
            token = token[1:]
        while token and unicodedata.category(token[-1])[0] == "P":
            token = token[:-1]
        if token:
            found.append(token)
        current.clear()

    for char in fold(text):
        mark = unicodedata.category(char)[0] == "M"
        if char == " ":
            close()
            single = False
        elif _within(char, _UNSPACED) and not mark:
            close()
            current.append(char)
            single = True
        elif single and not mark:
            close()
            current.append(char)
            single = False
        else:
            current.append(char)
    close()
    return tuple(found)


def token_spans(text: str) -> tuple[tuple[str, int, int], ...]:
    """The words of a piece of writing, each with where it stands in the original.

    The same words as :func:`tokens`. Each comes with the character range it
    was read from: a word of a spaced script with its whole written word,
    punctuation at its edges included, and a character of an unspaced script
    with itself. Empty when the two cannot be lined up, which only unusual
    character sequences cause; a caller then has no place to point at.
    """
    text = text or ""
    placed: list[tuple[str, int, int]] = []
    index, size = 0, len(text)
    while index < size:
        if text[index].isspace():
            index += 1
            continue
        end = index
        while end < size and not text[end].isspace():
            end += 1
        words = tokens(text[index:end])
        pieces = [(word, index, end) for word in words]
        if len(words) > 1:
            # Several words written without a space between them: line each up
            # with its own character and the marks on it.
            single: list[tuple[str, int, int]] = []
            start = index
            while start < end:
                stop = start + 1
                while stop < end and unicodedata.category(text[stop])[0] == "M":
                    stop += 1
                single += [(word, start, stop) for word in tokens(text[start:stop])]
                start = stop
            if tuple(word for word, _, _ in single) == words:
                pieces = single
        placed += pieces
        index = end
    return tuple(placed) if tuple(word for word, _, _ in placed) == tokens(text) else ()


def _parts(word: str) -> list[str]:
    """A written word split at the punctuation and symbols inside it."""
    parts, current = [], []
    for char in word:
        if unicodedata.category(char)[0] in ("P", "S"):
            if current:
                parts.append("".join(current))
            current = []
        else:
            current.append(char)
    if current:
        parts.append("".join(current))
    return parts


def copy_spans(text: str) -> tuple[tuple[str, int, int], ...]:
    """The words of a piece of writing for telling a copy from its source, each with its place.

    Like :func:`token_spans`, but punctuation inside a written word separates
    too, so two words joined by dots, a dash or an ellipsis compare equal to
    the same two words with a space between them. A copy differs from its
    source in such marks without being anything else. Each part keeps the
    place of the written word it came from.
    """
    return tuple((part, start, end) for word, start, end in token_spans(text) for part in _parts(word))


def copy_words(text: str) -> tuple[str, ...]:
    """The words of :func:`copy_spans`, without their places."""
    return tuple(part for word in tokens(text) for part in _parts(word))


def retrieval_words(text: str) -> set[str]:
    """The words of a text that retrieval compares, in any script. No word list is involved.

    The words of :func:`tokens`. A single character is left out unless its
    script writes words without spaces, where one character can be a word.
    """
    return {token for token in tokens(text) if len(token) > 1 or is_unspaced(token)}


MIN_TELLING_TEXTS = 4   # fewer texts than this do not show which words are common among them


def telling(words: set[str], collection: Iterable[set[str]]) -> set[str]:
    """Those of ``words`` that tell the texts of a collection apart.

    A word that more than half of at least four texts contain says nothing
    about which of them a query is about. This takes the place of a list of
    function words, and holds for the function words of any language. With
    fewer texts nothing can be said about any word, and all of them count.
    """
    texts = list(collection)
    if len(texts) < MIN_TELLING_TEXTS:
        return set(words)
    return {word for word in words if 2 * sum(word in text for text in texts) <= len(texts)}


def weight(words: Iterable[str]) -> float:
    """How much writing a run of words is, comparably across scripts.

    A word of a spaced script counts one. Where a script writes no spaces each
    character is a token, and it takes about two of them to say what one word
    says, so each counts half.
    """
    return sum(UNSPACED_WORD if is_unspaced(word) else 1.0 for word in words)


def sentence_ranges(text: str) -> list[tuple[int, int]]:
    """The character ranges of a text's sentences, in order and without gaps.

    A sentence ends at a line break, at a sentence-ending mark of a spaced
    script that white space follows, and at a sentence-ending mark of an
    unspaced script wherever it stands. Each range runs up to the start of the
    next sentence, so joining the ranges gives the text back.
    """
    text = text or ""
    ranges: list[tuple[int, int]] = []
    start, index, size = 0, 0, len(text)
    while index < size:
        char = text[index]
        ends = char == "\n" or char in _SENTENCE_END_UNSPACED or (
            char in _SENTENCE_END and index + 1 < size and text[index + 1].isspace())
        index += 1
        if not ends:
            continue
        while index < size and unicodedata.category(text[index]) in ("Pe", "Pf") and char != "\n":
            index += 1   # a closing bracket or quotation mark belongs to the sentence it closes
        while index < size and text[index].isspace():
            index += 1
        if index > start:
            ranges.append((start, index))
        start = index
    if start < size:
        ranges.append((start, size))
    return ranges


def clause_ranges(text: str) -> list[tuple[int, int]]:
    """The character ranges of a text's clauses, in order and without gaps.

    A clause ends where a sentence ends, at a clause-ending mark of a spaced
    script that white space follows (so a decimal comma inside a figure ends
    nothing), and at a clause-ending mark of an unspaced script wherever it
    stands. Each range runs up to the start of the next clause.
    """
    text = text or ""
    ranges: list[tuple[int, int]] = []
    for first, last in sentence_ranges(text):
        start, index = first, first
        while index < last:
            char = text[index]
            ends = char in _CLAUSE_END and (ord(char) > 0x2E7F or (index + 1 < last and text[index + 1].isspace()))
            index += 1
            if not ends:
                continue
            while index < last and text[index].isspace():
                index += 1
            ranges.append((start, index))
            start = index
        if start < last:
            ranges.append((start, last))
    return ranges


def _attaches(char: str) -> bool:
    return unicodedata.category(char)[0] == "L" and _within(char, _ATTACHING)


def _same_word(quoted: str, written: str, *, leading: bool, trailing: bool) -> bool:
    """Whether a quoted word is the written word, allowing for what its script attaches.

    In Hebrew and the Arabic script the written word may carry up to
    :data:`MAX_ATTACHED` extra letters before it (``leading``) or after it
    (``trailing``). Everywhere else, and for a one-letter quotation, the two
    must be identical. Which letters those are is never looked at.
    """
    if quoted == written:
        return True
    extra = len(written) - len(quoted)
    if extra <= 0 or len(quoted) < 2:
        return False
    for before in range((MAX_ATTACHED if leading else 0) + 1):
        after = extra - before
        if not 0 <= after <= (MAX_ATTACHED if trailing else 0):
            continue
        # A letter that ends the quoted word stands inside the written one.
        inside = quoted[:-1] + chr(_WORD_FINAL.get(ord(quoted[-1]), ord(quoted[-1]))) if after else quoted
        if written[before:before + len(quoted)] not in (quoted, inside):
            continue
        added = written[:before] + written[before + len(quoted):]
        joined = (quoted[0] if before else "") + (quoted[-1] if after else "")
        if all(_attaches(char) for char in added + joined):
            return True
    return False


def _run_in(needle: tuple[str, ...], haystack: tuple[str, ...]) -> bool:
    """A contiguous run of whole words; only the run's outer edges may carry attached letters."""
    size = len(needle)
    return bool(size) and any(
        all(_same_word(needle[index], haystack[start + index], leading=index == 0, trailing=index == size - 1)
            for index in range(size))
        for start in range(len(haystack) - size + 1))


def quoted_run(span: str, text: str) -> tuple[str, ...] | None:
    """The text's own words that a quotation resolves to: the first run it matches, or None.

    Two quotations of one passage resolve to the same run however each was
    typed (case, pointing, punctuation, an attached letter at an edge), so the
    run, not the quoted string, says whether a passage was quoted before.
    """
    needle, haystack = tokens(span), tokens(text)
    size = len(needle)
    if not size:
        return None
    for start in range(len(haystack) - size + 1):
        if all(_same_word(needle[index], haystack[start + index], leading=index == 0, trailing=index == size - 1)
               for index in range(size)):
            return haystack[start:start + size]
    return None


def quoted_in(span: str, text: str) -> bool:
    """Whether ``span`` is a verbatim part of ``text``: the same whole words, in a row."""
    return _run_in(tokens(span), tokens(text))


def copied_from(words: str, text: str) -> bool:
    """Whether a piece of writing says nothing but a stretch of ``text``, however it is punctuated.

    What :func:`quoted_in` tells, and also where there is no word to compare: a
    message that is a question mark is copied by the same question mark.
    """
    return quoted_in(words, text) or bool(words.strip()) and fold(words) == fold(text)


def says_again(account: str, part: str, told: Iterable[str] = ()) -> bool:
    """Whether a short account of a message says something of one part of it in that part's own words.

    A few words in a row are enough (:data:`SAID_AGAIN`), and so is half of the words of the shorter
    of the two in any order: a request of two words has no longer run to share. A long text is held
    to its longer runs alone. What the texts in ``told`` say as well counts for nothing. Only the
    same words are found, never the same thing put in other words or in another language.
    """
    said, words = copy_words(account), copy_words(part)
    known = [copy_words(text) for text in told]
    long = weight(words) > LONG_TEXT
    least = SAID_AGAIN_LONG if long else SAID_AGAIN

    def is_told(run: tuple[str, ...]) -> bool:
        return any(_run_in(run, text) for text in known)

    for start in range(len(said)):
        run = next((said[start:end] for end in range(start + 1, len(said) + 1) if weight(said[start:end]) >= least), ())
        if _run_in(run, words) and not is_told(run):
            return True
    if long:
        return False
    own, others = ({word for word in side if not is_told((word,))} for side in (said, words))
    shared = weight(word for word in own if _run_in((word,), words))
    return 0 < min(weight(own), weight(others)) <= 2 * shared


def _in_a_word(text: str, index: int) -> bool:
    """Whether the characters on both sides of a place belong to one word of a script written with spaces."""
    return 0 < index < len(text) and all(
        unicodedata.category(char)[0] in "LMN" and not is_unspaced(char) for char in text[index - 1:index + 1])


def stands_in(span: str, text: str) -> bool:
    """Whether a text holds this stretch of writing, however short it is.

    A copy of whole words (:func:`copied_from`), or the same characters in a row
    where the stretch begins or ends at a mark written between two words with no
    space, as a dash can be. It never begins or ends inside a run of letters.
    Punctuation alone is no such stretch: a full stop stands in almost any text.
    """
    if all(unicodedata.category(char)[0] in "PZ" for char in fold(span)):
        return False
    if copied_from(span, text):
        return True
    span, text = fold(span), fold(text)
    places = (index for index in range(len(text) - len(span) + 1) if text.startswith(span, index))
    return any(not _in_a_word(text, start) and not _in_a_word(text, start + len(span)) for start in places)


def backs_claim(span: str, text: str) -> bool:
    """Whether ``span`` is a quotation of ``text`` that can carry a claim about it.

    It must be a verbatim part of the text and say something: at least three
    characters, or two where the script writes words without spaces, unless
    it is the entire text.
    """
    quoted, whole = tokens(span), tokens(text)
    if not _run_in(quoted, whole):
        return False
    if all(is_unspaced(token) for token in quoted):
        return len(quoted) >= MIN_UNSPACED_QUOTATION or quoted == whole
    return sum(1 if is_unspaced(token) else len(token) for token in quoted) >= MIN_QUOTATION or quoted == whole


def locate(span: str, text: str) -> tuple[int, int] | None:
    """Where a verbatim part stands in a text: the character range of its first occurrence.

    The range covers the whole written words the quotation runs over. None
    when ``span`` is not a verbatim part of ``text`` (see :func:`quoted_in`).
    """
    span, text = (span or "").strip(), text or ""
    if not span:
        return None
    exact = text.find(span)
    if exact >= 0:
        return exact, exact + len(span)
    needle, placed = tokens(span), token_spans(text)
    size = len(needle)
    if not size:
        return None
    for start in range(len(placed) - size + 1):
        if all(_same_word(needle[index], placed[start + index][0], leading=index == 0, trailing=index == size - 1)
               for index in range(size)):
            return placed[start][1], placed[start + size - 1][2]
    return None


def _meet(one: tuple[str, ...], other: tuple[str, ...]) -> bool:
    """Whether one run of words holds the other, or ends with the words the other begins with."""
    return _run_in(one, other) or _run_in(other, one) or any(
        one[-size:] == other[:size] or other[-size:] == one[:size]
        for size in range(1, min(len(one), len(other))))


_TAKEN = "\ue000"    # stands in a copy of a text for each character that belongs to another part of it


def own_words(span: str, others: Iterable[str], text: str = "") -> str | None:
    """What one part of a message says in words that belong to none of these other parts.

    ``span`` itself when it stands apart from all of them in ``text``. Where it
    overlaps one, the stretch they share is left out, and nothing (an empty
    text) may be left. None when it cannot be told: a part stands nowhere in the
    text, or ``span`` stands apart and still repeats what another part says.
    Without the text the words alone are compared, and a part that meets another
    has nothing that is known to be its own.
    """
    others = tuple(others)
    if not all(other.strip() for other in others):
        return None
    if not text:
        return "" if any(_meet(tokens(span), tokens(other)) for other in others) else span
    place, taken = locate(span, text), [locate(other, text) for other in others]
    if place is None or None in taken:
        return None
    rest = text
    for start, end in taken:
        rest = rest[:start] + _TAKEN * (end - start) + rest[end:]
    apart = locate(span, rest) is not None
    own = span if apart else " \u2026 ".join(
        piece.strip() for piece in rest[place[0]:place[1]].split(_TAKEN) if tokens(piece))
    if any(quoted_in(other, own) for other in others):
        return None if apart else ""
    return own


def _composed(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


MAX_PLACES = 64     # occurrences of one value looked at in one text
_JOINER = 0x200D    # zero width joiner: what follows it is part of the character before it


def _inside_character(text: str, index: int) -> bool:
    """Whether ``index`` falls inside one written character instead of between two.

    A character is its base together with the marks that complete it, and
    whatever a joiner ties to it. A cut before such a mark, or at a joiner,
    takes a different character than the one that was written.
    """
    if index >= len(text):
        return False
    if unicodedata.category(text[index])[0] == "M" or ord(text[index]) == _JOINER:
        return True
    return index > 0 and ord(text[index - 1]) == _JOINER


def _closes_or_quotes(char: str, *, after: bool) -> bool:
    """Whether a character next to a written unit is punctuation around it, and no part of it.

    Quotation marks and brackets stand around a unit on either side. A mark
    that ends a sentence or a clause stands after one, never before it: the
    same full stop before a name is the first character of that name. Every
    other punctuation mark or symbol belongs to the unit it touches: a slash,
    a tilde, an asterisk, a hyphen, an at sign, an equals sign.
    """
    if unicodedata.category(char) in ("Ps", "Pe", "Pi", "Pf") or char in _QUOTE_MARKS:
        return True
    return after and (char in _SENTENCE_END or char in _SENTENCE_END_UNSPACED or char in _CLAUSE_END)


def _ends_unit(text: str, index: int, step: int) -> bool:
    """Whether nothing of a longer written unit lies beyond ``index``, looking toward ``step``.

    From the edge outward, up to white space or the end of the text, there may
    be only punctuation that stands around a unit (:func:`_closes_or_quotes`),
    a colon that white space follows, and invisible format characters. A
    letter, a digit, a mark, or any other
    punctuation or symbol there means the edge cuts through something longer:
    a file name with a further extension, a path with more in front of it, an
    address with more to it, a pattern, a word. A character of a script
    written without spaces ends the unit as white space does, since such a
    script puts no space between a word and its neighbour.
    """
    position = index if step > 0 else index - 1
    while 0 <= position < len(text):
        char = text[position]
        if char.isspace() or _within(char, _UNSPACED):
            return True
        if step > 0 and char in _INTRODUCES:
            # A colon that introduces what follows ends the unit; one that joins two things is inside it.
            following = text[position + 1:position + 2]
            return not following or following.isspace() or _within(following, _UNSPACED)
        if unicodedata.category(char) != "Cf" and not _closes_or_quotes(char, after=step > 0):
            return False
        position += step
    return True


def _opens_unit(text: str, start: int) -> bool:
    return (start < len(text) and not _inside_character(text, start)
            and (text[start].isspace() or _ends_unit(text, start, -1)))


def _closes_unit(text: str, end: int) -> bool:
    return 0 < end <= len(text) and not _inside_character(text, end) and (
        text[end - 1].isspace() or _ends_unit(text, end, 1))


def _places(value: str, text: str) -> list[tuple[int, int]]:
    """Where ``value`` stands in ``text``, as character ranges of the text itself.

    Character for character first. Then by canonical composition, which changes
    how a character is encoded and never which character it is; such a place
    is mapped back to the text's own code points.
    """
    places: list[tuple[int, int]] = []
    start = text.find(value)
    while start >= 0 and len(places) < MAX_PLACES:
        places.append((start, start + len(value)))
        start = text.find(value, start + 1)
    whole, target = _composed(text), _composed(value)
    if (whole == text and target == value) or not target:
        return places

    def boundary(length: int) -> int:
        """The last index of ``text`` whose prefix composes to ``length`` characters."""
        low, high = 0, len(text)
        while low < high:
            middle = (low + high) // 2
            if len(_composed(text[:middle])) < length:
                low = middle + 1
            else:
                high = middle
        while low < len(text) and len(_composed(text[:low + 1])) == length:
            low += 1   # a combining mark belongs to the character it completes
        return low

    position = whole.find(target)
    while position >= 0 and len(places) < MAX_PLACES:
        place = ((position, position + len(target)) if whole == text
                 else (boundary(position), boundary(position + len(target))))
        if place not in places and _composed(text[place[0]:place[1]]) == target:
            places.append(place)
        position = whole.find(target, position + 1)
    return places


def written(value: str, text: str, *, low: int = 0, high: int | None = None) -> tuple[int, int] | None:
    """Where the person wrote ``value`` in ``text`` as a whole written unit, between ``low`` and ``high``.

    The range is of the text itself. None when the value does not stand there,
    stands there only as a piece of something longer, or would begin or end
    inside a character (see :func:`exact_part`).
    """
    if not isinstance(value, str) or not value or not isinstance(text, str):
        return None
    high = len(text) if high is None else high
    for start, end in _places(value, text):
        if low <= start and end <= high and _opens_unit(text, start) and _closes_unit(text, end):
            return start, end
    return None


def passage(first: str, last: str, text: str, *, low: int = 0, high: int | None = None) -> tuple[int, int] | None:
    """The one stretch of ``text`` that begins with ``first`` and ends with ``last``.

    A long value does not have to be copied whole: its first words and its last
    words say which stretch of the text it is. Each piece must be the person's
    own characters. The stretch begins where a written unit begins and ends
    where one ends, and ``first`` stands before ``last``. None when a piece is
    missing or when either stands in more than one place between ``low`` and
    ``high``: it then does not say which stretch is meant.
    """
    if not all(isinstance(item, str) and item for item in (first, last, text)):
        return None
    high = len(text) if high is None else high
    begins = [start for start, end in _places(first, text)
              if low <= start and end <= high and _opens_unit(text, start) and not _inside_character(text, end)]
    if len(begins) != 1:
        return None
    ends = [end for start, end in _places(last, text)
            if begins[0] <= start and end <= high and _closes_unit(text, end) and not _inside_character(text, start)]
    return (begins[0], ends[0]) if len(ends) == 1 else None


def exact_part(value: str, texts: Iterable[str]) -> str | None:
    """The person's own characters for a literal value, or None when they did not write it.

    A literal operand (a path, a command, an address, a query, text to store)
    is what the person typed. It must stand in one of ``texts`` character for
    character, as a whole written unit:

    * The one difference allowed is canonical Unicode composition. Nothing is
      folded: case, spacing, quotation marks, punctuation and compatibility
      forms all stay as written, because a command or a path altered in any of
      those is a different command or path.
    * It is not a piece of something longer. On each side, up to the next white
      space or the edge of the text, there may be only punctuation that stands
      around a unit: quotation marks and brackets on either side, and after
      it a mark that ends a sentence or a clause. A letter, a digit, a mark or
      any other punctuation or symbol there (a slash, a tilde, an asterisk, a
      hyphen, an at sign) is part of what the person wrote, so the value was
      cut out of it. A script written without spaces is taken as it writes:
      one of its characters next to the value ends the value.
    * It does not begin or end inside a character: not on a combining mark, not
      before one, and not at a joiner.

    What is returned is the slice of the text itself, so that what is committed
    and executed is exactly what was written.
    """
    for text in texts:
        place = written(value, text)
        if place is not None:
            return text[place[0]:place[1]]
    return None


def grounded_role(component: RequestComponent, text: str, *, earlier: Iterable[str] = ()) -> bool:
    """A reported role stands when it quotes what the person actually wrote.

    The span must be a substantive verbatim part of this message, or of an
    earlier message from the same person that this one refers back to, and the
    requested identity must be part of that span. No pattern in any language is
    required.
    """
    span, identity = component.source_span, component.role_identity
    return bool(quoted_in(identity, span)
                and (backs_claim(span, text) or any(backs_claim(span, prior) for prior in earlier)))


def unread_observation(text: str, *, reason: str = "") -> tuple[Perception, tuple[RequestComponent, ...]]:
    """What is known without a reading: plain conversation of unknown meaning.

    One conversation component covers the whole message. Nothing is inferred
    about its target, intent, tone or requests, and the uncertainty is explicit.
    """
    note = reason or "No reading of this message is available"
    perception = Perception(uncertainty=0.9, evidence=(Evidence(UNREAD_REF, note, 0.0, "runtime"),))
    if not (text or "").strip():
        return perception, ()
    return perception, (RequestComponent(
        "c0", text, kind="conversation", user_value=0.5, effort=0.1, uncertainty=0.6,
        confidence=0.2, source_span=text, evidence_refs=(UNREAD_REF,)),)
