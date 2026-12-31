import difflib
import json
import re

from pathlib import Path

from ai.base_ai_service import BaseAIService
from ai.providers.ollama_provider import OllamaProvider

from scripture.segmenter import (
    split_sentences,
    build_word_segments
)


# `target_duration_seconds` is only a target for narration generation. Visual
# timing is derived from the narration that was actually generated.
#
# Each SnapGenAI clip carries one visual segment, and its length is the
# `duration_target` in config/ai_models.json (for example "10s"). The
# spoken-length ceiling used when cutting the narration is read from that
# setting by _duration_target_seconds() rather than hardcoded: the narration
# is cut into consecutive word chunks of up to duration_target x
# words_per_second words each (build_word_segments enforces the count), and
# a cut may fall mid-sentence or mid-quotation - always between words, so
# every word of the narration appears exactly once, in order. A short
# final fragment may be merged with or rebalanced against its predecessor
# to avoid a severely accelerated final clip. Only that ending can
# slightly exceed the normal word budget; narration is never padded.
# The default below is only the fallback used when that setting is
# missing or cannot be parsed.
DEFAULT_SECONDS_PER_VISUAL = 10
DEFAULT_WORDS_PER_SECOND = 2.9


def _duration_target_seconds(config):
    """
    Returns the SnapGenAI clip length in seconds, read from
    config/ai_models.json -> models.video_model.snapgenai (shared
    settings, e.g. "10s").

    The configured clip duration sets the normal spoken-length budget
    for each visual segment. The narration is divided into word chunks later,
    so a cut may fall mid-sentence. The value comes from configuration,
    never from a hardcoded constant;
    DEFAULT_SECONDS_PER_VISUAL is only the fallback used when the setting
    is missing or unparseable.
    """
    snapgenai = (
        config.get("ai_models", {})
        .get("models", {})
        .get("video_model", {})
        .get("snapgenai", {})
    )

    value = str(snapgenai.get("duration", "")).strip()

    match = re.fullmatch(
        r"(\d+(?:\.\d+)?)\s*s?",
        value,
        flags=re.IGNORECASE,
    )

    if match is None:

        return DEFAULT_SECONDS_PER_VISUAL

    seconds = float(match.group(1))

    if seconds <= 0:

        return DEFAULT_SECONDS_PER_VISUAL

    return seconds


def _words_per_second(config):
    """
    Returns the narrator's speaking rate, read from config/content.json ->
    content.content_generation.words_per_second.

    It lives in content.json with the rest of the narration settings, so
    there is one content config; DEFAULT_WORDS_PER_SECOND is only the
    fallback used when the setting is missing or unusable.
    """
    value = float(
        config.get("content", {})
        .get("content_generation", {})
        .get("words_per_second", DEFAULT_WORDS_PER_SECOND)
    )

    return max(
        value,
        0.1
    )


def _max_words_per_segment(config):
    """
    Returns the normal word budget for one narration segment.

    The word budget is duration_target x words_per_second. The narration
    is cut into chunks of this many words by build_word_segments, before
    the minor ending adjustment. It is also the budget the narration
    prompt tells the writer up front.

    Both inputs come from configuration, so the limit changes with the
    configured clip length or speaking rate instead of a hardcoded number.
    """
    return max(
        1,
        int(
            round(
                _words_per_second(config)
                * _duration_target_seconds(config)
            )
        ),
    )


class ContentGenerationError(
    RuntimeError
):

    pass


# The AI directs the episode; it does not author the Scripture.
#
# Visuals are directed ONE narration word-chunk at a time. Each focused
# call returns exactly one visual object for the assigned chunk, while
# adjacent narration and the source passage clarify its story context.
# response - the failure mode that collapsed an episode into a handful
# of repeated establishing shots that contradicted the narration around
# them. The narration itself is written by write_narration() under
# NARRATION_SCHEMA below, from the WEBC passage as its only source, so
# neither call gives the model anywhere to put invented Scripture.
VISUAL_SCHEMA = {
    "type": "object",
    "properties": {
        "visual_direction": {"type": "string"},
        "search_query": {"type": "string"},
    },
    "required": ["visual_direction", "search_query"],
}


# The metadata schema: the episode title, summary, and mood, generated
# after the visuals are written. The title and summary then receive one
# independent review call with separate verdicts, followed by targeted
# repair and re-review when either field fails. A deterministic summary
# completeness guard prevents visibly truncated summaries without imposing
# a word, character, or sentence-count limit.
METADATA_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string", "maxLength": 90},
        "summary": {"type": "string"},
        "mood": {"type": "string"},
    },
    "required": ["title", "summary", "mood"],
}


METADATA_VERIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "title_passes": {"type": "boolean"},
        "title_issues": {"type": "string"},
        "summary_passes": {"type": "boolean"},
        "summary_issues": {"type": "string"},
        "summary_attribution_passes": {"type": "boolean"},
        "summary_attribution_issues": {"type": "string"},
    },
    "required": [
        "title_passes",
        "title_issues",
        "summary_passes",
        "summary_issues",
        "summary_attribution_passes",
        "summary_attribution_issues",
    ],
}


# The final whole-episode gate is intentionally conservative. A candidate
# rejection is never sufficient by itself: every issue must cite text that
# actually appears in the episode and survive a separate materiality review.
EPISODE_QUALITY_REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "passes": {"type": "boolean"},
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "area": {"type": "string"},
                    "evidence": {"type": "string"},
                    "material_impact": {"type": "string"},
                    "required_change": {"type": "string"},
                },
                "required": [
                    "area",
                    "evidence",
                    "material_impact",
                    "required_change",
                ],
            },
        },
    },
    "required": ["passes", "issues"],
}


EPISODE_QUALITY_CONFIRMATION_SCHEMA = {
    "type": "object",
    "properties": {
        "confirmed": {"type": "boolean"},
        "evidence": {"type": "string"},
        "materiality_reason": {"type": "string"},
    },
    "required": ["confirmed", "evidence", "materiality_reason"],
}


# The narration schema. One field, and it holds the finished telling -
# the model can return nothing else from this call, so there is no
# second field for stray Bible text or commentary to hide in.
NARRATION_SCHEMA = {
    "type": "object",
    "properties": {
        "narration": {
            "type": "string"
        }
    },
    "required": [
        "narration"
    ]
}


# The verification schemas. Each correctness pass answers ONE boolean
# question in structured form - "does this visual depict this exact
# sentence?" and "is this narration accurate to the passage?" - so
# generate() and write_narration() can judge and re-roll their own
# output instead of shipping whatever the first sample said. The
# reason/issues field carries WHY it failed, which becomes the feedback
# the re-roll is written against. A reply that cannot be parsed counts
# as a failure, never as a pass.
VISUAL_VERIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "has_concrete_action": {"type": "boolean"},
        "depicts_concrete_action": {"type": "boolean"},
        "aligned": {"type": "boolean"},
    },
    "required": [
        "reason",
        "has_concrete_action",
        "depicts_concrete_action",
        "aligned",
    ],
}


VISUAL_PAIRWISE_VERIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "pair_reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "left_segment_index": {"type": "integer"},
                    "right_segment_index": {"type": "integer"},
                    "left_visual_action": {"type": "string"},
                    "right_visual_action": {"type": "string"},
                    "left_visual_composition": {"type": "string"},
                    "right_visual_composition": {"type": "string"},
                    "narrated_beats_are_distinct": {"type": "boolean"},
                    "same_primary_action": {"type": "boolean"},
                    "same_primary_composition": {"type": "boolean"},
                    "same_primary_visual_template": {"type": "boolean"},
                    "camera_composition_changes": {"type": "boolean"},
                    "differences_only_setting_or_background": {"type": "boolean"},
                    "adds_meaningful_difference": {"type": "boolean"},
                    "materially_repetitive": {"type": "boolean"},
                    "issue": {"type": "string"},
                    "suggested_focus": {"type": "string"},
                },
                "required": [
                    "left_segment_index",
                    "right_segment_index",
                    "left_visual_action",
                    "right_visual_action",
                    "left_visual_composition",
                    "right_visual_composition",
                    "narrated_beats_are_distinct",
                    "same_primary_action",
                    "same_primary_composition",
                    "same_primary_visual_template",
                    "camera_composition_changes",
                    "differences_only_setting_or_background",
                    "adds_meaningful_difference",
                    "materially_repetitive",
                    "issue",
                    "suggested_focus",
                ],
            },
        },
    },
    "required": ["pair_reviews"],
}


VISUAL_SEQUENCE_VERIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "passes": {"type": "boolean"},
        "segment_reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "segment_index": {"type": "integer"},
                    "narrated_beat": {"type": "string"},
                    "depicted_beat": {"type": "string"},
                    "beat_is_represented": {"type": "boolean"},
                    "materially_repetitive": {"type": "boolean"},
                    "issue": {"type": "string"},
                    "suggested_focus": {"type": "string"},
                },
                "required": [
                    "segment_index",
                    "narrated_beat",
                    "depicted_beat",
                    "beat_is_represented",
                    "materially_repetitive",
                    "issue",
                    "suggested_focus",
                ],
            },
        },
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "segment_index": {"type": "integer"},
                    "issue": {"type": "string"},
                    "suggested_focus": {"type": "string"},
                },
                "required": ["segment_index", "issue", "suggested_focus"],
            },
        },
    },
    "required": ["passes", "segment_reviews", "findings"],
}


NARRATION_VERIFICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "accurate": {"type": "boolean"},
        "issues": {"type": "string"},
        "findings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_evidence": {"type": "string"},
                    "narration_evidence": {"type": "string"},
                    "kind": {"type": "string", "enum": ["missing", "changed"]},
                    "issue": {"type": "string"},
                },
                "required": ["source_evidence", "narration_evidence", "kind", "issue"],
            },
        },
    },
    "required": ["accurate", "issues", "findings"],
}


# Read the source without a candidate narration to avoid anchoring source
# interpretation on a generated mistake. Notes are advisory, not Scripture.
NARRATION_SOURCE_SCHEMA = {
    "type": "object",
    "properties": {
        "source_checks": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "evidence": {"type": "string"},
                    "interpretation": {"type": "string"},
                },
                "required": ["evidence", "interpretation"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["source_checks"],
    "additionalProperties": False,
}


# The accuracy review must explicitly compare actual identities, not labels.
# The coverage review uses NARRATION_VERIFICATION_SCHEMA separately.
NARRATION_ACCURACY_SCHEMA = {
    "type": "object",
    "properties": {
        "accurate": {"type": "boolean"},
        "issues": {"type": "string"},
        "framing_issues": {"type": "string"},
        "actor_checks": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "event": {"type": "string"},
                    "source_actor": {"type": "string"},
                    "narration_actor": {"type": "string"},
                    "same_identity": {"type": "boolean"},
                },
                "required": ["event", "source_actor", "narration_actor", "same_identity"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["accurate", "issues", "framing_issues", "actor_checks"],
    "additionalProperties": False,
}


NARRATION_STORYTELLING_SCHEMA = {
    "type": "object",
    "properties": {
        "natural_delivery": {"type": "boolean"},
        "originality": {"type": "boolean"},
        "no_redundancy": {"type": "boolean"},
        "ending_assessment": {"type": "string"},
        "delivery_issues": {"type": "string"},
        "originality_issues": {"type": "string"},
        "redundancy_issues": {"type": "string"},
    },
    "required": [
        "natural_delivery", "originality", "no_redundancy", "ending_assessment",
        "delivery_issues", "originality_issues", "redundancy_issues",
    ],
    "additionalProperties": False,
}


# The narration is cut into visual segments BY STORY BEAT: consecutive
# narration units that form one coherent moment share one visual. The
# model returns which unit numbers (1..N) belong to each group, and the
# validation in _validate_grouping rejects any partition that omits,
# repeats, or reorders a unit - so narration coverage is guaranteed in
# code even though the choice of beats is the model's judgement.
SEGMENT_GROUPING_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "array",
                "items": {"type": "integer"},
            },
        },
    },
    "required": ["groups"],
    "additionalProperties": False,
}


# Commentary that has no place in spoken narration. Each phrase is
# something a model reaches for when it stops telling the passage and
# starts talking about it.
COMMENTARY_MARKERS = (
    "in this passage",
    "in this verse",
    "this passage tells",
    "this verse tells",
    "the bible tells us",
    "scripture tells us",
    "as we read in",
)

# Capitalised words that are only names sometimes. English opens a
# sentence with a capital, so "JESUS said" capitalises nothing useful;
# a word in this list therefore only counts as a name when the source
# also uses it mid-sentence, where the capital cannot be the reason.
SENTENCE_START_WORDS = frozenset(
    """
    a about after again against all also am an and another any anyone
    anything are as at away back be because been before being both but
    by came come could did do does doing down each either else even ever
    every everyone everything few for from further get gets go goes
    going got had has have he her here hers herself him himself his how
    however i if in into is it its itself just let like made make makes
    may me might more most much must my myself neither no nor not
    nothing now of off often on once one only or other others our ours
    ourselves out over own perhaps said same saw say says see seen
    shall she should since so some someone something still such sure
    than that the their theirs them themselves then there therefore
    these they thing things this those though through thus till to
    together toward under until up upon us very was we were what when
    where whether which while who whom whose why will with within
    without would yet you your yours yourself yourselves
    behold verily wherefore moreover yea hence indeed truly finally
    """.split()
)

# A name is compared with its possessive and hyphen tail removed, so
# "Isaac", "Isaac's" and "ISAAC" are all the same name.
NAME_TOKEN = re.compile(
    r"[A-Za-z][A-Za-z'’\-]*"
)

# Sentence punctuation: a capitalised word directly after one of these
# opens a sentence or a quotation, so its capital is not a name's.
SENTENCE_BOUNDARY = tuple(
    ".?!:;\"”'’()[]{}"
)


def _normalize_words(text):
    """
    Lower-cased words with the punctuation gone, for comparing a
    telling against its source without caring about case or stops.
    """
    return re.findall(
        r"[a-z0-9]+",
        str(text or "").lower()
    )


def normalize_typographic_punctuation(text):
    """Use curly apostrophes and quotation marks in generated display text.

    Straight ASCII quote delimiters are converted to typographic opening and
    closing marks. Apostrophes in contractions and possessives become U+2019.
    Existing curly marks are retained. Apply this only to generated episode
    fields; the authoritative ``source_text`` is deliberately left untouched.
    """
    value = str(text or "")
    if not value:
        return value

    output = []
    quote_stack = []

    def is_word(char):
        return bool(char) and char.isalnum()

    def opening_context(index):
        previous = value[index - 1] if index else ""
        following = value[index + 1] if index + 1 < len(value) else ""
        return (
            (not previous or previous.isspace() or previous in "([{—–:;,.!?")
            and bool(following)
            and not following.isspace()
        )

    def future_single_delimiters(index):
        """Count later standalone single marks, ignoring word apostrophes."""
        count = 0
        for future_index in range(index + 1, len(value)):
            char = value[future_index]
            if char not in ("'", "’"):
                continue
            previous = value[future_index - 1] if future_index else ""
            following = (
                value[future_index + 1]
                if future_index + 1 < len(value) else ""
            )
            if is_word(previous) and is_word(following):
                continue
            count += 1
        return count

    for index, char in enumerate(value):
        previous = value[index - 1] if index else ""
        following = value[index + 1] if index + 1 < len(value) else ""

        if char == '"':
            if quote_stack and quote_stack[-1] == "double":
                output.append("”")
                quote_stack.pop()
            else:
                output.append("“")
                quote_stack.append("double")
            continue

        if char == "“":
            output.append(char)
            quote_stack.append("double")
            continue

        if char == "”":
            output.append(char)
            if quote_stack and quote_stack[-1] == "double":
                quote_stack.pop()
            continue

        if char == "‘":
            output.append(char)
            quote_stack.append("single")
            continue

        if char in ("'", "’"):
            # Internal word marks are contractions or possessives.
            if is_word(previous) and is_word(following):
                output.append("’")
                continue

            if quote_stack and quote_stack[-1] == "single":
                # Preserve a possessive apostrophe inside a quoted phrase,
                # e.g. ‘Jesus’ mother’, when the final closer still follows.
                if (
                    is_word(previous)
                    and following.isspace()
                    and future_single_delimiters(index) == 1
                ):
                    output.append("’")
                else:
                    output.append("’")
                    quote_stack.pop()
                continue

            # A trailing mark after a word outside a quoted span is possessive.
            if is_word(previous):
                output.append("’")
                continue

            if opening_context(index):
                output.append("‘")
                quote_stack.append("single")
            else:
                output.append("’")
            continue

        output.append(char)

    return "".join(output)


def ensure_visual_style_prefix(text):
    """Ensure every generated visual prompt begins with the required style tag."""
    value = normalize_typographic_punctuation(str(text or "").strip())
    if not value:
        return value

    lowered = value.lower()
    if lowered.startswith("style: realistic."):
        return "Style: realistic." + value[len("Style: realistic."):]

    for prefix in ("style: realistic ", "style: realistic,", "style: realistic:"):
        if lowered.startswith(prefix):
            remainder = value[len("Style: realistic"):].lstrip(" .,:;-—–")
            return "Style: realistic. " + remainder if remainder else "Style: realistic."

    if lowered.startswith("realistic.") or lowered.startswith("realistic "):
        remainder = value[len("realistic"):].lstrip(" .,:;-—–")
        return "Style: realistic. " + remainder if remainder else "Style: realistic."

    return f"Style: realistic. {value}"


def repair_quote_spacing_and_terminal_punctuation(text):
    """Repair mechanical errors immediately outside balanced quote delimiters.

    Source quotation placeholders preserve WEBC wording and punctuation, but
    the model can append a redundant sentence stop after the inserted quote,
    or a nested closing mark can be attached to the next word (for example
    ``;’or``). This helper removes only the redundant outside mark and adds
    only the missing separator. It never changes quoted words or punctuation.
    """
    value = str(text or "")
    spans, _problems = _scan_quoted_spans(value)
    closing_positions = sorted(
        {end for _quoted, _start, end in spans},
        reverse=True,
    )

    for close_index in closing_positions:
        if close_index >= len(value):
            continue

        # A terminal mark already inside the quotation makes an immediately
        # following sentence mark redundant. Preserve the source punctuation.
        # The outer closer of nested speech can immediately follow another
        # balanced closer, e.g. .’”. Walk back through actual closing
        # delimiters, not apostrophes or arbitrary quote-like characters.
        previous_index = close_index - 1
        while previous_index in closing_positions:
            previous_index -= 1
        if previous_index >= 0 and value[previous_index] in ".?!":
            extra_index = close_index + 1
            if (
                extra_index < len(value)
                and value[extra_index] in ".?!"
                and (
                    extra_index + 1 == len(value)
                    or value[extra_index + 1].isspace()
                )
            ):
                value = value[:extra_index] + value[extra_index + 1:]

        # A closing quote must be separated from the next word. This repairs
        # source-edition spacing such as ;’or without touching either word.
        next_index = close_index + 1
        if next_index < len(value) and value[next_index].isalnum():
            value = value[:next_index] + " " + value[next_index:]

    return value


def normalize_generated_content_fields(content):
    """Normalize generated display text while preserving source_text exactly."""
    if not isinstance(content, dict):
        return content

    normalized = dict(content)
    for field in ("title", "summary", "narration"):
        value = normalized.get(field)
        if isinstance(value, str):
            value = normalize_typographic_punctuation(value)
            if field == "narration":
                value = repair_quote_spacing_and_terminal_punctuation(value)
            normalized[field] = value

    visuals = normalized.get("visuals")
    if isinstance(visuals, list):
        normalized_visuals = []
        for visual in visuals:
            if not isinstance(visual, dict):
                normalized_visuals.append(visual)
                continue
            item = dict(visual)
            # Sentence fragments are already cut from the fully normalized
            # narration. Reinterpreting their quote marks without the opening
            # context can turn a nested closing mark into an opening mark.
            value = item.get("search_query")
            if isinstance(value, str):
                item["search_query"] = normalize_typographic_punctuation(value)
            normalized_visuals.append(item)
        normalized["visuals"] = normalized_visuals

    return normalized


def _name_key(word):
    """
    The comparable form of a name: lower-cased, with any possessive or
    hyphenated tail dropped, so "Isaac's", "Isaac" and "ISAAC" all give
    "isaac".
    """
    head = re.split(
        r"[’'\-]",
        str(word or "")
    )[0]

    return re.sub(
        r"[^a-z]",
        "",
        head.lower()
    )


def source_names(text):
    """
    Every person, place, and title the passage names.

    A capitalised word that is not opening a sentence can only be a
    name ("...the father of Isaac", "...by Tamar"), and a word that
    keeps its capital everywhere it appears is a name even when it
    does open a sentence ("JESUS said" is still Jesus). Those names
    ARE much of the passage's content - in a genealogy they are the
    whole of it - so they are what the faithfulness check counts.
    """
    value = str(text or "")

    mid_sentence = set()

    for match in NAME_TOKEN.finditer(value):

        word = match.group(0)

        if len(word) < 3 or not word[:1].isupper():

            continue

        key = _name_key(word)

        if not key:

            continue

        before = value[:match.start()].rstrip()

        if before and before[-1] not in SENTENCE_BOUNDARY:

            mid_sentence.add(key)

    names = set(mid_sentence)

    # Seen only at the head of a sentence: still a name unless it is
    # ordinary English that merely starts sentences ("Behold").
    for match in NAME_TOKEN.finditer(value):

        word = match.group(0)

        if len(word) < 3 or not word[:1].isupper():

            continue

        key = _name_key(word)

        if key and key not in SENTENCE_START_WORDS:

            names.add(key)

    return names


# These checks are deliberately deterministic. The language-model verifier
# remains responsible for biblical meaning and completeness, but it must not
# be the only gate for errors that code can identify exactly.
_NON_PERSON_SOURCE_NAMES = frozenset({
    "behold", "christ", "come", "god", "holy", "israel", "lamb",
    "messiah", "rabbi", "son", "spirit", "teacher",
})

_SPEECH_PRONOUN_RE = re.compile(
    r"\b(?P<subject>he|she)\s+"
    r"(?:(?:quietly|softly|solemnly|immediately|then|again)\s+)?"
    r"(?P<verb>said|asked|replied|answered|declared|testified|spoke|"
    r"called|cried|shouted|whispered|told)\b",
    re.IGNORECASE,
)

_VISUAL_TEXT_STOP_WORDS = frozenset({
    "style", "realistic", "the", "and", "but", "with", "from", "into",
    "onto", "over", "under", "near", "beside", "while", "where", "when",
    "his", "her", "their", "they", "them", "him", "she", "he", "it",
    "this", "that", "these", "those", "was", "were", "are", "is", "be",
    "been", "being", "has", "have", "had", "for", "one", "two", "both",
    "simple", "modest", "ancient", "first", "century", "biblical", "period",
    "setting", "scene", "shot", "camera", "framing", "light", "soft", "warm",
    "golden", "morning", "early", "dawn", "afternoon", "quiet", "calm",
    "gentle", "reverent", "atmosphere", "shadow", "shadows", "around",
})


def _scan_quoted_spans(text, continuation_positions=None):
    """Return nested quoted spans and report genuinely unbalanced quotes.

    Quote style is intentionally flexible: straight, curly, single, and
    double marks are accepted at any nesting level. The checker enforces
    balanced, correctly paired marks, not typographic preferences. Apostrophes
    inside contractions and possessives are treated as ordinary characters.
    Only the source-continuation recovery path supplies continuation_positions;
    the default scan remains strict.
    """
    value = str(text or "")
    stack = []
    spans = []
    problems = []

    def add_closed_span(item, end_index):
        quoted = value[item["start"]:end_index].strip()
        if quoted:
            spans.append((quoted, item["start"], end_index))

    for index, char in enumerate(value):
        previous = value[index - 1] if index else ""
        following = value[index + 1] if index + 1 < len(value) else ""

        # Apostrophes inside words (didn't, Jesus's) are not delimiters.
        if char in ("'", "’") and previous.isalnum() and following.isalnum():
            continue

        # A trailing apostrophe after s can mark a possessive (the disciples'
        # boat, Moses' words). Outside a quoted span it is unambiguous when a
        # following word is present. Inside a single-quoted span, look for a
        # later matching closer: this distinguishes a possessive inside a
        # phrase such as ‘Jesus’ mother’ from a quote around one word ('Jesus').
        if (
            char in ("'", "’")
            and previous.lower() == "s"
            and previous.isalnum()
            and following.isspace()
            and re.match(r"\s+[A-Za-z0-9]", value[index + 1:])
        ):
            closes_active_single_quote = bool(
                stack and stack[-1]["closing"] == char
            )
            if not closes_active_single_quote:
                continue
            later_closer = value.find(char, index + 1)
            if later_closer >= 0 and re.search(
                r"[A-Za-z0-9]", value[index + 1:later_closer]
            ):
                continue

        if char in ("“", "‘"):
            # WEBC may reopen an ongoing speech at a paragraph boundary.
            # Passage retrieval and narration cleaning can flatten that boundary.
            # Record only a repeated opening after a paragraph/sentence break;
            # never manufacture a closing mark or relax the normal strict scan.
            if (
                continuation_positions is not None
                and char == "“"
                and stack and stack[-1]["opening"] == char
                and previous.isspace()
                and re.search(r"(?:[.!?][”’)]*\s+|\n[ \t]*)$", value[:index])
            ):
                continuation_positions.append(index)
                continue
            stack.append({
                "opening": char,
                "closing": {"“": "”", "‘": "’"}[char],
                "start": index + 1,
                "position": index,
            })
            continue

        if char == '"':
            if stack and stack[-1]["closing"] == '"':
                add_closed_span(stack.pop(), index)
            else:
                stack.append({
                    "opening": char,
                    "closing": char,
                    "start": index + 1,
                    "position": index,
                })
            continue

        if char == "'":
            if stack and stack[-1]["closing"] == "'":
                add_closed_span(stack.pop(), index)
            elif (not previous or previous.isspace() or previous in "([{—–:;,") and following and not following.isspace():
                stack.append({
                    "opening": char,
                    "closing": char,
                    "start": index + 1,
                    "position": index,
                })
            else:
                problems.append(
                    f"Unmatched or mis-nested apostrophe quotation mark at character {index}."
                )
            continue

        if char in ("”", "’"):
            if stack and stack[-1]["closing"] == char:
                add_closed_span(stack.pop(), index)
            else:
                problems.append(
                    f"Unmatched or mis-nested closing quotation mark {char!r} at character {index}."
                )

    for item in stack:
        problems.append(
            f"Unclosed quotation mark {item['opening']!r} at character {item['position']}."
        )

    spans.sort(key=lambda item: (item[1], -item[2]))
    return spans, problems


def _normalize_source_quote_continuations(source_text, narration=None):
    """Normalize source-boundary and paragraph quotation marks on working copies.

    Recover only when ignoring continuation marks yields balanced source
    quotations. For a generated narration, also require the affected quoted
    words and punctuation (including the continuation marks) to match an
    actual source speech, ignoring whitespace. Genuine unbalanced quotations
    and changed words remain subject to the existing strict checks.
    """
    source = str(source_text or "")
    # A selected passage may end inside a speech, after a complete sentence.
    # Recover only one outstanding outer double quote, with no other scanner
    # errors. This is a display boundary, not permission to add later words.
    # Keep the strict narration scanner unchanged.
    def close_selected_speech(text):
        _, errors = _scan_quoted_spans(text, [])
        if (len(errors) == 1
                and errors[0].startswith("Unclosed quotation mark '“' at character ")
                and re.search(r"[.!?][’')]*\s*$", text)):
            candidate = text.rstrip() + "”" + text[len(text.rstrip()):]
            if not _scan_quoted_spans(candidate, [])[1]:
                return candidate
        return text

    # A selected passage can also begin inside an earlier speech. Recover its
    # opening delimiter only if the resulting source is balanced (possibly
    # after closing a clipped ending and recognizing paragraph continuations).
    first_double = re.search(r'[“”"]', source)
    if first_double and first_double.group() == "”" and source[:first_double.start()].strip():
        leading = len(source) - len(source.lstrip())
        candidate = close_selected_speech(source[:leading] + "“" + source[leading:])
        if not _scan_quoted_spans(candidate, [])[1]:
            source = candidate
    source = close_selected_speech(source)
    value = source if narration is None else str(narration or "")
    if not _scan_quoted_spans(source)[1]:
        return value

    source_positions = []
    source_spans, problems = _scan_quoted_spans(source, source_positions)
    if problems or not source_positions:
        return value

    def without_continuations(text, positions):
        positions = set(positions)
        return "".join(char for index, char in enumerate(text) if index not in positions)

    if narration is None:
        return without_continuations(source, source_positions)
    if not _scan_quoted_spans(value)[1]:
        return value

    narration_positions = []
    narration_spans, problems = _scan_quoted_spans(value, narration_positions)
    if problems or not narration_positions:
        return value

    # Mark only recognized continuation positions for comparison, so an
    # ordinary nested quotation cannot be mistaken for a paragraph opener.
    def comparison_text(text, start, end, positions):
        positions = set(positions)
        return " ".join("".join(
            "\x00" if index in positions else text[index]
            for index in range(start, end)
        ).split())

    source_speeches = [
        comparison_text(source, start, end, source_positions)
        for _quoted, start, end in source_spans
        if any(start <= position < end for position in source_positions)
    ]
    for _quoted, start, end in narration_spans:
        if any(start <= position < end for position in narration_positions):
            quoted = comparison_text(value, start, end, narration_positions)
            if not any(quoted in speech for speech in source_speeches):
                return value

    return without_continuations(value, narration_positions)


def _source_quote_references(source_text):
    """Map numbered writer references to complete, outer source quotations."""
    source = _normalize_source_quote_continuations(source_text).strip()
    spans, problems = _scan_quoted_spans(source)
    if problems:
        return {}
    outer = [
        (start, end) for _quoted, start, end in spans
        if not any(other_start < start and other_end > end
                   for _other, other_start, other_end in spans)
    ]
    # Editorial glosses still use the existing manual quotation path.
    return {
        f"[QUOTE_{index}]": source[start - 1:end + 1]
        for index, (start, end) in enumerate(outer, 1)
        if not re.search(r"\(\s*which is\b[^)]*\)", source[start:end], re.IGNORECASE)
    }


def _masked_source_quote_retry(source_text):
    """Mask all complete outer source quotes for a reference-only retry.

    Return None when source boundaries are ambiguous or a quote cannot use the
    existing reference mechanism (e.g. an editorial gloss). Never guess a quote
    boundary or silently omit unmapped source speech.
    """
    source = _normalize_source_quote_continuations(source_text).strip()
    spans, problems = _scan_quoted_spans(source)
    refs = _source_quote_references(source)
    outer = [(start, end) for _, start, end in spans
             if not any(a < start and b > end for _, a, b in spans)]
    if problems or not refs or len(refs) != len(outer):
        return None
    masked = source
    for index, (start, end) in reversed(list(enumerate(outer, 1))):
        ref = f"[QUOTE_{index}]"
        if refs.get(ref) != source[start - 1:end + 1]:
            return None
        masked = masked[:start - 1] + ref + masked[end + 1:]
    return masked, refs


def _whole_source_speech(source_text):
    """Return a single quotation covering the entire selected source, or None."""
    masked = _masked_source_quote_retry(source_text)
    if masked and masked[0].strip() == "[QUOTE_1]":
        return masked[1]["[QUOTE_1]"]
    return None


def _plain_speech_attribution(value):
    """Only a short speaker name/role and a speech verb, not scene-setting."""
    value = normalize_typographic_punctuation(str(value or "")).strip()
    match = re.fullmatch(
        r"([A-Za-z]+(?:[’\-][A-Za-z]+)*(?: [A-Za-z]+(?:[’\-][A-Za-z]+)*){0,6}) "
        r"(?:said|spoke|prophesied|prayed|declared|answered|replied|taught|cried out):",
        value,
        re.IGNORECASE,
    )
    if not match:
        return None
    # A label may be a name or a short role (including 'of' or 'from'),
    # but must not encode an unverified temporal or situational claim.
    if re.search(r"\b(?:before|after|during|while|when|until|then|now|once|at|in|on|near|beside)\b",
                 match.group(1), re.IGNORECASE):
        return None
    return value


def _opening_continued_speech(source_text):
    """Return the exact leading speech and remaining source for a clipped opening.

    Only use the split when the existing source normalizer recovers a balanced
    initial quotation and there is subsequent source prose. Never guess a split
    in a malformed source or in a passage wholly consisting of speech.
    """
    raw = str(source_text or "").strip()
    first = re.search(r'[“”"]', raw)
    if not first or first.group() != "”" or not raw[:first.start()].strip():
        return None
    source = _normalize_source_quote_continuations(raw).strip()
    spans, errors = _scan_quoted_spans(source)
    if errors or not spans or not source.startswith("“"):
        return None
    _quoted, start, end = spans[0]
    tail = source[end + 1:].strip()
    if start != 1 or not tail or source[end] != "”":
        return None
    # Keep editorial glosses on the existing quotation path.
    if re.search(r"\(\s*which is\b[^)]*\)", source[:end + 1], re.IGNORECASE):
        return None
    return source[:end + 1], tail



def _narration_review_source(source_text):
    """Close a clipped speech introduction on the reviewer/writer working copy.

    The following speech is not part of this selection. Keep the event of
    speaking; do not manufacture its words or change the stored Scripture.
    """
    source = _normalize_source_quote_continuations(source_text).strip()
    return re.sub(
        r"\b(spoke|answered|replied|prophesied|declared|exclaimed|cried(?: out)?)\s*,\s*saying\s*[,;:]\s*$",
        r"\1.", source, flags=re.IGNORECASE,
    )


def _storytelling_prose_comparison(source_text, narration):
    """Isolate narrator prose without changing either original text.

    Use the existing strict span scanner, masking complete outer spans (and
    their nested quotations) on each side independently. Source boundary
    normalization is already used by the narration reviewers. Never guess
    boundaries in an unbalanced candidate.
    """
    source = _narration_review_source(source_text)
    candidate = str(narration or "").strip()

    def mask(text):
        spans, problems = _scan_quoted_spans(text)
        if problems:
            return None, False
        outer = [(start, end) for _, start, end in spans
                 if not any(a < start and b > end for _, a, b in spans)]
        for start, end in reversed(outer):
            text = text[:start - 1] + " [DIRECT SPEECH] " + text[end + 1:]
        return " ".join(text.split()), bool(outer)

    source_prose, source_has_quotes = mask(source)
    narration_prose, narration_has_quotes = mask(candidate)
    if (source_prose is None or narration_prose is None
            or not source_has_quotes or not narration_has_quotes):
        return None
    return source_prose, narration_prose


def _cited_quote_attribution_contexts(source_text, narration):
    """Align uniquely matching fulfilled-prophecy citations with their lead-ins.

    The quoted words alone do not establish who is speaking at this story
    moment. Keep the original introduction to each matching quote visible to
    the accuracy reviewer. Do not guess if a quotation has ambiguous matches.
    """
    def outer_contexts(text):
        spans, errors = _scan_quoted_spans(text)
        if errors:
            return []
        outer = [(quote, start, end) for quote, start, end in spans
                 if not any(a < start and b > end for _, a, b in spans)]
        previous_end = 0
        contexts = []
        for quote, start, end in outer:
            lead = text[previous_end:start - 1].strip()
            # Keep the two preceding sentences for attribution and antecedent.
            lead = " ".join(re.split(r"(?<=[.!?])\s+", lead)[-2:])
            contexts.append((tuple(_normalize_words(quote)), lead))
            previous_end = end + 1
        return contexts

    source = outer_contexts(_narration_review_source(source_text))
    # Only explicit fulfillment citations are in scope. Ordinary dialogue
    # and speech-only selections keep their existing verification path.
    citations = {
        words for words, lead in source
        if re.search(r"\bfulfill(?:ed|ment)\b", re.split(r"(?<=[.!?])\s+", lead)[-1], re.IGNORECASE)
        and re.search(r"\b(?:spoken|written|said)\s+(?:by|through)\b",
                      re.split(r"(?<=[.!?])\s+", lead)[-1], re.IGNORECASE)
    }
    if not citations:
        return []
    pairs = []
    for words, lead in outer_contexts(narration):
        if words not in citations:
            continue
        matches = [source_lead for source_words, source_lead in source
                   if source_words == words]
        if words and len(matches) == 1:
            pairs.append((matches[0], lead))
    return pairs


def _cited_prophecy_requotation_problem(contexts):
    """Reject a clearly invented in-scene recitation of an earlier citation.

    Narrow deterministic case: the source introduces fulfilled words spoken
    or written through/by an earlier speaker, while the candidate explicitly
    describes a fresh recitation and a scene-time cue immediately before
    those same words. Other attribution cases go to the accuracy reviewer.
    """
    for _source_lead, candidate_lead in contexts:
        introduction = re.split(r"(?<=[.!?])\s+", candidate_lead)[-1]
        # Look for an active new delivery, not a passive reference to words
        # quoted long ago or a transition to fulfillment of a written text.
        fresh_recitation = re.search(
            r"\b(?:said|spoke|declared|answered|replied)(?:\s+then)?\s*,?\s*"
            r"(?:quoting|reciting|repeating|reading)\b"
            r"|\bthen\s+(?:(?:he|she|they)\s+)?(?:quoted|recited|repeated|read)\b",
            introduction, re.IGNORECASE,
        )
        scene_time = re.search(
            r"\b(?:then|at that moment|as (?:he|she|they) (?:stood|sat|walked) there)\b",
            introduction, re.IGNORECASE,
        )
        # An explicit historical framing is not an in-scene recitation.
        historical = fresh_recitation and re.search(
            r"\b(?:long ago|formerly|previously|beforehand|earlier|had (?:spoken|said|written|quoted|recited))\b",
            introduction[:fresh_recitation.start()], re.IGNORECASE,
        )
        if fresh_recitation and scene_time and not historical:
            return (
                "The source introduces an earlier citation as fulfilled, not as a "
                "new recitation in the current scene. Remove the invented act of "
                "speaking and introduce the quotation as the earlier prophecy "
                "or testimony fulfilled by the event."
            )
    return ""


def _copied_narrative_prose_problem(source_text, narration):
    """Catch exact or near-verbatim read-throughs of substantial mixed prose.

    Mask protected dialogue before comparing words. Reject near-copies only
    when long, consecutive matches account for nearly all the narrator prose,
    not when a retelling merely uses familiar words or short source phrases.
    Speech-heavy selections and borderline cases stay with the existing reviewer.
    """
    prose = _storytelling_prose_comparison(source_text, narration)
    if prose is None:
        return ""
    source_words, candidate_words = (
        _normalize_words(value.replace("[DIRECT SPEECH]", ""))
        for value in prose
    )
    # Keep the existing substantial-narrator-material scope:
    # at least 40 words and 40% of the source.
    # Do not force a new telling around a passage made mostly of direct speech.
    if (len(source_words) < 40
            or len(source_words) * 5 < len(_normalize_words(source_text)) * 2):
        return ""
    if source_words == candidate_words:
        return (
            "The substantial unquoted narrative prose is identical to the "
            "source. Retell those events and transitions in natural spoken "
            "sentences, preserving every material event and exact quotation."
        )
    if candidate_words:
        # Long monotonic matching blocks distinguish near-verbatim clauses
        # from isolated shared vocabulary, names and ordinary attributions.
        copied = sum(block.size for block in difflib.SequenceMatcher(
            None, source_words, candidate_words, autojunk=False
        ).get_matching_blocks() if block.size >= 8)
        if copied * 100 >= len(source_words) * 85 and copied * 100 >= len(candidate_words) * 90:
            return (
                "The substantial unquoted narration is almost entirely copied "
                "in long consecutive source phrases. Retell the events in natural "
                "spoken sentences, not just with minor substitutions. Preserve "
                "every material event and exact quotation."
            )
    return ""


def _unqualified_ordinal_phrases(source, candidate):
    """Catch an obvious lost ordinal on an otherwise repeated source phrase.

    Limit this to narrator prose and an explicitly determined ordinal + word
    that is repeated without the ordinal. Allow alternative ordinal wording,
    numeric forms and plausible paraphrase signals; leave ambiguous cases,
    reworded nouns and other semantic distinctions to the existing reviewer.
    This is not a requirement to copy all source qualifiers literally.
    """
    prose = _storytelling_prose_comparison(source, candidate)
    if prose is not None:
        source, candidate = prose
    elif _scan_quoted_spans(source)[0]:
        # Avoid treating a paraphrased quotation as an unqualified prose fact.
        return []

    ordinals = ("first", "second", "third", "fourth", "fifth", "sixth",
                "seventh", "eighth", "ninth", "tenth")
    cardinals = ("one", "two", "three", "four", "five", "six", "seven",
                 "eight", "nine", "ten")
    words = set(_normalize_words(candidate))
    determiners = r"(?:the|a|an|this|that|his|her|their|our|your|its)"
    pattern = (rf"\b{determiners}\s+({'|'.join(ordinals)})\s+([a-z]+)\b")
    missing = []
    for match in re.finditer(pattern, source, flags=re.IGNORECASE):
        ordinal, head = (word.lower() for word in match.groups())
        # A different expression of the event is a semantic question, not
        # evidence of deletion. Skip determiners followed by a function word.
        if head in {"of", "to", "and", "or", "who", "that", "which", "in", "on",
                    "for", "was", "is", "at", "from", "with"}:
            continue
        if not re.search(rf"\b{determiners}\s+{re.escape(head)}\b",
                         candidate, flags=re.IGNORECASE):
            continue
        index = ordinals.index(ordinal)
        number = index + 1
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number, "th")
        equivalent = {ordinal, cardinals[index], str(number), f"{number}{suffix}"}
        if ordinal == "first":
            equivalent.update({"initial", "inaugural", "earliest", "original",
                               "opening", "beginning", "began", "started", "start",
                               "before", "previously", "never"})
        else:
            equivalent.update({"next", "again", "another", "following", "after",
                               "later", "subsequent", "last", "final", cardinals[index - 1]})
        # Be conservative: possible paraphrases anywhere in the narrator prose
        # defer the decision to the semantic reviewer rather than forcing wording.
        if not words.intersection(equivalent):
            missing.append(match.group(0))
    return list(dict.fromkeys(missing))


def _remaining_source_notes(source_notes, body_source):
    """Keep grounded interpretations of the remaining source, not the opening speech."""
    body_words = " " + " ".join(_normalize_words(body_source)) + " "
    lines = []
    for line in source_notes.splitlines():
        evidence, separator, _reading = line.partition(" | Reading: ")
        if not separator or not evidence.startswith("- Source: "):
            continue
        words = _normalize_words(evidence[len("- Source: "):])
        if words and (" " + " ".join(words) + " ") in body_words:
            lines.append(line)
    return "\n".join(lines)

def _terminal_quote_ending_problem(source_text, narration):
    """Enforce the ending contract when the last complete source quote is used.

    When the passage ends in direct speech and the telling reproduces that
    entire final quotation, no further source event remains to narrate after
    it. Put attribution/context before the speech and end with its last words.
    Conversely, a complete independent narrative sentence after the last quote
    must not disappear merely because the writer reached the last quotation.
    Leave partial sayings, ambiguous trailing attributions and semantic
    completeness of a nonempty narrative ending to the contextual reviewers.
    Never trim the narration automatically: regenerate with specific feedback.
    """
    source = _normalize_source_quote_continuations(source_text).strip()
    value = str(narration or "").strip()
    source_spans, source_problems = _scan_quoted_spans(source)
    narration_spans, narration_problems = _scan_quoted_spans(value)
    if source_problems or narration_problems:
        return ""

    # Identify the last outer quote independently of whether prose follows.
    outer = [(quoted, start, end) for quoted, start, end in source_spans
             if not any(a < start and b > end for _, a, b in source_spans)]
    if not outer:
        return ""
    terminal, _, source_end = outer[-1]
    source_tail = source[source_end + 1:].strip()
    ends_in_quote = not source_tail.strip(" .!?\t\r\n")
    if not ends_in_quote:
        # A postposed speech attribution, editorial gloss or unfinished
        # clause is not a separately established following narrative event.
        if (not re.match(r"[A-Z]", source_tail)
                or not re.search(r"[.!?][’”]*$", terminal)
                or not re.search(r"[.!?]$", source_tail)
                or _plain_speech_attribution(source_tail.rstrip(".!?") + ":")
                or re.fullmatch(
                    r"[^.!?]+?\b(?:said|asked|spoke|replied|answered|declared) "
                    r"(?:this|these (?:words|things)|to [^.!?]+)(?: to [^.!?]+)?[.!?]",
                    source_tail, re.IGNORECASE,
                )):
            return ""

    terminal_words = _normalize_words(terminal)
    for quoted, start, end in narration_spans:
        if _normalize_words(quoted) != terminal_words:
            continue
        if any(other_start < start and other_end > end
               for _, other_start, other_end in narration_spans):
            continue
        tail = value[end + 1:].strip()
        if not ends_in_quote and not _normalize_words(tail):
            return (
                "The narration stops at the last quotation, but the selected "
                "source continues with: " + repr(source_tail) + ". "
                "Retell the following narrative event(s) after the quotation; "
                "do not end at the last spoken words when the source continues."
            )
        if ends_in_quote and _normalize_words(tail):
            return (
                "The entire final source quotation has already been delivered, "
                "but the narration continues with: " + repr(tail) + ". "
                "End at the closing quotation. Remove the extra conclusion; "
                "place any necessary attribution or still-missing source context "
                "before the final speech. Preserve every distinct source beat "
                "and the full exact quotation."
            )
    return ""


def _closest_source_quote_excerpt(source_text, quoted_words):
    """Return the closest same-length source word window for actionable feedback."""
    source = str(source_text or "")
    token_matches = list(re.finditer(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*", source))
    flat_words = []
    flat_to_token = []
    for token_index, match in enumerate(token_matches):
        normalized = _normalize_words(match.group(0))
        for word in normalized:
            flat_words.append(word)
            flat_to_token.append(token_index)

    width = len(quoted_words)
    if not width or len(flat_words) < width:
        return ""

    best_start = None
    best_score = -1.0
    for start in range(len(flat_words) - width + 1):
        window = flat_words[start:start + width]
        score = difflib.SequenceMatcher(
            None, quoted_words, window, autojunk=False
        ).ratio()
        if score > best_score:
            best_score = score
            best_start = start
            if score == 1.0:
                break

    if best_start is None or best_score < 0.55:
        return ""

    first_token = flat_to_token[best_start]
    last_token = flat_to_token[best_start + width - 1]
    excerpt = source[
        token_matches[first_token].start():token_matches[last_token].end()
    ]
    return " ".join(excerpt.split())


def _quoted_source_sentence_boundaries(quoted_source_text):
    """Return word-index boundaries for complete sentences in a source quote."""
    value = str(quoted_source_text or "")
    tokens = list(re.finditer(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*", value))
    if not tokens:
        return set(), set(), []

    words = []
    token_word_ends = []
    for token in tokens:
        words.extend(_normalize_words(token.group(0)))
        token_word_ends.append(len(words))

    sentence_starts = {0}
    sentence_ends = set()
    for index in range(len(tokens) - 1):
        gap = value[tokens[index].end():tokens[index + 1].start()]
        # A sentence boundary must be terminal punctuation followed only by
        # optional closing punctuation/whitespace before the next source word.
        if re.search(r"[.!?](?:[\"'”’)]*)\s*$", gap):
            boundary = token_word_ends[index]
            sentence_ends.add(boundary)
            sentence_starts.add(boundary)

    sentence_ends.add(len(words))
    return sentence_starts, sentence_ends, words


def narration_quote_completeness_problems(source_text, narration):
    """Reject quoted fragments that cut through a sentence in source speech.

    A narration may select one or more complete sentences from a longer source
    speech, but it must not put a clipped phrase or half-sentence in quotation
    marks. The separate accuracy reviewer still decides whether the selected
    complete sentence(s) preserve the whole relevant saying. This conservative
    deterministic check only applies when the source itself marks the speech
    with quotation marks; otherwise it leaves the decision to the LLM reviewer.
    """
    source = _normalize_source_quote_continuations(source_text)
    source_spans, _source_structure_problems = _scan_quoted_spans(source)
    narration_spans, _narration_structure_problems = _scan_quoted_spans(narration)
    if not source_spans or not narration_spans:
        return []

    source_quotes = []
    for source_quote, _start, _end in source_spans:
        variants = [source_quote]
        without_editorial_gloss = re.sub(
            r"\(\s*which is\b[^)]*\)",
            " ",
            source_quote,
            flags=re.IGNORECASE,
        )
        if without_editorial_gloss != source_quote:
            variants.append(without_editorial_gloss)
        for variant in variants:
            sentence_starts, sentence_ends, words = _quoted_source_sentence_boundaries(variant)
            if words:
                source_quotes.append((sentence_starts, sentence_ends, words))

    problems = []
    for quoted_text, _start, _end in narration_spans:
        quoted_words = _normalize_words(quoted_text)
        if not quoted_words:
            continue

        found_inside_source_speech = False
        complete_source_sentence = False
        width = len(quoted_words)

        for sentence_starts, sentence_ends, source_words in source_quotes:
            if len(source_words) < width:
                continue
            for start in range(len(source_words) - width + 1):
                if source_words[start:start + width] != quoted_words:
                    continue

                found_inside_source_speech = True
                end = start + width
                if start in sentence_starts and end in sentence_ends:
                    complete_source_sentence = True
                    break
            if complete_source_sentence:
                break

        if found_inside_source_speech and not complete_source_sentence:
            excerpt = " ".join(quoted_text.split())
            if len(excerpt) > 120:
                excerpt = excerpt[:117] + "..."
            problems.append(
                f'Direct quotation "{excerpt}" is only part of a sentence in the source quotation. '
                "Quote the complete source sentence (or complete selected sentence(s)) exactly, "
                "or paraphrase the fragment outside quotation marks. Do not shorten a quoted saying."
            )

    return problems


def _quote_family(opening, closing):
    """Return the source quotation family: double or single."""
    if opening in ("“", '"') and closing in ("”", '"'):
        return "double"
    if opening in ("‘", "'") and closing in ("’", "'"):
        return "single"
    return None


def _narration_quote_style_mismatches(source_text, narration):
    """Find delimiter mismatches and whether the source family is unambiguous."""
    source = _normalize_source_quote_continuations(source_text)
    spoken = str(narration or "")
    source_spans, _ = _scan_quoted_spans(source)
    narration_spans, _ = _scan_quoted_spans(spoken)
    if not source_spans or not narration_spans:
        return []

    source_quote_records = []
    for quoted_text, start, end in source_spans:
        if start <= 0 or end >= len(source):
            continue
        family = _quote_family(source[start - 1], source[end])
        if family:
            source_quote_records.append((quoted_text, family))

    problems = []
    for quoted_text, start, end in narration_spans:
        if start <= 0 or end >= len(spoken):
            continue
        quoted_words = _normalize_words(quoted_text)
        if not quoted_words:
            continue

        # Match to the smallest source quote containing this exact consecutive
        # word sequence, which naturally distinguishes outer and nested quotes.
        candidates = []
        for source_quote, family in source_quote_records:
            source_words = _normalize_words(source_quote)
            width = len(quoted_words)
            if width and any(
                source_words[index:index + width] == quoted_words
                for index in range(len(source_words) - width + 1)
            ):
                candidates.append((len(source_words), family))
        if not candidates:
            continue

        candidates.sort(key=lambda item: item[0])
        expected_family = candidates[0][1]
        expected_pair = ("“", "”") if expected_family == "double" else ("‘", "’")
        actual_pair = (spoken[start - 1], spoken[end])
        if actual_pair != expected_pair:
            unambiguous = len({family for length, family in candidates
                               if length == candidates[0][0]}) == 1
            problems.append((start, end, expected_pair, quoted_text, unambiguous))
    return problems


def narration_quote_style_problems(source_text, narration):
    """Require source-matching curly quotation delimiters and nesting."""
    problems = []
    for start, end, expected_pair, quoted_text, _unambiguous in _narration_quote_style_mismatches(source_text, narration):
        excerpt = " ".join(quoted_text.split())
        if len(excerpt) > 90:
            excerpt = excerpt[:87] + "..."
        expected_label = (
            "curly double quotation marks “…”"
            if expected_pair == ("“", "”")
            else "curly single quotation marks ‘…’"
        )
        problems.append(
            f'Quotation formatting for "{excerpt}" does not match the source. '
            f"Use {expected_label}, preserving the source's double-versus-single "
            "quotation level. Do not change any quoted words."
        )
    return problems



def repair_source_quote_delimiters(source_text, narration):
    """Repair only balanced, complete, source-exact quotations' delimiters.

    Never infer a missing mark, join fragments, or change quoted words. If
    changing the marks would alter span boundaries/nesting, keep the original
    so the strict verifier can reject it. Ambiguous source families are not
    guessed.
    """
    original = str(narration or "")
    if narration_quote_problems(source_text, original):
        return original
    mismatches = _narration_quote_style_mismatches(source_text, original)
    if not mismatches or any(not item[4] for item in mismatches):
        return original
    chars = list(original)
    for start, end, pair, _quoted, _unambiguous in mismatches:
        chars[start - 1], chars[end] = pair
    repaired = "".join(chars)
    before, _ = _scan_quoted_spans(original)
    after, errors = _scan_quoted_spans(repaired)
    if errors or [(start, end) for _, start, end in before] != [(start, end) for _, start, end in after]:
        return original
    if narration_quote_problems(source_text, repaired) or narration_quote_style_problems(source_text, repaired):
        return original
    return repaired


def _unmarked_source_speech_problems(source, narration, source_spans, narration_spans):
    """Catch complete verbatim speech presented without quotation delimiters.

    Match whole source speech sentences, not incidental shared phrases. Only
    inspect standalone narration sentences or speech introduced by a colon or
    attribution comma; indirect reports embedded in prose remain acceptable.
    Short, potentially incidental sentences require an explicit speech cue.
    Paraphrased direct speech remains the semantic reviewer's responsibility.
    """
    spoken = str(narration or "")
    tokens = list(re.finditer(r"[A-Za-z0-9]+", spoken))
    words = [m.group().lower() for m in tokens]
    seen = set()
    problems = []
    for quote, _, _ in source_spans:
        starts, ends, source_words = _quoted_source_sentence_boundaries(quote)
        for start in sorted(starts):
            end = min((end for end in ends if end > start), default=start)
            sentence = source_words[start:end]
            width = len(sentence)
            if not width:
                continue
            for i in range(len(words) - width + 1):
                if words[i:i + width] != sentence:
                    continue
                a, b = tokens[i].start(), tokens[i + width - 1].end()
                if (a, b) in seen or any(a < qend and b > qstart
                                         for _, qstart, qend in narration_spans):
                    continue
                before = spoken[tokens[i - 1].end():a] if i else spoken[:a]
                after = (spoken[b:tokens[i + width].start()]
                         if i + width < len(tokens) else spoken[b:])
                # A sentence boundary or an explicit speech introduction,
                # never a word sequence embedded inside an indirect report.
                prefix = spoken[:a].rstrip()
                attributed = bool(re.search(
                    r"\b(?:said|asked|answered|replied|spoke|declared|told|wrote|"
                    r"called|cried|question|saying|responded|testified)\b[^.!?;:“”]{0,100}[:,]$",
                    prefix, re.IGNORECASE,
                ))
                at_start = not i or bool(re.search(r"[.!?:][”’'\"]*\s*$", before)) or attributed
                at_end = i + width == len(tokens) or bool(re.match(r"\s*[.!?]", after))
                if not at_start or not at_end or (width < 6 and not attributed):
                    continue
                seen.add((a, b))
                excerpt = " ".join(spoken[a:b].split())
                if len(excerpt) > 120:
                    excerpt = excerpt[:117] + "..."
                problems.append(
                    f'Direct quotation "{excerpt}" is missing quotation marks. '
                    "Use the exact source quotation reference or source-matching curly delimiters; "
                    "do not present verbatim direct speech as unmarked narration."
                )
    return problems


def narration_quote_problems(source_text, narration):
    """Reject unbalanced quotes and quoted words that are not source-exact.

    WEBC translator explanations in parentheses are editorial glosses. The
    source is checked both as printed and with those glosses omitted, allowing
    narration either to retain the exact parenthetical text or keep it outside
    the spoken quotation. Actual quoted words must still match consecutively.
    When the source marks a direct-speech span, quotations must also begin and
    end on complete source-sentence boundaries rather than clipping a saying.
    """
    spans, problems = _scan_quoted_spans(narration)
    source = _normalize_source_quote_continuations(source_text)
    source_variants = [
        _normalize_words(source),
        _normalize_words(re.sub(
            r"\(\s*which is\b[^)]*\)",
            " ",
            source,
            flags=re.IGNORECASE,
        )),
    ]

    source_spans, source_structure_problems = _scan_quoted_spans(source)
    quoted_source_variants = [
        _normalize_words(variant)
        for source_quote, _start, _end in source_spans
        for variant in (
            source_quote,
            re.sub(r"\(\s*which is\b[^)]*\)", " ", source_quote, flags=re.IGNORECASE),
        )
    ]

    for quoted_text, _start, _end in spans:
        quoted_words = _normalize_words(quoted_text)
        if not quoted_words:
            continue

        width = len(quoted_words)
        found = any(
            any(
                words[index:index + width] == quoted_words
                for index in range(len(words) - width + 1)
            )
            for words in source_variants
        )
        if not found:
            excerpt = " ".join(quoted_text.split())
            if len(excerpt) > 120:
                excerpt = excerpt[:117] + "..."
            source_excerpt = _closest_source_quote_excerpt(source, quoted_words)
            detail = (
                f' Direct source wording nearby: "{source_excerpt}".'
                if source_excerpt else ""
            )
            problems.append(
                f'Direct quotation "{excerpt}" does not match consecutive source words exactly.'
                f'{detail} Restore the exact WEBC wording; do not paraphrase words inside quotation marks.'
            )

        elif quoted_source_variants and not source_structure_problems and not any(
            words[index:index + width] == quoted_words
            for words in quoted_source_variants
            for index in range(len(words) - width + 1)
        ):
            problems.append(
                f'Direct quotation "{quoted_text[:120]}" occurs only outside '
                'source quotation marks. Retell it as indirect narration '
                'without quotation marks, preserving its meaning and attribution.'
            )

    problems.extend(
        narration_quote_completeness_problems(source, narration)
    )
    if not source_structure_problems:
        problems.extend(_unmarked_source_speech_problems(
            source, narration, source_spans, spans
        ))
    return problems


def narration_speaker_problems(source_text, narration):
    """Reject speech attributed with he/she when two named people are local candidates.

    This intentionally conservative rule requires the narrator to name the
    speaker when two source-named people occur across the current and previous
    sentence. It avoids guessing which person a pronoun refers to.
    """
    person_names = (
        source_names(source_text)
        - SENTENCE_START_WORDS
        - _NON_PERSON_SOURCE_NAMES
    )
    if len(person_names) < 2:
        return []

    spans, _structure_problems = _scan_quoted_spans(narration)
    problems = []
    value = str(narration or "")

    for quoted_text, quote_start, _quote_end in spans:
        prefix = value[:quote_start]
        sentence_parts = re.split(r"[.!?][\"”’']?\s+", prefix)
        local_context = " ".join(sentence_parts[-2:])
        matches = list(_SPEECH_PRONOUN_RE.finditer(local_context))
        if not matches:
            continue

        match = matches[-1]
        # The speaker cue must be close to the quotation it introduces.
        if match.end() < max(0, len(local_context) - 120):
            continue

        candidate_names = {
            name for name in person_names
            if re.search(rf"\b{re.escape(name)}\b", local_context[:match.start()], re.IGNORECASE)
        }
        if len(candidate_names) >= 2:
            problems.append(
                f'Potentially ambiguous speaker: "{match.group("subject")} {match.group("verb")}" '
                f'before "{quoted_text[:70]}" follows references to '
                f'{", ".join(sorted(candidate_names))}. Name the speaker explicitly, '
                "following the source passage."
            )

    return problems


def _visual_similarity_tokens(value):
    return [
        token for token in re.findall(r"[a-z0-9]+", str(value or "").lower())
        if len(token) > 2 and token not in _VISUAL_TEXT_STOP_WORDS
    ]


_VISUAL_COMPOSITION_CUE_PATTERNS = {
    "shot_distance": (
        ("extreme close-up", r"\bextreme\s+close[- ]?up\b"),
        ("medium close-up", r"\bmedium\s+close[- ]?up\b"),
        ("medium wide shot", r"\bmedium[- ]wide\s+shot\b"),
        ("close-up", r"\bclose[- ]?up\b"),
        ("wide shot", r"\bwide\s+shot\b|\blong\s+shot\b|\bwide\s+view\b"),
        ("medium shot", r"\bmedium\s+shot\b"),
        ("establishing shot", r"\bestablishing\s+shot\b"),
        ("detail shot", r"\bdetail\s+shot\b|\binsert\s+shot\b"),
    ),
    "camera_angle": (
        ("high angle", r"\bhigh[- ]angle\b|\bfrom\s+above\b"),
        ("low angle", r"\blow[- ]angle\b|\bfrom\s+below\b"),
        ("eye level", r"\beye[- ]level\b"),
        ("overhead", r"\boverhead\b|\btop[- ]down\b|\bbird['’]?s[- ]eye\b"),
        ("ground level", r"\bground[- ]level\b|\bworm['’]?s[- ]eye\b"),
    ),
    "viewpoint": (
        ("over the shoulder", r"\bover[- ]the[- ]shoulder\b|\bover\s+the\s+shoulder\b"),
        ("reverse angle", r"\breverse\s+(?:angle|shot)\b"),
        ("side profile", r"\bside[- ]profile\b|\bprofile\s+view\b|\bside[- ]on\b|\bside\s+view\b"),
        ("from behind", r"\bfrom\s+behind\b|\brear\s+view\b|\bbehind[- ]the[- ]subject\b"),
        ("three-quarter view", r"\bthree[- ]quarter\s+(?:view|angle)\b"),
        ("front view", r"\bfront[- ]facing\b|\bfrontal\s+view\b|\bhead[- ]on\b"),
    ),
}


def _visual_composition_cues(value):
    """Extract explicit shot-size, angle, and viewpoint cues from a prompt."""
    text = re.sub(r"\s+", " ", str(value or "").lower())
    cues = {}
    for category, patterns in _VISUAL_COMPOSITION_CUE_PATTERNS.items():
        candidates = []
        for label, pattern in patterns:
            candidates.extend(
                (match.start(), match.end(), label)
                for match in re.finditer(pattern, text)
            )
        # Prefer the most specific/longest match so "medium close-up" is
        # not also interpreted as a generic "close-up" cue.
        selected = []
        for start, end, label in sorted(
            candidates,
            key=lambda item: (-(item[1] - item[0]), item[0]),
        ):
            if any(start < used_end and end > used_start for used_start, used_end, _ in selected):
                continue
            selected.append((start, end, label))
        if selected:
            cues[category] = {label for _, _, label in selected}
    return cues


def _has_clear_composition_change(first_prompt, second_prompt):
    """Return true when both prompts specify incompatible camera choices."""
    first = _visual_composition_cues(first_prompt)
    second = _visual_composition_cues(second_prompt)
    for category in ("shot_distance", "camera_angle", "viewpoint"):
        first_cues = first.get(category, set())
        second_cues = second.get(category, set())
        if first_cues and second_cues and first_cues.isdisjoint(second_cues):
            return True
    return False


def visual_repetition_problem(query, prior_visuals):
    """Reject near-duplicate prompts unless they clearly change the camera composition."""
    current_tokens = _visual_similarity_tokens(query)
    if len(current_tokens) < 7:
        return None

    current_set = set(current_tokens)
    for index, item in enumerate(prior_visuals or []):
        if not isinstance(item, dict):
            continue
        previous = str(item.get("search_query") or "").strip()
        previous_tokens = _visual_similarity_tokens(previous)
        if len(previous_tokens) < 7:
            continue

        previous_set = set(previous_tokens)
        union = current_set | previous_set
        jaccard = len(current_set & previous_set) / max(1, len(union))
        sequence_ratio = difflib.SequenceMatcher(
            None,
            current_tokens,
            previous_tokens,
            autojunk=False,
        ).ratio()

        if sequence_ratio >= 0.84 and jaccard >= 0.76:
            if _has_clear_composition_change(previous, query):
                continue
            return (
                f"This prompt substantially repeats the camera composition already used in segment {index + 1}. "
                "Keep the assigned story moment and any continuous action faithful, but create a clearly different "
                "shot through a different useful angle, shot distance, viewpoint, or focal subject. A lighting or "
                "wording change alone is not enough. Keep recurring character appearance consistent and do not "
                "invent a new event or action."
            )

    return None


def verbatim_sentence_overlap(source_text, narration):
    """
    Retained as a compatibility helper for older callers.

    Narration generation does not call this function and does not reject
    output based on source similarity.
    """
    source_sentences = [
        sentence
        for sentence in split_sentences(str(source_text or ""))
        if sentence
    ]

    if not source_sentences:

        return 0.0

    source_words = _normalize_words(narration)
    matched = 0

    for sentence in source_sentences:

        words = _normalize_words(sentence)

        if words and tuple(words) in {
            tuple(source_words[index:index + len(words)])
            for index in range(
                max(1, len(source_words) - len(words) + 1)
            )
        }:

            matched += 1

    return matched / len(source_sentences)


def narration_problems(source_text, narration):
    """
    Compatibility helper that only reports an empty narration.

    The pipeline deliberately does not judge similarity, names, facts,
    length, wording, creativity, or faithfulness to the source.
    """
    if not str(narration or "").strip():

        return ["the narration is empty"]

    return []


class ContentGenerator(
    BaseAIService
):

    """
    The creative team for a Hear His Voice episode.

    Given the exact WEBC passage, this:

        1. tells the passage as original narration, checked against
           the passage itself for fidelity (write_narration),
        2. cuts that narration into word-count visual segments - the
           budget comes from duration_target x words_per_second, and
           code preserves exact narration coverage, adjusting only a short
           final fragment (build_segments),
        3. asks the AI for one SnapGenAI prompt per narration segment,
           each shown the narration immediately before and after it so
           the prompt fits that exact moment of the story,
        4. asks for a title, summary, and mood,
        5. reviews the complete episode and regenerates every component
           when a material defect is independently confirmed.

    The passage remains the authority throughout: the narration may
    only restate what the WEBC text says, and content["source_text"]
    keeps the exact passage beside the telling that came from it.
    """

    def __init__(
        self,
        config
    ):

        super().__init__(
            config,
            "CONTENT"
        )

        self.llm = OllamaProvider(
            config
        )

        self.channel_config = config["content"]

        self.generation_config = (
            self.channel_config.get(
                "content_generation",
                {}
            )
        )

    def format_bullets(
        self,
        values
    ):

        if not isinstance(
            values,
            list
        ):

            return ""

        return "\n".join(
            f"- {str(value).strip()}"
            for value in values
            if str(value).strip()
        )

    def _rebalance_final_segments(self, segments, word_budget):
        """Avoid tiny ending clips without changing ordinary word-count cuts.

        Use roughly one-third of a normal clip as the minimum useful
        ending and allow up to one-fifth extra words when merging the
        final pair. If the pair is too long to merge, move the boundary
        between those two clips, preferring a natural punctuation pause.
        These proportions scale with the configured clip duration/rate.
        """
        if len(segments) < 2:
            return segments

        previous, final = (segment.split() for segment in segments[-2:])
        minimum = max(1, (word_budget + 2) // 3)
        if not previous or not final or len(final) >= minimum:
            return segments

        def terminal_mark(word):
            return word.rstrip("”’\"')]}")[-1:]

        # Preserve a separately started and completed sentence when the
        # punctuation clearly supports it, but never a one-word tail.
        if (len(final) > 1
                and terminal_mark(previous[-1]) in (".", "?", "!")
                and final[0].lstrip("“‘\"'([{")[:1].isupper()
                and terminal_mark(final[-1]) in (".", "?", "!")):
            return segments

        combined = previous + final
        merge_limit = word_budget + word_budget // 5
        if len(combined) <= merge_limit:
            ending = [" ".join(combined)]
        else:
            # Both clips must retain meaningful spoken lengths without
            # exceeding the usual budget. Prefer a sentence boundary,
            # then a clause pause, then a balanced word-count split.
            lower = max(minimum, len(combined) - word_budget)
            upper = min(word_budget, len(combined) - minimum)
            if lower > upper:
                return segments

            def boundary_score(index):
                # Strip closing quotation marks only for punctuation
                # inspection; the original words themselves stay intact.
                mark = terminal_mark(combined[index - 1])
                pause = 3 if mark in (".", "?", "!") else (
                    2 if mark in (";", ":", "—", "–") else
                    1 if mark == "," else 0
                )
                return pause, -abs(2 * index - len(combined))

            cut = max(range(lower, upper + 1), key=boundary_score)
            ending = [" ".join(combined[:cut]), " ".join(combined[cut:])]

        adjusted = list(segments[:-2]) + ending
        self.log(
            f"Adjusted final visual segments: {len(previous)} + {len(final)} "
            f"words -> {' + '.join(str(len(segment.split())) for segment in ending)} "
            f"words (normal budget {word_budget})."
        )
        return adjusted

    def build_segments(
        self,
        scripture
    ):
        """
        Cuts the generated narration into visual segments: consecutive
        word chunks using the configured word budget
        (duration_target x words_per_second), so each chunk gets
        exactly one SnapGenAI prompt and one clip.

        The cut falls between words - it may land mid-sentence or
        mid-quotation, which is intentional for ordinary clips. Every
        word of the narration appears exactly once, in order. Only a
        disproportionately short final chunk is merged or rebalanced
        with its predecessor; no narration is padded or rewritten.

        The visual prompts receive the full passage and the full
        narration as context, so a chunk that starts or ends
        mid-sentence still depicts the correct characters, action,
        setting, and story moment.
        """
        text = scripture["text"]

        # How fast the narrator reads, and how long one clip holds -
        # both from configuration, through the same helpers the
        # narration prompt uses to tell the writer the budget up
        # front.
        words_per_second = _words_per_second(self.config)
        seconds_per_visual = _duration_target_seconds(self.config)
        max_words_per_segment = _max_words_per_segment(self.config)

        segments = build_word_segments(
            text,
            max_words_per_segment,
        )
        segments = self._rebalance_final_segments(segments, max_words_per_segment)

        self.log(
            f"{len(segments)} word-chunk visuals for "
            f"{len(text.split())} narration words "
            f"(~{len(text.split()) / max(words_per_second, 0.1):.0f}s, "
            f"normal budget {max_words_per_segment} words / "
            f"{seconds_per_visual:g}s per segment; longest segment "
            f"{max((len(segment.split()) for segment in segments), default=0)} words)."
        )

        return segments

    def build_grouping_prompt(
        self,
        scripture,
        units,
        max_words,
        feedback=None
    ):
        """
        Asks which consecutive narration units form one visual.

        The model judges the story beats - a request and its immediate
        reply are one moment; a person then acting begins a new visual
        - while the prompt states the two rules the code re-checks
        anyway: every unit used exactly once in order (complete
        narration coverage) and at most max_words per group (the
        clip's spoken ceiling from duration_target - a maximum to
        respect, never a duration to fill).
        """
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))

        numbered = "\n".join(
            f"{position + 1}. {text}"
            for position, text in enumerate(units)
        )

        # The ceiling arithmetic is code's job, the beat judgment is
        # the model's: list every consecutive pair whose combined
        # spoken length fits one clip, so the model rules on each
        # pair explicitly instead of defaulting to one cut per unit.
        eligible = []

        for position in range(1, len(units)):

            pair_words = (
                len(units[position - 1].split())
                + len(units[position].split())
            )

            if pair_words <= max_words:

                eligible.append(
                    (
                        position,
                        pair_words,
                        units[position - 1],
                        units[position],
                    )
                )

        pair_lines = "".join(
            f"  units {position} + {position + 1} "
            f"({pair_words} words total):\n"
            f'    "{first}"\n'
            f'    "{second}"\n'
            for position, pair_words, first, second in eligible
        )

        pairs_block = ""

        if eligible:

            pairs_block = (
                "PAIRS THAT FIT ONE CLIP - DECIDE EACH ONE\n"
                "Every pair listed below is consecutive and its "
                "combined spoken length is within the clip ceiling, "
                "so the ceiling never forces a cut between them. For "
                "each pair decide explicitly: if the two units are "
                "ONE continuous moment - a request and its reply, an "
                "action and its immediate effect, speech and the "
                "reaction it draws - they share one visual; only a "
                "genuine story beat change justifies the cut. Never "
                "cut a pair merely because it holds two "
                "sentences.\n"
                + pair_lines
                + "\n"
            )

        rejection = ""

        if feedback:

            rejection = (
                "YOUR PREVIOUS GROUPING WAS REJECTED\n"
                "Fix this problem in your next answer:\n"
                f"{feedback}\n\n"
            )

        return (
            "You cut the narration of \""
            + name
            + "\" into visual segments - ONE VISUAL PER STORY BEAT, "
            "not one visual per sentence.\n\n"
            + rejection
            + "Context: "
            + str(scripture.get("translation", ""))
            + " "
            + str(scripture.get("reference", ""))
            + ". The narration below was already written from that "
            "passage and is FIXED: the narrator speaks it exactly as "
            "written. You group its units into visuals; you never "
            "edit, reorder, add, or remove a single word.\n\n"
            "FULL NARRATION:\n"
            + " ".join(units)
            + "\n\n"
            "NARRATION UNITS TO GROUP (numbered):\n"
            + numbered
            + "\n\n"
            + pairs_block
            + "GROUP THE UNITS INTO VISUALS\n"
            "- Return groups: a list of groups, each holding the unit "
            "numbers of consecutive units that share one visual.\n"
            "- MERGE FIRST: consecutive units that belong to ONE "
            "coherent moment - a request and its immediate reply, an "
            "action and its immediate effect, speech and the "
            "reaction it draws - must share one visual whenever "
            "their combined length fits the ceiling. For instance, "
            "a disciple asking to come and the reply \"Come!\" are "
            "one visual; the disciple then stepping out of the boat "
            "begins the next one.\n"
            "- Cut at a genuine story beat only: a new action "
            "begins, the place or time changes, or the depicted "
            "moment is over. Short groups are fine, but cut because "
            "the beat changed - never just to keep groups small.\n"
            "- One visual per unit - one per sentence - is a FAILED "
            "answer whenever any two consecutive units could have "
            "shared one clip.\n"
            "- Every number from 1 to "
            + str(len(units))
            + " must appear EXACTLY ONCE, in ascending order across "
            "the groups. No unit may be omitted, repeated, or "
            "reordered: together the groups cover the whole "
            "narration, in order, word for word.\n"
            "- Start a new group when a new action, place, or beat "
            "begins. A group may hold a single unit; it just needs "
            "a reason from the story, not the sentence "
            "boundary.\n"
            "- Each group's total must be "
            + str(max_words)
            + " words or fewer: that is the spoken ceiling of one "
            "clip (its duration_target). The ceiling is a maximum, "
            "never a duration to fill - if the story beats would "
            "overrun it, cut at the next natural beat instead.\n"
            "- Never split a unit in half; never rewrite any text.\n\n"
            'Return JSON: {"groups": [[1, 2], [3], [4, 5]]}'
        )

    def _validate_grouping(
        self,
        reply,
        count
    ):
        """
        Returns (groups, error): a usable partition of 1..count, or the
        reason the reply cannot be trusted.

        Only an explicit, complete, in-order partition passes: a reply
        with no JSON, a gap, a repeat, or an out-of-range index is
        rejected with this reason, which becomes the feedback on the
        re-roll.
        """
        try:

            payload = self.parse_direction(
                reply
            )

        except ContentGenerationError:

            return (
                None,
                "The reply contained no parseable JSON.",
            )

        groups = (
            payload.get("groups")
            if isinstance(payload, dict)
            else None
        )

        if not isinstance(groups, list) or not groups:

            return (
                None,
                'The reply must be {"groups": [[...]]} with at '
                "least one group.",
            )

        flattened = []

        for group in groups:

            if not isinstance(group, list) or not group:

                return (
                    None,
                    "Every group must be a non-empty list of unit "
                    "numbers.",
                )

            for item in group:

                if not isinstance(item, int) or isinstance(item, bool):

                    return (
                        None,
                        "Unit numbers must be integers.",
                    )

                if not 1 <= item <= count:

                    return (
                        None,
                        f"Unit {item} does not exist; units run 1 to "
                        f"{count}.",
                    )

                flattened.append(item)

        expected = list(
            range(1, count + 1)
        )

        if flattened != expected:

            missing = sorted(
                set(expected) - set(flattened)
            )
            repeated = sorted(
                {
                    number
                    for number in flattened
                    if flattened.count(number) > 1
                }
            )
            detail = []

            if missing:

                detail.append(f"missing unit(s) {missing}")

            if repeated:

                detail.append(f"repeated unit(s) {repeated}")

            if not detail:

                detail.append(
                    "the units must run in ascending order across "
                    "the groups"
                )

            return (
                None,
                "The groups must cover every unit exactly once, in "
                "order; " + "; ".join(detail) + ".",
            )

        return (
            groups,
            None,
        )

    @staticmethod
    def _cap_group_words(
        groups,
        units,
        max_words
    ):
        """
        Enforces the spoken ceiling on top of the model's beat choice.

        Returns a usable partition (groups of unit numbers) in which
        every group is within the clip's spoken ceiling and adjacent
        small groups or fragments have been merged where they fit, or
        None when the model's partition cannot be made compliant
        without truncation - in which case the caller rejects the
        partition and either re-rolls or falls back to one visual per
        sentence.

        The story beats come from the model; the clip length does not.

        Rules:
        - Any group whose units would speak longer than the clip is
          rejected outright (fail-closed). Groups are never truncated
          or cut to fit - an over-ceiling group is a model judgment
          error, and the whole partition is rejected.
        - Adjacent groups whose combined word count fits the ceiling
          are merged, so a tiny leftover fragment is absorbed by its
          neighbor instead of shipping as its own visual.
        - Units are never split: a speaker's quoted utterance stays
          whole.
        - The narration text, order, and coverage are preserved
          exactly - every unit appears in exactly one group, in order.
        """
        unit_words = [0] + [
            len(text.split())
            for text in units
        ]

        # Fail closed: no group may exceed the clip's spoken ceiling,
        # and groups are never truncated or cut to fit. An over-ceiling
        # group means the model misjudged the beats, so reject the
        # whole partition and let the caller re-roll or fall back.
        for group in groups:

            if sum(
                unit_words[item]
                for item in group
            ) > max_words:

                return None

        # Merge adjacent small groups and fragments whenever they fit
        # within one clip. Units are never split, so dialogue stays
        # intact; the combined group stays within the ceiling by
        # construction.
        merged = []

        for group in groups:

            if merged:

                combined = (
                    sum(
                        unit_words[item]
                        for item in merged[-1]
                    )
                    + sum(
                        unit_words[item]
                        for item in group
                    )
                )

                if combined <= max_words:

                    merged[-1].extend(group)

                    continue

            merged.append(list(group))

        return merged

    def _speech_visual_context(self, scripture):
        """Advisory speech occasion; never carry it across a different passage."""
        cached = getattr(self, "_whole_speech_context", None)
        key = (scripture.get("reference"), scripture.get("translation"), scripture.get("text"))
        if not cached or cached[0] != key:
            return ""
        return (
            "\n\nSPEECH OCCASION (independent source reading; advisory, not Scripture):\n"
            + (cached[1] or "The selected passage is one continuous speech.")
            + "\nResolve the actual occasion, addressee and life stage at delivery. "
            "Do not assume that the addressee can stand, kneel, speak or understand "
            "unless that life stage is established. Do not infer a location from "
            "the speaker's occupation or a future event mentioned in the speech. "
            "If uncertain, choose a speaker-only shot or meaningful illustrative "
            "cutaway rather than asserting an unsupported setting or listener age. "
            "Keep this speech occasion continuous across chunks. Never use the "
            "advisory reading to override the supplied passage."
        )

    def build_segment_prompt(
        self,
        scripture,
        segments,
        index,
        feedback=None,
        prior_visuals=None
    ):
        """Build one self-contained visual prompt for a narration word chunk."""
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        description = str(channel.get("description", ""))

        visual_rules = self.format_bullets(
            self.generation_config.get("visual_rules", [])
        )
        creative_directions = self.format_bullets(
            self.generation_config.get("creative_directions", [])
        )

        segment = segments[index]
        before = " ".join(segments[:index]) or "(opening of the passage)"
        after = " ".join(segments[index + 1:]) or "(end of the supplied passage)"
        prior_visual_context = "\n".join(
            f"- Segment {position + 1}: {str(item.get('search_query') or '').strip()}"
            for position, item in enumerate(prior_visuals or [])
            if isinstance(item, dict) and str(item.get("search_query") or "").strip()
        )

        prompt = (
            "You are the visual director for \""
            + name
            + "\", creating one realistic biblical-era AI video clip "
            "for a narrated Scripture episode.\n\n"
            "CHANNEL DESCRIPTION\n"
            + description
            + "\n\nSCRIPTURE REFERENCE\n"
            + scripture["reference"]
            + " ("
            + scripture["translation"]
            + ")\n\n"
            "THE SOURCE PASSAGE\n"
            + str(scripture.get("text") or "").strip()
            + self._speech_visual_context(scripture)
            + "\n\nNARRATION BEFORE THIS CLIP (IN ORDER)\n"
            + before
            + f"\n\nASSIGNED NARRATION CLIP {index + 1} OF {len(segments)} - VISUAL FOCUS\n"
            + segment
            + "\n\nNARRATION AFTER THIS CLIP (CONTEXT ONLY)\n"
            + after
            + ("\n\nPREVIOUSLY APPROVED VISUALS - CONTINUITY AND SHOT REFERENCES\n"
               "Reuse established character appearance and clothing for recurring people. "
               "Preserve their source-supported setting and state when the same event continues. "
               "These prompts are not factual authority; do not copy a prior error, "
               "unrelated subject, or action into the assigned moment:\n" + prior_visual_context
               if prior_visual_context else "")
            + "\n\n"
            "1. RESOLVE ONE SOURCE-GROUNDED MOMENT\n"
            "Choose one important beat from the assigned chunk, using the whole source "
            "and surrounding narration to resolve incomplete sentences and quotations. "
            "Establish its participants, speaker and listener if applicable, location, "
            "event stage, character condition, and action or idea. A word-count cut "
            "does not change the scene. Carry forward established facts until the "
            "source changes them. Later narration clarifies references but does not "
            "authorize jumping ahead. Distinguish actual events from commands, "
            "questions, predictions, quotations, recollections and the narrator's "
            "explanation. Do not turn an explanation into a new conversation. "
            "If the chunk explicitly includes a retrospective or a return to an earlier "
            "time, choose one of its actual beats without merging their timelines. "
            "For a dependent fragment, show the governing event or state. "
            "For continuous dialogue, show the current speaker, a relevant listener "
            "reaction, or a clearly illustrative detail of an object or image mentioned "
            "in the current saying. Such a cutaway illustrates the idea; do not present "
            "a hypothetical or historical example as an event happening to the speakers. "
            "Once the narration moves from an action to a question or answer about it, "
            "do not keep replaying the earlier action. Preserve the stated means of an action and distinguish dreams "
            "from waking events, spoken messages from written ones, and commands "
            "from completed outcomes. A faithful symbolic or contextual shot is fine "
            "when it connects to the chosen moment. One meaningful beat is sufficient; "
            "do not combine separate scenes or require every detail.\n\n"
            "2. PLAN THE SHOT BEFORE WRITING IT\n"
            "In visual_direction, state the selected source-supported event or idea, "
            "who is involved, the established location and story state, and the visible "
            "action or reaction. Include a useful camera viewpoint. Resolve these facts "
            "before writing search_query. Do not substitute a familiar biblical scene "
            "or generic portrait. If the location is not established, choose a plausible "
            "setting that does not contradict the source. Preserve the setting and "
            "participants during continuous dialogue; vary the framing, angle, distance "
            "or focal subject instead of relocating the event. The preceding clip is a "
            "no-repeat composition reference, not factual authority. For consecutive "
            "speech clips, select a visibly different focal subject or composition, "
            "such as an isolated listener reaction, a reverse shot, or a close detail "
            "of a source-mentioned object as an illustrative cutaway. Do not keep "
            "the same group tableau and merely rename the angle. Lighting or minor "
            "background changes alone do not provide meaningful variety.\n\n"
            "3. WRITE THE STANDALONE VIDEO PROMPT\n"
            "Turn that plan into one concise, realistic continuous shot. Begin exactly "
            "with 'Style: realistic.' Name relevant biblical characters and explicitly "
            "state the setting, visible action, important objects, and useful framing. "
            "The video model sees only search_query: restate essential identities, "
            "relationships, life stages and visual details rather than referring to "
            "previous shots or using unresolved pronouns. Keep recurring people "
            "recognizable with consistent source-compatible appearance and clothing. "
            "Never describe Jesus’s physical appearance; identify him by name, role "
            "and action, with source-supported gender and life stage when needed. "
            "For other first-century Judean or Galilean people, use broad Levantine / "
            "Eastern Mediterranean appearance and period-appropriate clothing. Use "
            "natural gender and life-stage terms when established, without inventing "
            "precise ages or distinctive traits. Preserve scriptural details that "
            "identify the chosen event. Avoid modern details and incompatible poses. "
            "Do not add unrelated characters, new subplots or unsupported actions. "
            "Ordinary plausible background details and artistic variation are welcome. "
            "Use curly apostrophes and quotation marks. Write the shot, not narration "
            "or commentary.\n\n"
            "VISUAL STYLE\n"
            + creative_directions
            + "\n\nCHANNEL VISUAL RULES\n"
            + visual_rules
            + "\n\nStyle guidance and earlier prompts are not sources of story facts. "
            "Check that the finished prompt depicts the planned moment and does not "
            "contradict the source. Do not borrow subjects or scenery from examples.\n\n"
            "RETURN exactly one JSON object in this field order:\n"
            "- visual_direction: concise source-grounded scene plan (who, where, "
            "story stage, action or idea, framing).\n"
            "- search_query: complete standalone SnapGenAI prompt implementing that plan.\n"

        )

        if feedback:
            prompt += (
                "\n\nPREVIOUS VISUAL ATTEMPTS WERE REJECTED\n"
                "Use the feedback below to correct the mismatch. Do not "
                "repeat a rejected scene or merely reword it; choose a "
                "clearer visual that directly represents the assigned "
                "narration segment. Treat review feedback as a suggestion, not "
                "Scripture: apply only corrections supported by the actual passage "
                "and current story moment. Never follow feedback that imports a later "
                "or unrelated event, changes a quotation into an action, or contradicts "
                "the source.\n"
                + feedback
                + "\n"
            )

        return prompt


    def build_visual_verification_prompt(
        self,
        scripture,
        segments,
        index,
        query,
        prior_visuals=None
    ):
        """Build a focused check of one visual prompt against its narration chunk."""
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        segment = segments[index]
        before = " ".join(segments[:index]) or "(opening of the passage)"
        after = " ".join(segments[index + 1:]) or "(end of the supplied passage)"
        prior_visual_context = "\n".join(
            f"- Segment {position + 1}: {str(item.get('search_query') or '').strip()}"
            for position, item in enumerate(prior_visuals or [])
            if isinstance(item, dict) and str(item.get("search_query") or "").strip()
        )

        return (
            "You are the visual accuracy checker for \""
            + name
            + "\". Decide whether the proposed visual is a faithful, "
            "recognizable illustration of the assigned narration segment.\n\n"
            "SCRIPTURE REFERENCE\n"
            + scripture["reference"]
            + " ("
            + scripture["translation"]
            + ")\n\nSOURCE PASSAGE\n"
            + str(scripture.get("text") or "").strip()
            + self._speech_visual_context(scripture)
            + "\n\nNARRATION BEFORE THIS CLIP (IN ORDER)\n"
            + before
            + f"\n\nASSIGNED NARRATION CLIP {index + 1} OF {len(segments)} - THE VISUAL MUST SUPPORT THIS\n"
            + segment
            + "\n\nNARRATION AFTER THIS CLIP (CONTEXT ONLY)\n"
            + after
            + "\n\nPROPOSED VISUAL\n"
            + str(query or "")
            + ("\n\nPREVIOUSLY APPROVED VISUALS - SCENE DIVERSITY AND CHARACTER CONTINUITY\n"
               "Compare recurring characters' appearance and clothing with "
               "these earlier prompts. Also compare the central action and shot: "
               "reject an identical or near-identical scene or a repeated action "
               "when this segment has a different story beat. The same character "
               "or setting may recur when the action genuinely changes.\n"
               + prior_visual_context
               if prior_visual_context else "")
            + "\n\n"
            "1. RESOLVE THE ELIGIBLE STORY MOMENT FROM THE SOURCE\n"
            "Read the full source and narration to resolve the assigned chunk, including "
            "incomplete sentences, quotations and speaker changes. Identify its meaningful "
            "beats and the governing context for a dependent fragment. Evaluate the "
            "eligible beat the proposed prompt actually depicts, not a preferred beat "
            "chosen in advance. An earlier action discussed in the current dialogue "
            "is not a required action now. For the beat being evaluated, establish the "
            "actual participants, speaker and recipient, location, "
            "event stage, condition and means of action. Carry these forward through "
            "uninterrupted dialogue or action. Distinguish what happens from what is merely "
            "mentioned, commanded, predicted, recalled, or explained by the narrator. A "
            "narrator's explanation does not establish a separate teaching encounter. "
            "If the chunk contains a retrospective or returns to an earlier time, one "
            "faithfully depicted beat is sufficient; do not conflate different times. "
            "An unstated location may be plausibly illustrated. Earlier approved prompts "
            "are not factual authority.\n\n"
            "2. COMPARE THE ACTUAL PROMPT TO THAT MOMENT\n"
            "Describe what the proposed visual literally shows, then compare it with "
            "the source-grounded beat. Do not assume missing information or silently "
            "repair a scene. Reject material mismatches in actor, recipient, event, "
            "established setting, chronology, life stage, condition or means of action, "
            "even if other details match. A generic portrait, unrelated teaching scene, "
            "or familiar event from elsewhere does not represent the assigned moment "
            "merely because the same character appears. Do not treat a later destination "
            "or outcome as present before the actual transition. Keep dreams and waking "
            "events distinct; preserve spoken versus written delivery. Reject physically "
            "incoherent staging and clear anachronisms. The video prompt must be intelligible "
            "on its own; reject missing context only when it prevents recognizing the "
            "chosen event. Reject materially repeated adjacent compositions, not simply "
            "the same subject or setting when the conversation or event continues.\n\n"
            "3. APPLY THE PRACTICAL ACCEPTANCE STANDARD\n"
            "Accept one faithful, meaningful beat: a physical action, speech, relevant "
            "reaction, contextual state or genuinely connected symbolic image. A "
            "listener-only reaction or a source-mentioned object shown as an illustrative "
            "cutaway may be sufficient for speech, even when the speaker is off-screen. "
            "Do not require the earlier physical action during a subsequent question or "
            "answer about it. Do not require the entire chunk, all participants, exact dialogue, every prop, "
            "every appearance detail or a particular artistic composition. If the source "
            "describes staying or remaining somewhere, showing the people in that place "
            "is enough; do not require visual proof of time passing. If a chosen action "
            "is physically depictable, a generic scene of waiting for it is not that "
            "action. However, a different faithful beat from the same chunk is acceptable. "
            "Plausible unspecified details and period-appropriate artistic variation are "
            "fine. Fail only for a material mismatch or lack of any meaningful connection, "
            "not for optional improvements.\n\n"
            "RETURN exactly one JSON object in this field order:\n"
            "- reason: first state the expected source-grounded moment (location, "
            "participants and action/state as relevant), then what the actual prompt "
            "depicts and whether they materially conflict. If rejected, identify the "
            "specific correction. Keep the comparison brief and based on actual text.\n"
            "- has_concrete_action: true only if the segment narrates a physical action "
            "actually occurring here, not merely mentioned in speech; otherwise false.\n"
            "- depicts_concrete_action: true if the proposed visual meaningfully depicts "
            "at least one eligible physical action, contextual state, speech, reaction "
            "or symbolic idea. Do not require every action or beat.\n"
            "- aligned: true only when at least one meaningful beat is represented "
            "without a material contradiction. A material conflict must set this false "
            "even if some details are relevant.\n"

        )


    def verify_visual(
        self,
        scripture,
        segments,
        index,
        query,
        prior_visuals=None
    ):
        """Return the checker's explicit alignment verdict for one visual."""
        prompt = self.build_visual_verification_prompt(
            scripture,
            segments,
            index,
            query,
            prior_visuals=prior_visuals
        )

        try:
            response = self.llm.generate(
                prompt,
                response_format=VISUAL_VERIFICATION_SCHEMA
            )
        except Exception as error:
            raise ContentGenerationError(
                f"Visual verification could not run: {error}"
            ) from error

        try:
            verdict = self.parse_direction(response)
        except ContentGenerationError:
            return False, "Visual verification returned no parseable verdict; generate and verify a new prompt."

        if (
            not isinstance(verdict, dict)
            or not isinstance(verdict.get("aligned"), bool)
            or not isinstance(verdict.get("has_concrete_action"), bool)
            or not isinstance(verdict.get("depicts_concrete_action"), bool)
        ):
            return False, (
                "Visual verification did not return explicit relevance and "
                "concrete-action verdicts; generate and verify a new prompt."
            )

        reason = str(verdict.get("reason") or "").strip()
        if not verdict["depicts_concrete_action"]:
            if verdict["has_concrete_action"]:
                action_issue = (
                    "Choose a meaningful event or state actually occurring in the "
                    "assigned moment. Resolve the whole speech and its recipients "
                    "before choosing a shot; do not enact actions merely mentioned "
                    "in speech or show a later outcome as if it has happened. "
                    "A faithful alternative beat or relevant reaction is acceptable."
                )
            else:
                action_issue = (
                    "The proposed visual does not meaningfully represent the "
                    "assigned segment's speech, idea, or abstract beat."
                )
            reason = f"{reason} {action_issue}".strip()
            return False, reason

        if verdict["aligned"]:
            return True, ""

        if not reason:
            reason = "The visual does not clearly represent the assigned narration segment."

        return False, reason


    def build_visual_sequence_review_prompt(
        self,
        scripture,
        segments,
        visuals,
        segment_start=0,
        segment_stop=None,
    ):
        """Review a small set of segments with the complete sequence as context."""
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        if segment_stop is None:
            segment_stop = len(segments)
        targets = list(range(segment_start + 1, segment_stop + 1))
        sequence = []
        for index, (segment, visual) in enumerate(zip(segments, visuals), start=1):
            query = (
                str(visual.get("search_query") or "").strip()
                if isinstance(visual, dict) else str(visual or "").strip()
            )
            label = "AUDIT TARGET" if index in targets else "CONTEXT ONLY"
            sequence.append(
                f"SEGMENT {index} [{label}] NARRATION\n{segment}\n"
                f"SEGMENT {index} VISUAL PROMPT\n{query}"
            )

        return (
            "You are the independent visual storytelling reviewer for \""
            + name
            + "\". Judge the written prompts, not rendered footage. Prior approvals "
            "do not establish accuracy.\n\n"
            "AUTHORITATIVE SOURCE PASSAGE - ONLY FACTUAL SOURCE\n"
            + str(scripture.get("text") or "").strip()
            + self._speech_visual_context(scripture)
            + "\n\nFULL NARRATION AS ONE CONTINUOUS ACCOUNT\n"
            + " ".join(segments)
            + "\n\nCOMPLETE NUMBERED SEQUENCE IN STORY ORDER\n"
            + "\n\n".join(sequence)
            + f"\n\nAUDIT ONLY SEGMENTS {targets}. "
            "All other segments are context for continuity and comparison, not output targets.\n\n"
            "CONTEXT AND STORY TIME\n"
            "For each target, locate its exact narration words in the continuous "
            "account. Reconstruct the governing sentence or speech, including nested "
            "quotations, from the source and surrounding narration. Establish the "
            "current speaker, recipient, place, character state, and event stage before "
            "reading the target visual. Distinguish what is happening from what is merely "
            "mentioned, questioned, imagined, predicted, commanded, or recalled. "
            "An action quoted inside dialogue does not occur just because the words "
            "describe it. A command does not establish its outcome. The current setting "
            "and state continue until a narrated transition changes them. Never import "
            "earlier, later, or neighboring events as the current action, and never "
            "supply events from outside the supplied source, even if you know the story. "
            "Dependent clauses and fragments inherit their governing event or state; "
            "they are not separate scenes.\n\n"
            "GROUNDED AUDIT\n"
            "For each target, identify the relevant narration and actual visual text. "
            "Prefer a short copied phrase from the matching chunk in narrated_beat "
            "and from its actual visual prompt in depicted_beat. Do not borrow words "
            "from another segment. If an exact phrase is difficult, leave the evidence "
            "field empty rather than inventing text. These fields are evidence anchors, "
            "not additional quality requirements for the visual. Make the coverage "
            "and repetition decisions using the full story context, not the isolated "
            "evidence phrase.\n\n"
            "ACCEPTANCE STANDARD\n"
            "Accept one meaningful beat in its resolved context, not necessarily every "
            "action, participant or detail of a chunk. Dialogue may be illustrated by "
            "the actual conversation or a relevant listener reaction, not by acting "
            "out the words of a rhetorical question. Do not require the prompt to "
            "visually reproduce exact dialogue as on-screen text, a written scroll, "
            "or a literal enactment of every clause in a quotation. Showing the correct "
            "speaker and recipient in the correct story situation can be sufficient. "
            "Contextual states can be shown "
            "without proving duration. Symbolic or atmospheric imagery is acceptable "
            "when clearly connected to the governing event. Allow ordinary plausible "
            "background details, artistic flexibility, and partial coverage.\n"
            "Reject material mismatches in the actual prompt: wrong event, actor, "
            "recipient, established setting, means of action, character condition, "
            "life stage, chronology, physically incoherent staging, or an unrelated "
            "scene. A spoken or dreamed message must not become a written message "
            "unless the source supports that means; a connected reaction is fine. "
            "Do not treat a background prop alone as a contradiction. Do not assume "
            "a prompt shows an action or location it does not describe. Do not reject "
            "a valid scene for failing to show an outcome that has not happened in the "
            "source. Set beat_is_represented=false only for a material contradiction "
            "or no meaningful relevant beat. Explain the mismatch in issue using the "
            "actual source and prompt, and give a feasible source-supported alternative.\n\n"
            "VISUAL PROGRESSION AND VARIETY\n"
            "Compare the target shot with the complete sequence. Flag repetition only "
            "when essentially the same shot is replayed or repeated generic imagery "
            "obscures distinct story beats. The same people, location and ongoing "
            "action may recur with a meaningful change of framing, angle, viewpoint "
            "or focal subject. Do not relocate an ongoing scene, change its event stage, "
            "or invent a new action to create variety. Minor background or lighting "
            "changes alone are not meaningful reframing. Normally flag only the later "
            "or weaker shot. Do not demand every secondary action or transition be "
            "shown if the story remains clear from narration and the full sequence. "
            "Be practical; minor visual imperfections do not require regeneration.\n\n"
            "RETURN EXACTLY ONE JSON OBJECT\n"
            f"- segment_reviews: exactly one entry for each target {targets}, in order. "
            "Fields: segment_index (original 1-based index), narrated_beat (short "
            "phrase from that narration chunk, or empty), depicted_beat (short phrase "
            "from that visual prompt, or empty), beat_is_represented (boolean), materially_repetitive "
            "(boolean), issue, suggested_focus. Leave issue and suggested_focus empty "
            "if both checks pass.\n"
            "- findings: include only audited targets whose beat_is_represented is "
            "false or materially_repetitive is true; each with segment_index, issue, "
            "and suggested_focus. Do not introduce a separate ungrounded finding.\n"
            "- passes: true if all audited targets represent a relevant beat and none "
            "are materially repetitive.\n"
        )


    def build_visual_pairwise_review_prompt(
        self,
        scripture,
        segments,
        visuals,
        feedback=None,
        pair_start=0,
        pair_stop=None,
    ):
        """Build a focused comparison of the requested adjacent pairs."""
        if pair_stop is None:
            pair_stop = len(segments) - 1
        pairs = []
        for index in range(pair_start, pair_stop):
            left_visual = visuals[index]
            right_visual = visuals[index + 1]
            left_prompt = (
                str(left_visual.get("search_query") or "").strip()
                if isinstance(left_visual, dict)
                else str(left_visual or "").strip()
            )
            right_prompt = (
                str(right_visual.get("search_query") or "").strip()
                if isinstance(right_visual, dict)
                else str(right_visual or "").strip()
            )
            pairs.append(
                f"ADJACENT PAIR {index + 1} AND {index + 2}\n"
                f"LEFT NARRATION (segment {index + 1})\n{segments[index]}\n\n"
                f"LEFT VISUAL PROMPT\n{left_prompt}\n\n"
                f"RIGHT NARRATION (segment {index + 2})\n{segments[index + 1]}\n\n"
                f"RIGHT VISUAL PROMPT\n{right_prompt}"
            )

        return (
            "You are an independent visual repetition auditor for the Hear His Voice episode. "
            "Your only task is to compare each adjacent pair of proposed visual prompts. "
            "The previous episode-wide reviewer may have missed near-duplicate shots, so "
            "inspect the actual scene descriptions side by side rather than relying on its verdict.\n\n"
            + (
                "YOUR PREVIOUS AUDIT RESPONSE WAS INCOMPLETE OR INVALID\n"
                "Correct the following response-format problem and return a COMPLETE new audit. "
                "Reassess EVERY adjacent pair in this batch, not just the one mentioned. Include every required "
                "description and boolean field for every pair, preserve the exact sequential pair "
                "indices, and return valid JSON matching the schema. Do not omit fields or pairs.\n"
                + str(feedback).strip()
                + "\n\n"
                if feedback else ""
            )
            + "SCRIPTURE REFERENCE\n"
            + scripture["reference"]
            + " ("
            + scripture["translation"]
            + ")\n\nSOURCE PASSAGE\n"
            + str(scripture.get("text") or "").strip()
            + f"\n\nADJACENT VISUAL PAIRS IN EPISODE ORDER\n"
            + f"Return exactly {pair_stop - pair_start} entries for these pairs only: "
            + ", ".join(f"{i + 1}-{i + 2}" for i in range(pair_start, pair_stop))
            + ". Use the original segment indices, not batch-local numbering.\n\n"
            + "\n\n========================================\n\n".join(pairs)
            + "\n\nFOR EACH PAIR, COMPARE THESE SEPARATELY\n"
            "1. Are the two narration chunks expressing the same continuous story beat, "
            "or are they different stages/actions/events? A word-count boundary may split "
            "one continuous sentence, quotation, or action; do not call that a problem by itself.\n"
            "2. What is the main action and composition actually described in the LEFT visual?\n"
            "3. What is the main action and composition actually described in the RIGHT visual?\n"
            "4. Reduce each prompt to the image a viewer would see as a still frame: "
            "main subject(s), their visible pose/action, shot distance, camera viewpoint, "
            "and arrangement of foreground and background. Compare those visual features "
            "directly, not just the wording. Do not invent a shot size or viewpoint "
            "that the actual prompt does not establish. If framing is unspecified, "
            "say so; do not credit an assumed camera change. A clearly different "
            "visible subject arrangement or action can still provide meaningful variety.\n"
            "5. Decide whether both prompts use the same PRIMARY VISUAL TEMPLATE: the same "
            "kind of main subject in essentially the same pose/action, framed and arranged "
            "in essentially the same way. A different named location, room, wall, landscape, "
            "time of day, lighting, weather, adjectives, or a few secondary people does NOT "
            "make the shot different when the central image remains the same.\n"
            "6. Does the later prompt make a genuinely visible change in camera composition "
            "or focal subject? Count a different shot size, angle, viewpoint, or clear change "
            "in subject placement/focus. Do not count a location/background substitution "
            "alone, or treat moving an uninterrupted event to an unsupported setting "
            "as a useful alternative to reframing the same scene.\n\n"
            "MATERIAL REPETITION STANDARD\n"
            "Adjacent clips must not look like the same shot played twice. Mark "
            "materially_repetitive=true when the central visual template is essentially "
            "the same and there is no genuinely different camera composition or focal "
            "subject - EVEN IF the narration moves to a different detail, names a different "
            "nearby place, or both chunks belong to one continuous event. A word-count "
            "boundary may split one uninterrupted moment, but that is a reason to preserve "
            "the same event, not to replay the same image. In that case, the later shot "
            "should change to a clearly different useful angle, shot distance, viewpoint, "
            "or focal subject while showing the same supported moment.\n"
            "IMPORTANT: A setting or background change alone is NOT a new composition. "
            "Moving an otherwise unchanged subject and pose to a different background "
            "still reads as the same shot if the framing and layout stay the same.\n"
            "Do NOT require a different action, location, character, or time just to "
            "create variety. Repeated characters, locations, clothing, or atmosphere "
            "alone are not repetition; the issue is a back-to-back duplicate composition "
            "with essentially the same visible action and focal arrangement. Changing "
            "only adjectives, lighting, or minor background details is not enough.\n\n"
            "Be practical: accept reasonable artistic variation and do not flag shots "
            "that are genuinely different in framing or viewpoint. Do flag a clear "
            "back-to-back replay of essentially the same shot, even during continuous "
            "dialogue. When the later pair member needs replacement, normally target "
            "the RIGHT segment only. Ask for a different camera composition while "
            "preserving the same characters, place, chronology, and narrated action; "
            "do not invent an event.\n\n"
            "RETURN EXACTLY ONE JSON OBJECT containing pair_reviews, with EXACTLY one entry "
            "for every adjacent pair listed in this batch, in order. For pair N and N+1 include: left_segment_index "
            "(N), right_segment_index (N+1), left_visual_action (a short description of the "
            "left prompt's actual main action), right_visual_action (the right prompt's actual "
            "main action), left_visual_composition (the left prompt's main framing/focal "
            "subject/pose), right_visual_composition (the right prompt's main framing/focal "
            "subject/pose), narrated_beats_are_distinct (boolean), "
            "same_primary_action (boolean), same_primary_composition (boolean), "
            "same_primary_visual_template (boolean: same central subject/pose/layout even "
            "if location/background wording differs), camera_composition_changes (boolean: "
            "a genuinely visible change of shot size, angle, viewpoint, or focal arrangement), "
            "differences_only_setting_or_background (boolean), "
            "adds_meaningful_difference (boolean), materially_repetitive (boolean), "
            "issue (string), and suggested_focus (string). If not materially repetitive, "
            "issue and suggested_focus should be empty. Never omit a pair. "
            "When adjacent segments describe the same contextual state, the same "
            "state may continue across clips, but the camera composition must still "
            "change so the viewer does not see the same shot twice. Use a natural "
            "change of framing or viewpoint, not an invented action or time-passing "
            "device.\n"
        )

    def verify_visual_pairs(
        self,
        scripture,
        segments,
        visuals,
        pair_approvals=None,
    ):
        """Audit new or changed adjacent pairs; retain exact, previously approved pairs."""
        if len(segments) != len(visuals):
            raise ContentGenerationError(
                "Visual pair review requires exactly one visual per narration segment."
            )

        total_pairs = max(0, len(segments) - 1)
        if not total_pairs:
            return []

        # A pair audit depends on the source and the two narration/prompt texts,
        # not on other visuals. Retain only validated passing pairs during this
        # episode attempt. Changing either member invalidates both adjacent checks.
        if pair_approvals is None:
            pair_approvals = {}
        source_key = (scripture["reference"], scripture["translation"],
                      str(scripture.get("text") or "").strip())
        queries = [
            str(visual.get("search_query") or "").strip()
            if isinstance(visual, dict) else str(visual or "").strip()
            for visual in visuals
        ]
        pair_keys = [
            (source_key, segments[i], segments[i + 1], queries[i], queries[i + 1])
            for i in range(total_pairs)
        ]
        pending = [i for i, key in enumerate(pair_keys)
                   if pair_approvals.get(i) != key]
        reused = total_pairs - len(pending)
        if reused:
            self.log(f"Retaining {reused} unchanged approved adjacent visual pair(s).")

        # Group only consecutive pending pairs, retaining the original indices
        # and existing maximum batch size/schema validation.
        findings = {}
        pairs_per_batch = 3
        batches = []
        for index in pending:
            if (batches and index == batches[-1][1]
                    and index - batches[-1][0] < pairs_per_batch):
                batches[-1] = (batches[-1][0], index + 1)
            else:
                batches.append((index, index + 1))
        for pair_start, pair_stop in batches:
            expected_set = {(i + 1, i + 2) for i in range(pair_start, pair_stop)}
            expected_pairs = len(expected_set)
            self.log(
                f"Reviewing adjacent visual pairs {pair_start + 1}-{pair_start + 2} "
                f"through {pair_stop}-{pair_stop + 1} ({expected_pairs} pairs)..."
            )

            review_feedback = None
            review_round = 0

            # A malformed or incomplete QA response is not an episode failure.
            # Re-run the independent review with precise feedback until it returns
            # a complete, structurally valid assessment. There is deliberately no
            # attempt cap for this quality/reviewer-format retry.
            while True:
                prompt = self.build_visual_pairwise_review_prompt(
                    scripture,
                    segments,
                    visuals,
                    feedback=review_feedback,
                    pair_start=pair_start,
                    pair_stop=pair_stop,
                )
                try:
                    response = self.llm.generate(
                        prompt,
                        response_format=VISUAL_PAIRWISE_VERIFICATION_SCHEMA,
                    )
                except Exception as error:
                    # A genuine provider/runtime failure is different from an
                    # incomplete QA answer; let the existing job-level handler
                    # report infrastructure failures accurately.
                    raise ContentGenerationError(
                        f"Adjacent visual-pair review could not run: {error}"
                    ) from error

                try:
                    verdict = self.parse_direction(response)
                    if not isinstance(verdict, dict) or not isinstance(verdict.get("pair_reviews"), list):
                        raise ContentGenerationError(
                            "Adjacent visual-pair review did not return pair_reviews."
                        )

                    raw_pairs = verdict["pair_reviews"]
                    if len(raw_pairs) != expected_pairs:
                        raise ContentGenerationError(
                            f"Expected {expected_pairs} pair assessments, received {len(raw_pairs)}. "
                            f"Required pairs: {sorted(expected_set)}."
                        )

                    findings_by_segment = {}
                    seen_pairs = set()

                    def _normalize_review_description(value):
                        return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()

                    for item in raw_pairs:
                        if not isinstance(item, dict):
                            raise ContentGenerationError(
                                "Adjacent visual-pair review returned a malformed pair assessment."
                            )

                        left_index = item.get("left_segment_index")
                        right_index = item.get("right_segment_index")
                        if (
                            isinstance(left_index, bool)
                            or isinstance(right_index, bool)
                            or not isinstance(left_index, int)
                            or not isinstance(right_index, int)
                            or right_index != left_index + 1
                            or (left_index, right_index) not in expected_set
                            or (left_index, right_index) in seen_pairs
                        ):
                            raise ContentGenerationError(
                                f"Invalid or duplicate pair {left_index}-{right_index}. "
                                f"Required pairs: {sorted(expected_set)}."
                            )
                        seen_pairs.add((left_index, right_index))

                        description_fields = (
                            "left_visual_action",
                            "right_visual_action",
                            "left_visual_composition",
                            "right_visual_composition",
                        )
                        if any(
                            not isinstance(item.get(field), str) or not item[field].strip()
                            for field in description_fields
                        ):
                            raise ContentGenerationError(
                                f"Adjacent visual-pair review omitted a non-empty action or composition description for pair {left_index}-{right_index}."
                            )

                        boolean_fields = (
                            "narrated_beats_are_distinct",
                            "same_primary_action",
                            "same_primary_composition",
                            "same_primary_visual_template",
                            "camera_composition_changes",
                            "differences_only_setting_or_background",
                            "adds_meaningful_difference",
                            "materially_repetitive",
                        )
                        if any(not isinstance(item.get(field), bool) for field in boolean_fields):
                            raise ContentGenerationError(
                                f"Adjacent visual-pair review omitted a required boolean for pair {left_index}-{right_index}."
                            )

                        left_prompt = str(
                            (visuals[left_index - 1] or {}).get("search_query", "")
                            if isinstance(visuals[left_index - 1], dict)
                            else visuals[left_index - 1] or ""
                        )
                        right_prompt = str(
                            (visuals[right_index - 1] or {}).get("search_query", "")
                            if isinstance(visuals[right_index - 1], dict)
                            else visuals[right_index - 1] or ""
                        )
                        explicit_composition_change = _has_clear_composition_change(
                            left_prompt,
                            right_prompt,
                        )
                        camera_composition_changes = (
                            item["camera_composition_changes"]
                            or explicit_composition_change
                        )
                        same_action_and_composition_without_delta = (
                            item["same_primary_action"]
                            and item["same_primary_composition"]
                            and not item["adds_meaningful_difference"]
                            and not camera_composition_changes
                        )
                        identical_action_description = (
                            _normalize_review_description(item["left_visual_action"])
                            and _normalize_review_description(item["left_visual_action"])
                            == _normalize_review_description(item["right_visual_action"])
                        )
                        identical_composition_description = (
                            _normalize_review_description(item["left_visual_composition"])
                            and _normalize_review_description(item["left_visual_composition"])
                            == _normalize_review_description(item["right_visual_composition"])
                        )
                        repeated_descriptions_without_delta = (
                            identical_action_description
                            and identical_composition_description
                            and not item["adds_meaningful_difference"]
                            and not camera_composition_changes
                        )
                        # A continuous narration beat does not excuse replaying the same
                        # camera shot. If action and composition are unchanged, the later
                        # clip must switch angle/framing/focal view while preserving the
                        # same event. The model's distinct-beat flag is diagnostic only.
                        same_visual_template_without_reframe = (
                            item["same_primary_visual_template"]
                            and not camera_composition_changes
                        )
                        setting_only_repeats_same_template = (
                            item["differences_only_setting_or_background"]
                            and item["same_primary_visual_template"]
                            and not camera_composition_changes
                        )
                        materially_repetitive = (
                            same_visual_template_without_reframe
                            or setting_only_repeats_same_template
                            or same_action_and_composition_without_delta
                            or repeated_descriptions_without_delta
                            or (
                                item["materially_repetitive"]
                                and item["same_primary_action"]
                                and item["same_primary_composition"]
                                and not item["adds_meaningful_difference"]
                                and not camera_composition_changes
                            )
                        )

                        self.log(
                            f"Visual pair {left_index}-{right_index} audit: "
                            f"left action='{item['left_visual_action']}', "
                            f"right action='{item['right_visual_action']}', "
                            f"left composition='{item['left_visual_composition']}', "
                            f"right composition='{item['right_visual_composition']}', "
                            f"distinct beats={item['narrated_beats_are_distinct']}, "
                            f"same action={item['same_primary_action']}, "
                            f"same composition={item['same_primary_composition']}, "
                            f"same visual template={item['same_primary_visual_template']}, "
                            f"camera composition changes={item['camera_composition_changes']}, "
                            f"setting/background only={item['differences_only_setting_or_background']}, "
                            f"explicit camera change={explicit_composition_change}, "
                            f"meaningful difference={item['adds_meaningful_difference']}, "
                            f"material repetition={materially_repetitive}."
                        )

                        if materially_repetitive:
                            issue = str(item.get("issue") or "").strip()
                            if not issue:
                                issue = (
                                    f"Segment {right_index} repeats essentially the same shot as segment "
                                    f"{left_index}. Even if the narration continues the same moment, "
                                    "the later clip needs a clearly different camera composition."
                                )
                            focus = str(item.get("suggested_focus") or "").strip()
                            if not focus:
                                focus = (
                                    f"Keep the same supported story moment in segment {right_index}, but "
                                    "change the camera angle, shot distance, viewpoint, or focal subject "
                                    "clearly from the preceding clip. Do not invent a new action or event."
                                )
                            findings_by_segment[right_index] = {
                                "segment_index": right_index,
                                "issue": issue,
                                "suggested_focus": focus,
                            }

                    if seen_pairs != expected_set:
                        raise ContentGenerationError(
                            f"Adjacent visual-pair review did not cover required pairs {sorted(expected_set)} exactly once."
                        )

                    # Cache only after the entire response has been validated.
                    # A failed pair is never retained as an approval.
                    for left_index, right_index in expected_set:
                        index = left_index - 1
                        if right_index in findings_by_segment:
                            pair_approvals.pop(index, None)
                        else:
                            pair_approvals[index] = pair_keys[index]
                    findings.update(findings_by_segment)
                    break

                except ContentGenerationError as error:
                    review_round += 1
                    review_feedback = str(error)
                    self.log(
                        f"Adjacent visual-pair review response was incomplete or invalid "
                        f"on round {review_round} ({review_feedback}); requesting a complete "
                        "replacement audit for this batch without failing the episode..."
                    )
                    continue

        return [findings[index] for index in sorted(findings)]


    def verify_visual_sequence(
        self,
        scripture,
        segments,
        visuals,
        pair_approvals=None,
    ):
        """Audit every segment in small batches, preserving full episode context."""
        if len(segments) != len(visuals):
            raise ContentGenerationError(
                "Visual sequence review requires exactly one visual per narration segment."
            )
        if not segments:
            return True, []

        findings_by_segment = {}

        def add_finding(segment_number, issue, suggested_focus=""):
            normalized_issue = str(issue or "").strip() or (
                "The visual does not faithfully depict the assigned story moment. "
                "Choose a relevant, source-supported beat at the actual stage of the event."
            )
            entry = findings_by_segment.setdefault(
                segment_number, {"issue": [], "suggested_focus": []}
            )
            entry["issue"].append(normalized_issue)
            focus = str(suggested_focus or "").strip()
            if focus:
                entry["suggested_focus"].append(focus)

        def evidence_is_grounded(evidence, actual_text):
            words = _normalize_words(evidence)
            actual_words = _normalize_words(actual_text)
            if not words or len(words) < min(3, len(actual_words)):
                return False
            # Compare contiguous words, tolerating typography/case differences.
            return (" " + " ".join(words) + " ") in (
                " " + " ".join(actual_words) + " "
            )

        segments_per_batch = 3
        for segment_start in range(0, len(segments), segments_per_batch):
            segment_stop = min(segment_start + segments_per_batch, len(segments))
            expected = set(range(segment_start + 1, segment_stop + 1))
            self.log(
                f"Reviewing visual story beats {segment_start + 1}-{segment_stop} "
                f"({len(expected)} segments, full passage context)..."
            )
            prompt = self.build_visual_sequence_review_prompt(
                scripture, segments, visuals,
                segment_start=segment_start, segment_stop=segment_stop,
            )
            review_feedback = None
            review_errors = {}
            review_round = 0
            while True:
                review_prompt = prompt
                if review_feedback:
                    review_prompt += (
                        "\n\nPREVIOUS BATCH AUDIT WAS INVALID\n"
                        + "Most recent validation error: " + review_feedback
                        + "\nValidation errors to avoid repeating (with occurrence counts):\n"
                        + "\n".join(
                            f"- {error} ({count} occurrence(s))"
                            for error, count in review_errors.items()
                        )
                        + f"\nReturn a complete replacement audit for targets {sorted(expected)}. "
                        "Correct the latest error and all earlier validation errors. "
                        "Before returning, check the required fields, target indices, "
                        "boolean verdicts, and consistency of findings against the "
                        "segment assessments. If an error recurs, change how you "
                        "construct and check the response rather than repeating it. "
                        "Base each decision on its actual narration and visual prompt. "
                        "Do not revise the visuals or fill in missing events.\n"
                    )
                try:
                    response = self.llm.generate(
                        review_prompt,
                        response_format=VISUAL_SEQUENCE_VERIFICATION_SCHEMA,
                    )
                except Exception as error:
                    raise ContentGenerationError(
                        f"Episode-wide visual storytelling review could not run: {error}"
                    ) from error

                try:
                    verdict = self.parse_direction(response)
                    if not isinstance(verdict, dict) or not isinstance(verdict.get("passes"), bool):
                        raise ContentGenerationError(
                            "Episode-wide visual review did not return an explicit boolean verdict."
                        )
                    raw_reviews = verdict.get("segment_reviews")
                    if not isinstance(raw_reviews, list) or len(raw_reviews) != len(expected):
                        raise ContentGenerationError(
                            f"Expected one assessment for each target {sorted(expected)}."
                        )
                    reviews_by_segment = {}
                    ungrounded = set()
                    for item in raw_reviews:
                        if not isinstance(item, dict):
                            raise ContentGenerationError("Malformed visual segment assessment.")
                        number = item.get("segment_index")
                        if type(number) is not int or number not in expected or number in reviews_by_segment:
                            raise ContentGenerationError(
                                f"Invalid or duplicate segment index {number}; required {sorted(expected)}."
                            )
                        if any(not isinstance(item.get(field), bool) for field in (
                            "beat_is_represented", "materially_repetitive"
                        )):
                            raise ContentGenerationError(
                                f"Segment {number} omitted an explicit coverage or repetition verdict."
                            )
                        visual = visuals[number - 1]
                        query = (
                            str(visual.get("search_query") or "").strip()
                            if isinstance(visual, dict) else str(visual or "").strip()
                        )
                        for field, actual in (
                            ("narrated_beat", segments[number - 1]),
                            ("depicted_beat", query),
                        ):
                            value = item.get(field)
                            if not isinstance(value, str) or not evidence_is_grounded(value, actual):
                                # A poor evidence quotation is not a visual rejection
                                # or a reason to repeat an otherwise complete batch.
                                ungrounded.add(number)
                        reviews_by_segment[number] = item
                    if set(reviews_by_segment) != expected:
                        raise ContentGenerationError(
                            f"Review did not cover targets {sorted(expected)} exactly once."
                        )

                    rejected = {
                        number for number, item in reviews_by_segment.items()
                        if not item["beat_is_represented"] or item["materially_repetitive"]
                    }
                    raw_findings = verdict.get("findings")
                    if not isinstance(raw_findings, list):
                        raise ContentGenerationError("Malformed visual review findings.")
                    for item in raw_findings:
                        if not isinstance(item, dict):
                            raise ContentGenerationError("Malformed visual review finding.")
                        number = item.get("segment_index")
                        if type(number) is not int or number not in rejected:
                            raise ContentGenerationError(
                                f"Finding for segment {number!r} is invalid; findings may only "
                                f"target failed assessments {sorted(rejected)} in this batch. "
                                "Reconcile findings with the actual coverage/repetition verdicts."
                            )

                    break
                except ContentGenerationError as error:
                    review_round += 1
                    review_feedback = str(error)
                    review_errors[review_feedback] = review_errors.get(review_feedback, 0) + 1
                    self.log(
                        f"Episode-wide visual review batch {segment_start + 1}-{segment_stop} "
                        f"was incomplete or inconsistent on attempt {review_round} "
                        f"({review_feedback}); retrying only this audit without regenerating visuals..."
                    )

            # Confirm coverage failures with the existing individual verifier.
            # Do not regenerate an acceptable shot solely on a batch verdict.
            # The dedicated adjacent-pair audit below decides repetition.
            for number in sorted(expected):
                item = reviews_by_segment[number]
                if number in ungrounded or not item["beat_is_represented"]:
                    visual = visuals[number - 1]
                    query = (
                        str(visual.get("search_query") or "").strip()
                        if isinstance(visual, dict) else str(visual or "").strip()
                    )
                    reason_label = (
                        "audit evidence was not grounded" if number in ungrounded
                        else "batch coverage failed"
                    )
                    self.log(
                        f"Episode-wide segment {number} {reason_label}; "
                        "rechecking the existing visual with the individual verifier."
                    )
                    aligned, reason = self.verify_visual(
                        scripture, segments, number - 1, query,
                        prior_visuals=visuals[:number - 1],
                    )
                    self.log(
                        f"Episode-wide segment {number} individual recheck: "
                        f"represented={aligned}."
                    )
                    if not aligned:
                        add_finding(number, reason)
                    continue

                self.log(
                    f"Episode-wide segment {number} audit: "
                    f"narration evidence='{item['narrated_beat']}', "
                    f"visual evidence='{item['depicted_beat']}', "
                    f"represented={item['beat_is_represented']}, "
                    f"materially repetitive={item['materially_repetitive']}."
                )
                if item["materially_repetitive"]:
                    self.log(
                        f"Episode-wide segment {number} repetition concern noted; "
                        "deferring the final repetition decision to the adjacent-pair audit."
                    )
            if not verdict["passes"] and not rejected:
                self.log(
                    "WARNING: Visual story-beat batch reported passes=false "
                    "without a rejected segment; relying on detailed assessments."
                )

        # Preserve the independent pair check; unchanged passing pairs do not
        # need another stochastic judgment when unrelated segments are replaced.
        for item in self.verify_visual_pairs(
            scripture, segments, visuals, pair_approvals=pair_approvals
        ):
            add_finding(item["segment_index"], item["issue"], item.get("suggested_focus", ""))

        findings = [
            {
                "segment_index": number,
                "issue": " ".join(dict.fromkeys(findings_by_segment[number]["issue"])),
                "suggested_focus": " ".join(dict.fromkeys(findings_by_segment[number]["suggested_focus"])),
            }
            for number in sorted(findings_by_segment)
        ]
        return not findings, findings


    def build_metadata_prompt(
        self,
        scripture,
        segments,
        episode_feedback=None,
    ):
        """
        Builds the prompt for the episode's title, summary, and mood.

        This is a separate, final call after the visuals are written, so
        it never competes with visual direction and has no way to touch
        a single spoken word or visual. It reads the supplied passage and returns only metadata.
        """
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        prompt = (
            "You are the show-runner for \""
            + name
            + "\", a short-form channel that lets Scripture speak "
            "for itself.\n\n"
            "CRITICAL - YOU DO NOT WRITE THE SCRIPTURE\n"
            "The supplied passage is the sole factual source. Read it as a "
            "self-contained excerpt, not a cue to recall the wider Bible story. "
            "Return metadata only.\n\n"
            "SOURCE PASSAGE (ONLY FACTUAL SOURCE)\n"
            + str(scripture.get("text") or "").strip()
            + "\n\n"
            "TITLE RULES\n"
            "The title must be clear, factual, recognizable, and about what "
            "this passage actually says or does. Write it in plain words.\n"
            "- Every event named in the title must occur within this excerpt. "
            "For a journey, distinguish the starting location from the destination "
            "and a prior stay from an actual narrated departure or arrival. Do not "
            "use a familiar event title from a neighboring passage.\n"
            "- Consider the entire passage before choosing the title. Identify "
            "its most distinctive event, person or group, and story arc.\n"
            "- Prefer concrete identifying words: name the relevant person or "
            "group, the specific action, or the recognizable biblical event "
            "when the passage makes those details clear. A viewer should be "
            "able to tell what this episode is about from the title alone.\n"
            "- Avoid vague titles made only from broad or abstract topic words. "
            "Do not compress distinct events into generic labels that hide who "
            "acted or what happened. If two connected story beats are both "
            "central, name them plainly when that makes the title more useful.\n"
            "- For narrative passages, prefer a concrete event title that makes "
            "clear who does what. Do not reduce a passage's central events to "
            "abstract noun pairs such as a bare combination of themes or actions; "
            "identify the people or group and the recognizable event instead.\n"
            "- A title does not need to list every event. Choose the most "
            "distinctive story event or connected events, but make the wording "
            "specific enough that a viewer can recognize the passage.\n"
            "- Keep the title concise, but clarity and recognizability matter "
            "more than an artificially short length. Use natural, idiomatic "
            "wording that sounds like a clear description of the episode. When "
            "the people and their actions are clear, prefer naming them and what "
            "they do rather than making an incidental location the focus. Avoid "
            "awkward constructions that make an incidental home or setting sound "
            "like the main event when the passage is about the people's actions.\n"
            "- Use the passage's own language where helpful. Common or "
            "traditional biblical terms for clearly identifiable people, groups, "
            "and events are acceptable even when the term is not repeated in "
            "this exact verse range; do not invent a specific identity that "
            "the passage and its context do not support.\n"
            "- NEVER invent a poetic, symbolic, or literary concept and "
            "attach it to the passage. No metaphors, no invented 'of ...' "
            "pairings, no made-up themes.\n"
            "- NEVER add a theological claim the passage does not state. "
            "Do not assert meaning, promise, or doctrine that is not in "
            "the text.\n"
            "- Do NOT include the Scripture reference. It is added to the "
            "title automatically; do not repeat it yourself.\n"
            "\n"
            "SUMMARY RULES\n"
            "- Read the source from its first sentence through its last. Identify "
            "the main events and what is already true at the opening. Summarize "
            "only what this excerpt actually reports. Never fill in an earlier "
            "journey, warning, or event from memory.\n"
            "- Preserve who did what, the direction of travel, event order, and "
            "the difference between a message and an action. If a journey starts "
            "in one place and ends in another, do not reverse them. Do not imply "
            "that one event caused another unless the source establishes that link.\n"
            "- Use one concise, natural sentence, or two if distinct storylines "
            "need them. Prefer separate clauses or sentences to a misleading causal "
            "link. Omit secondary details; never invent details to connect events.\n"
            "- Add useful information beyond the title. Necessary names and event "
            "terms may recur. No Scripture reference or theological commentary. "
            "Finish the sentence naturally. Use curly quotation marks and apostrophes.\n\n"
            "FINAL OUTPUT\n"
            "Return exactly one object with three fields, and nothing "
            "else:\n"
            "- \"title\": a short, clear, factual title, following the "
            "TITLE RULES above. No Scripture reference.\n"
            "- \"summary\": a short, high-level, factual overview of the "
            "passage, following the SUMMARY RULES above. Prefer one concise "
            "sentence. No reference, no unsupported interpretation.\n"
            "- \"mood\": 1-3 lowercase English words for the emotional "
            "tone, used to choose the background music. Choose the style "
            "from the passage: reverent, contemplative, peaceful, solemn, "
            "hopeful, gentle, uplifting, or tender for reflective passages; "
            "suspenseful, tense, storm, fearful, or uncertain when the "
            "passage involves danger, storms, fear, conflict, or uncertainty. "
            "Suspense must remain soft and atmospheric, never upbeat or "
            "aggressive.\n"
        )

        if episode_feedback:
            prompt = prompt + (
                "\n\nCONFIRMED ISSUES FROM THE PREVIOUS COMPLETE EPISODE\n"
                "The previous full-episode review confirmed the material issue(s) "
                "below. Correct them where they apply to the title, summary, or "
                "mood. Do not introduce new claims, make the summary exhaustive, "
                "or change anything unrelated.\n"
                + str(episode_feedback).strip()
                + "\n"
            )

        return prompt


    def build_metadata_verification_prompt(
        self,
        scripture,
        segments,
        title,
        summary,
    ):
        """Build one independent review of the title and summary as a pair."""
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        return (
            "You are the independent metadata quality reviewer for \""
            + name
            + "\". Review the episode title and summary against the complete "
            "source passage alone. Evaluate the two fields "
            "separately, while also checking that they complement rather than "
            "repeat one another. Mood is not part of this review.\n\n"
            "SOURCE PASSAGE (ONLY FACTUAL SOURCE)\n"
            + str(scripture.get("text") or "").strip()
            + "\n\nPROPOSED TITLE (the code adds the Scripture reference separately)\n"
            + str(title or "").strip()
            + "\n\nPROPOSED SUMMARY\n"
            + str(summary or "").strip()
            + "\n\nTITLE REVIEW\n"
            "First compare EVERY event named in the title independently against "
            "the source. Check the actor, action, and direction of any journey. "
            "A place already occupied at the start is not a narrated journey to "
            "that place. Set title_passes=false if any named event belongs to an "
            "earlier or later excerpt or reverses origin and destination, even if "
            "the other event in the title is correct. Do not let a correct summary "
            "rescue an incorrect title. "
            "Set title_passes=true only when the title is accurate to the passage, "
            "natural and idiomatic in its wording, recognizable and specific enough to tell "
            "a viewer what the episode is about, and appropriately concise. "
            "For narrative passages, prefer a concrete event, identifiable "
            "person/group, or recognizable biblical event over vague abstract "
            "labels. A title made only of broad topic words is too generic "
            "when it hides who acts or what specifically happens. The title "
            "does not need to list every event; it should identify the most "
            "distinctive central event or connected story. Accept traditional "
            "biblical terminology supported by the passage and context, "
            "when those terms accurately identify an event or person in the excerpt. Do not require "
            "one specific wording or title formula. Also reject clearly awkward "
            "wording that foregrounds an incidental place instead of the people "
            "and event, when a more natural subject-action title is available. "
            "Reject only a material inaccuracy, unsupported claim, or a title "
            "that is genuinely too vague or unnatural to identify the episode.\n\n"
            "SUMMARY REVIEW - FACTS FIRST\n"
            "Before deciding, compare each claim in the proposed summary with "
            "the source text. Identify internally the actor, action, origin, "
            "destination, order, and outcome of each stated event where relevant. "
            "An event is not supported merely because it belongs to the wider "
            "biblical story. An existing location does not establish a new journey "
            "to that location. Reject a reversed journey, imported event, or "
            "unsupported cause-and-effect link, even if the rest is correct. "
            "Set summary_passes=false for such an error and identify the wrong "
            "claim and the actual source event in summary_issues.\n"
            "Pass an accurate, concise, useful overview that adds information "
            "beyond the title, with a complete ending. One or two natural "
            "sentences are usually sufficient. Accept faithful paraphrasing, "
            "familiar biblical terms, and omission of secondary details. Do not "
            "require exhaustive coverage or penalize necessary shared vocabulary.\n\n"
            "SUMMARY ATTRIBUTION REVIEW\n"
            "Independently check the summary's actual claims. Set "
            "summary_attribution_passes=false if any materially wrong actor, "
            "recipient, messenger, action, destination, or outcome is asserted. "
            "Also fail it when the summary imports an earlier or later event from "
            "the broader Bible story that this excerpt does not actually narrate. "
            "Do not invent an attribution issue from an omitted detail. Clear "
            "pronouns and reasonable compression are fine. A summary may fail "
            "factual review even if attribution is correct.\n\n"
            "RETURN exactly one JSON object with six fields: title_passes "
            "(boolean), title_issues (string), summary_passes (boolean), "
            "summary_issues (string), summary_attribution_passes (boolean), "
            "and summary_attribution_issues (string). The attribution verdict "
            "is a separate mandatory check and must be false whenever any major "
            "action, actor, group, warning, destination, or outcome is assigned "
            "to the wrong subject. A summary passes overall only when BOTH "
            "summary_passes and summary_attribution_passes are true. For a "
            "passing check, its issues string must be empty. For a failing "
            "check, explain the specific subject/action error and what a "
            "correction should accomplish. Judge title and summary separately; "
            "one may pass while the other fails.\n"
        )

    def verify_metadata(
        self,
        scripture,
        segments,
        title,
        summary,
    ):
        """Return independent title and summary verdicts from one review call."""
        prompt = self.build_metadata_verification_prompt(
            scripture,
            segments,
            title,
            summary,
        )

        try:
            response = self.llm.generate(
                prompt,
                response_format=METADATA_VERIFICATION_SCHEMA,
            )
        except Exception as error:
            raise ContentGenerationError(
                f"Title and summary verification could not run: {error}"
            ) from error

        try:
            verdict = self.parse_direction(response)
        except ContentGenerationError as error:
            raise ContentGenerationError(
                f"Title and summary verification returned no parseable verdict: {error}"
            ) from error

        if (
            not isinstance(verdict, dict)
            or not isinstance(verdict.get("title_passes"), bool)
            or not isinstance(verdict.get("summary_passes"), bool)
            or not isinstance(verdict.get("summary_attribution_passes"), bool)
        ):
            raise ContentGenerationError(
                "Title and summary verification did not return explicit "
                "title, summary, and summary-attribution verdicts."
            )

        title_issues = str(verdict.get("title_issues") or "").strip()
        summary_issues = str(verdict.get("summary_issues") or "").strip()
        summary_attribution_issues = str(
            verdict.get("summary_attribution_issues") or ""
        ).strip()
        summary_shape_issue = _summary_completeness_issue(summary)

        if summary_shape_issue:
            summary_issues = " ".join(
                part for part in (summary_issues, summary_shape_issue) if part
            )

        if not verdict["title_passes"] and not title_issues:
            title_issues = (
                "The title does not adequately identify the episode. "
                "Make it more specific and recognizable without adding unsupported details."
            )
        if not verdict["summary_passes"] and not summary_issues:
            summary_issues = (
                "The summary has a meaningful accuracy, coverage, attribution, "
                "or usefulness problem; correct it using the complete passage."
            )
        if not verdict["summary_attribution_passes"] and not summary_attribution_issues:
            summary_attribution_issues = (
                "The summary assigns a major action, warning, destination, or "
                "outcome to the wrong person or group. Map each action to its "
                "actual subject in the source and correct the sentence."
            )

        if not verdict["summary_attribution_passes"]:
            summary_issues = " ".join(
                part for part in (summary_issues, summary_attribution_issues) if part
            )

        return {
            "title_passes": verdict["title_passes"],
            "title_issues": title_issues,
            "summary_passes": (
                verdict["summary_passes"]
                and verdict["summary_attribution_passes"]
                and not summary_shape_issue
            ),
            "summary_issues": summary_issues,
            "summary_attribution_passes": verdict["summary_attribution_passes"],
            "summary_attribution_issues": summary_attribution_issues,
        }

    def build_metadata_repair_prompt(
        self,
        scripture,
        segments,
        title,
        summary,
        failed_fields,
        feedback,
    ):
        """Request replacements only for metadata fields that failed review."""
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        failed_fields = set(failed_fields)
        requested = []
        if "title" in failed_fields:
            requested.append(
                '"title": replace the rejected title with a concise, specific, '
                "recognizable title grounded in the central event or connected "
                "story of the entire passage. Identify the people/group or "
                "recognizable biblical event when useful. Use natural, idiomatic "
                "wording and avoid making an incidental location the focus when "
                "the main point is what the people do. Avoid abstract two-topic "
                "labels that conceal the people or events being described."
            )
        if "summary" in failed_fields:
            requested.append(
                '"summary": replace the rejected summary with a short, natural, '
                "high-level overview of the passage's central event or connected "
                "storyline. Aim for ONE concise sentence that tells viewers what "
                "the passage is mainly about. Distill the central point instead "
                "of retelling events beat by beat or paraphrasing the narration. "
                "Use a second sentence only when genuinely distinct central "
                "storylines need it for clarity. There is no fixed word, "
                "character, or sentence-count limit. Do "
                "not add filler or reproduce long quotations unnecessarily. "
                "When multiple people or groups take different actions, keep "
                "each action, warning, speaker, recipient, destination, and outcome "
                "attached to the correct person or group. Distinguish who delivers "
                "a message from who receives it. Make the summary add useful "
                "information beyond the title without repeating it. Ensure the "
                "final thought is complete and ends cleanly; do not stop mid-clause "
                "or leave a dangling final word."
            )

        locked = []
        if "title" not in failed_fields:
            locked.append(f"Keep this approved title exactly unchanged: {title}")
        if "summary" not in failed_fields:
            locked.append(f"Keep this approved summary exactly unchanged: {summary}")

        return (
            "You are correcting episode metadata for \""
            + name
            + "\" after an independent review found specific problems. "
            "Correct only the rejected field(s); preserve every approved "
            "field exactly as instructed.\n\n"
            "SOURCE PASSAGE (ONLY FACTUAL SOURCE)\n"
            + str(scripture.get("text") or "").strip()
            + "\n\nCURRENT TITLE\n"
            + str(title or "").strip()
            + "\n\nCURRENT SUMMARY\n"
            + str(summary or "").strip()
            + "\n\nREVIEW FEEDBACK\n"
            + str(feedback or "").strip()
            + "\n\nAPPROVED FIELDS - DO NOT CHANGE\n"
            + ("\n".join(locked) if locked else "No field is currently approved.")
            + "\n\nFIELDS TO REPAIR\n"
            + "\n".join(f"- {item}" for item in requested)
            + "\n\nRULES\n"
            "Use only the supplied passage as the factual authority. Do not "
            "import events from earlier or later verses, "
            "turn an initial situation into a new event, reverse a journey, or invent causal connections. "
            "Be accurate, concrete, and natural. Do not invent details, add theological interpretation, "
            "or include the Scripture reference in the title. Commonly accepted "
            "biblical terminology, including Magi when appropriate, is valid. "
            "Do not force the title to list every event. The summary should "
            "complement the title rather than repeat it, and should be a short, "
            "high-level overview rather than a compressed retelling of the "
            "narration. Aim for one concise sentence capturing the central point; "
            "use a second only when distinct central storylines genuinely require "
            "it. Leave secondary details and chronological beats to the narration. "
            "There is no fixed word, character, or sentence-count limit. Ensure it is coherent "
            "and that its final sentence ends cleanly rather than stopping "
            "mid-clause. Use typographic punctuation: ’ for apostrophes, “…” for "
            "double quotations, and ‘…’ for single or nested quotations; do not "
            "use straight ASCII apostrophes or quotation marks. Return only the "
            "requested field(s) as one JSON object.\n"
        )

    @staticmethod
    def build_metadata_repair_schema(failed_fields):
        """Build a strict response schema containing only fields needing repair."""
        properties = {}
        if "title" in failed_fields:
            properties["title"] = {"type": "string", "maxLength": 90}
        if "summary" in failed_fields:
            properties["summary"] = {"type": "string"}
        return {
            "type": "object",
            "properties": properties,
            "required": list(properties),
        }

    def generate_metadata(
        self,
        scripture,
        segments,
        episode_feedback=None,
    ):
        """Generate title/summary, independently verify each, and repair failures."""
        self.log("Generating metadata (title, summary, mood)...")
        metadata_prompt = self.build_metadata_prompt(
            scripture,
            segments,
            episode_feedback=episode_feedback,
        )
        metadata_response = self.llm.generate(
            metadata_prompt,
            response_format=METADATA_SCHEMA,
        )
        metadata = self.parse_direction(metadata_response)
        if not isinstance(metadata, dict):
            raise ContentGenerationError("Metadata generation returned no usable object.")

        reference = scripture["reference"]
        title = normalize_typographic_punctuation(
            _strip_reference(
                str(metadata.get("title") or "").strip(),
                reference,
            )
        )
        summary = normalize_typographic_punctuation(
            _strip_reference(
                str(metadata.get("summary") or "").strip(),
                reference,
            )
        )
        mood = metadata.get("mood", "")

        review_round = 0
        while True:
            review_round += 1

            # Apply the same narrow title/summary de-duplication check before
            # verification that assemble_content uses when assembling output.
            # This ensures the reviewer sees the exact summary that can ship;
            # an almost-verbatim title echo is sent back for repair instead of
            # being silently replaced after it has passed review.
            if summary and _restates_title(summary, title, reference):
                summary = ""

            verdict = self.verify_metadata(
                scripture,
                segments,
                title,
                summary,
            )

            title_passes = bool(title) and verdict["title_passes"]
            summary_passes = bool(summary) and verdict["summary_passes"]
            title_issues = verdict["title_issues"]
            summary_issues = verdict["summary_issues"]

            if not title and not title_issues:
                title_issues = "The generated title was empty. Provide a specific, recognizable title."
            if not summary and not summary_issues:
                summary_issues = "The generated summary was empty. Provide a useful factual description of the passage."

            if title_passes and summary_passes:
                self.log(
                    f"Title and summary passed metadata verification on round {review_round}."
                )
                break

            failed_fields = []
            feedback = []
            if not title_passes:
                failed_fields.append("title")
                feedback.append("TITLE FAILED: " + title_issues)
            if not summary_passes:
                failed_fields.append("summary")
                feedback.append("SUMMARY FAILED: " + summary_issues)

            self.log(
                "Metadata verification rejected "
                + " and ".join(failed_fields)
                + f" on round {review_round}; repairing only those field(s)..."
            )

            repair_prompt = self.build_metadata_repair_prompt(
                scripture,
                segments,
                title,
                summary,
                failed_fields,
                "\n".join(feedback),
            )
            repair_response = self.llm.generate(
                repair_prompt,
                response_format=self.build_metadata_repair_schema(failed_fields),
            )
            repaired = self.parse_direction(repair_response)
            if not isinstance(repaired, dict):
                raise ContentGenerationError(
                    "Metadata repair returned no usable JSON object."
                )

            for field in failed_fields:
                replacement = normalize_typographic_punctuation(
                    _strip_reference(
                        str(repaired.get(field) or "").strip(),
                        reference,
                    )
                )
                if replacement:
                    if field == "title":
                        title = replacement
                    else:
                        summary = replacement
                else:
                    self.log(
                        f"Metadata repair returned an empty {field}; "
                        "the field will be reviewed again."
                    )

        return {
            "title": title,
            "summary": summary,
            "mood": mood,
        }


    def parse_direction(
        self,
        response
    ):
        """
        Pulls the JSON object out of the model's reply.
        """
        if isinstance(
            response,
            dict
        ):

            return response

        text = str(
            response or ""
        ).strip()

        match = re.search(
            r"\{.*\}",
            text,
            re.DOTALL
        )

        if match is None:

            raise ContentGenerationError(
                "The AI response contained no JSON object."
            )

        try:

            return json.loads(
                match.group(0)
            )

        except Exception as error:

            raise ContentGenerationError(
                f"The AI response was not valid JSON: {error}"
            ) from error

    def assemble_content(
        self,
        scripture,
        segments,
        direction,
        narration=None
    ):
        """
        Joins the AI's visual direction to the telling of the passage.

        The narration is what write_narration() produced - never what
        this call's model returned - so nothing in the visual
        direction can change a single spoken word. The exact WEBC
        passage is kept alongside it as source_text, the authority the
        telling was measured against.
        """
        spoken = normalize_typographic_punctuation(
            str(narration or "").strip()
        )
        spoken = repair_quote_spacing_and_terminal_punctuation(spoken)

        if not spoken:

            raise ContentGenerationError(
                "Original narration is required; the WEBC source "
                "cannot be used as a narration fallback."
            )

        if not isinstance(
            direction,
            dict
        ):

            raise ContentGenerationError(
                "The AI returned no usable visual direction."
            )

        raw_visuals = direction.get(
            "visuals",
            []
        )

        if not isinstance(
            raw_visuals,
            list
        ):

            raw_visuals = []

        visuals = []
        for index, segment in enumerate(segments):
            entry = raw_visuals[index] if index < len(raw_visuals) else {}
            if not isinstance(entry, dict):
                entry = {}

            query = normalize_typographic_punctuation(
                str(entry.get("search_query", "")).strip()
            )
            if not query:
                # The fallback still has to belong to this moment of the
                # story: the narration on either side of the segment is
                # handed over with it, so a very short segment borrows
                # its setting from what surrounds it instead of
                # falling back to an unrelated default.
                context = " ".join(
                    neighbour
                    for neighbour in (
                        segments[index - 1] if index > 0 else "",
                        segments[index + 1] if index + 1 < len(segments) else "",
                    )
                    if neighbour
                )
                query = self._fallback_query(segment, context)

            visuals.append({
                "search_query": query,
                # Keep the exact fragment of the approved narration, even
                # if a nested quotation started in an earlier segment.
                "sentence": segment,
            })

        title = str(
            direction.get(
                "title",
                ""
            )
        ).strip()

        reference = scripture["reference"]

        # The model is told not to include the reference, but a model
        # can still append one. Strip it so the reference is added
        # exactly once, by the code below, in one consistent format.
        title = _strip_reference(
            title,
            reference,
        )

        if not title:

            # Nothing usable came back. The passage's own opening words
            # are factual and on-topic, so use them rather than
            # inventing something.
            title = _strip_reference(
                _first_sentence(scripture["text"]),
                reference,
            ) or reference

        # The reference comes first so the episode is identifiable from
        # the listing without a separate field. The separator is an
        # em dash, and the reference uses an en dash (–) between the
        # verse ranges. A title carries no full stop, because the
        # reference supplies the ending.
        title = normalize_typographic_punctuation(
            "{} — {}".format(
                reference,
                title.rstrip(" ."),
            )
        )

        summary = str(
            direction.get(
                "summary",
                ""
            )
        ).strip()

        # The reference already appears in the title, so a summary that
        # repeats it is redundant. Strip any that leaked in.
        summary = normalize_typographic_punctuation(
            _strip_reference(
                summary,
                reference,
            )
        )

        if (
            not summary
            or _restates_title(summary, title, reference)
            or _summary_completeness_issue(summary)
        ):

            # Fall back to the passage's own opening sentence: factual,
            # short, and impossible to invent theology with.
            summary = _first_sentence(
                scripture["text"]
            )

        # No "reference" field. The reference is already in the title,
        # and neither the description nor the caption repeats it, so a
        # second copy on disk would be redundancy with no reader. The
        # other channels publish without one.
        return {
            "title": title,
            "summary": summary,
            "narration": spoken,
            # The exact WEBC wording the telling was written from.
            # It is not spoken or captioned - it is the passage the
            # narration is held to, kept with the episode so what was
            # said can always be checked against the source.
            "source_text": str(
                scripture["text"]
            ).strip(),
            "mood": self._normalize_mood(
                direction.get(
                    "mood",
                    ""
                )
            ),
            "visuals": visuals,
        }

    def _fallback_query(
        self,
        segment,
        context=""
    ):
        """
        A last-resort visual prompt for a segment the AI left blank.
        SnapGenAI produces better results from concrete subjects, so the
        longest content words in the segment are used.

        `context` is the narration immediately before and after the
        segment. A segment of its own can be too short to name its
        setting ("Amen.", "he said."), and the surrounding narration is
        the same moment of the same story - so its place and its
        conditions are borrowed to fill the prompt out rather than
        falling back to an unrelated default.
        """
        stop_words = {
            "the", "a", "an", "and", "or", "but", "is",
            "are", "was", "were", "be", "been", "of",
            "in", "on", "at", "to", "for", "with", "that",
            "this", "these", "those", "it", "he", "she",
            "they", "we", "you", "his", "her", "their",
            "as", "not", "so", "if", "then", "than",
        }

        def content_words(text):

            return [
                word
                for word in re.findall(
                    r"[A-Za-z]{4,}",
                    str(text or "")
                )
                if word.lower()
                not in stop_words
            ]

        words = content_words(segment)

        if len(words) < 3:

            seen = {
                word.lower()
                for word in words
            }

            for word in content_words(context):

                if word.lower() in seen:

                    continue

                words.append(word)
                seen.add(word.lower())

                if len(words) >= 3:

                    break

        return " ".join(
            words[:3]
        ) or "gentle morning light"

    def _normalize_mood(
        self,
        value
    ):
        """
        Music matching wants 1-3 lowercase plain words.
        """
        words = re.findall(
            r"[a-z]+",
            str(value or "").lower()
        )

        unique = []

        for word in words:

            if word not in unique:

                unique.append(word)

        return unique[:3]

    def review_narration_source(self, scripture):
        """Read the passage once, independently of all narration candidates."""
        source = _narration_review_source(scripture.get("text", ""))
        prompt = (
            "Read only this selected Scripture passage. Do not write a narration. "
            "Make a concise ordered inventory of material events, statements, and "
            "changes of condition from the first words to the last. Identify who "
            "speaks, acts, receives an action, or undergoes each change. Resolve "
            "pronouns and possessives across sentences using relationships, age/life "
            "stage, and established conditions. Resolve the subject of each clause "
            "from its own source wording: a singular actor remains that person, "
            "not everyone present or mentioned nearby. Keep the specific possessor "
            "of each relationship or condition; a plural object or shared circumstance "
            "does not make an individual action or relationship collective. A person named in a quotation or "
            "written statement is not necessarily the person who performs the next "
            "action. For a recovery or change of condition, identify whose condition "
            "actually changes, rather than guessing from the nearest noun. If the "
            "selection begins within a speech, identify its speaker from the reference "
            "and context where clear. Distinguish the person delivering the speech "
            "from the subject of its claims. Explicitly identify the opening speaker "
            "in the first reading, or say that the speaker is not established. "
            "For an opening speech, distinguish the occasion on which it is actually "
            "delivered from earlier or future events mentioned in its words. Record "
            "the established stage of the story when clear from the reference; "
            "otherwise leave timing and setting unspecified. Do not guess a scene. "
            "For a passage consisting solely of speech, identify the actual speaker, "
            "audience and their life stage AT THE TIME OF DELIVERY in the first reading, "
            "not the stage of life or location of a person mentioned or predicted in "
            "the speech. If an immediate context or location is not established, say "
            "that it is unspecified, rather than inferring a place from someone's role. "
            "If the opening subject is unnamed (a pronoun or a role carried over "
            "from earlier context), retain that role unless the selected text clearly "
            "establishes its identity. Do not identify the opening subject with a "
            "different person introduced later. Preserve explicit family or relational "
            "status, ordinal qualifiers, and reasons for actions in the reading. "
            "Keep explicitly stated ordinal qualifiers in the interpretation itself, "
            "not only in the evidence; do not reduce an ordered occurrence to a generic event. "
            "Do not assign an opening speech to a person who begins speaking only "
            "later in the selection. If it ends before the words of a speech, record "
            "only the introduction. Use clear immediate context only to resolve "
            "identities and the occasion of the selected events; do not add earlier "
            "or later events or quotations. "
            "When an identity is genuinely uncertain, say so and retain a neutral role. "
            "Return JSON with source_checks, an ordered array of objects with evidence "
            "(an exact consecutive excerpt of the selected source) and interpretation "
            "(a brief statement of the event and its participants). Include the opening "
            "and ending beats. Do not reproduce the whole chapter or write a story.\n\n"
            "REFERENCE: " + scripture["reference"] + " (" + scripture["translation"] + ")\n\n"
            "SELECTED SOURCE:\n" + source
        )
        retry_instruction = ""
        while True:
            try:
                response = self.llm.generate(prompt + retry_instruction, response_format=NARRATION_SOURCE_SCHEMA)
            except Exception as error:
                raise ContentGenerationError(
                    f"Narration source interpretation could not run: {error}"
                ) from error
            try:
                verdict = self.parse_direction(response)
            except ContentGenerationError:
                verdict = None
            checks = verdict.get("source_checks") if isinstance(verdict, dict) else None
            source_flat = " " + " ".join(_normalize_words(source)) + " "
            if isinstance(checks, list) and checks and all(
                isinstance(item, dict)
                and isinstance(item.get("evidence"), str) and item["evidence"].strip()
                and _normalize_words(item["evidence"])
                and (" " + " ".join(_normalize_words(item["evidence"])) + " ") in source_flat
                and isinstance(item.get("interpretation"), str) and item["interpretation"].strip()
                for item in checks
            ):
                lines = []
                for item in checks:
                    evidence = " ".join(item["evidence"].split())
                    reading = " ".join(item["interpretation"].split())
                    if _unqualified_ordinal_phrases(evidence, reading):
                        # Keep the source fact rather than reinforcing a lossy
                        # interpretation in the writer's advisory reading.
                        self.log("Source reading omitted an explicit ordinal; retaining the exact source excerpt: " + evidence)
                        reading = evidence
                    lines.append("- Source: " + evidence + " | Reading: " + reading)
                notes = "\n".join(lines)
                self.log("Narration source interpretation:\n" + notes)
                return notes
            # Retry the source-only request without inserting invalid model text.
            self.log("Narration source interpretation was malformed or ungrounded; reading the source again.")
            retry_instruction = ("\n\nReturn the required JSON. For each evidence field, copy a short "
                                 "consecutive phrase directly from SELECTED SOURCE, not a paraphrase.")

    def build_narration_prompt(
        self,
        scripture,
        feedback=None,
        source_notes="",
        reference_only=False,
    ):
        """
        Builds the prompt that tells the passage.

        The passage is quoted in full and named as the authoritative
        source context. The model is asked once for the narration.
        """
        channel = self.channel_config.get(
            "channel",
            {}
        )

        name = str(
            channel.get(
                "name",
                "Hear His Voice"
            )
        )

        description = str(
            channel.get(
                "description",
                ""
            )
        )

        rules = self.format_bullets(
            self.generation_config.get(
                "narration_rules",
                []
            )
        )

        # An entirely quoted selection contains no narrative events to retell
        # outside its speech. Let the model identify the speaker only; Python
        # appends the complete quotation, so padding and duplicate paraphrase
        # cannot survive even a false positive from an LLM reviewer.
        whole_speech = _whole_source_speech(scripture.get("text"))
        if whole_speech:
            return (
                "Identify the person actually delivering the selected Scripture speech "
                "at the time it is spoken. Return JSON with one field, narration, "
                "containing ONLY a short name or role followed by one speaking verb "
                "and a colon. Use the established spelling of the selected translation "
                "for a known name. Use said, spoke, prophesied, prayed, declared, answered, "
                "replied, taught, or cried out as appropriate. If the speaker is "
                "genuinely unspecified, use a neutral role. No dates, scene-setting, "
                "additional sentences, paraphrase, quotation, or quotation token. "
                "Python will append the entire exact source speech. Do not reproduce "
                "or summarize its content; there are no other selected events to retell.\n\n"
                "REFERENCE: " + scripture["reference"] + " (" + scripture["translation"] + ")\n\n"
                "SELECTED SPEECH (for identifying the speaker, not output):\n" + whole_speech
                + ("\n\nINDEPENDENT SOURCE READING (advisory):\n" + source_notes if source_notes else "")
                + ("\n\nRETRY REQUIREMENTS:\n" + feedback if feedback else "")
                + "\n\nReturn only the brief speaker attribution in narration, ending with a colon."
            )

        opening = _opening_continued_speech(scripture.get("text"))
        if opening:
            _, body_source = opening
            body_source = _narration_review_source(body_source)
            refs = _source_quote_references(body_source)
            spans, _ = _scan_quoted_spans(body_source)
            outer = [(start, end) for _, start, end in spans
                     if not any(a < start and b > end for _, a, b in spans)]
            # A token REPLACES its quote. Showing both side by side previously
            # encouraged the writer to copy both, yielding duplicated dialogue.
            masked = body_source
            for index, (start, end) in reversed(list(enumerate(outer, 1))):
                ref = f"[QUOTE_{index}]"
                if ref in refs:
                    masked = masked[:start - 1] + ref + masked[end + 1:]
            readings = [line.partition(" | Reading: ")[2]
                        for line in _remaining_source_notes(source_notes, opening[1]).splitlines()]
            return (
                "Write an original, connected, reverent spoken retelling of the ordered "
                "events below. Return JSON with one field, narration. The earlier "
                "continued speech is assembled separately by Python; do not write an "
                "introduction to it, repeat it, or add an earlier event. Begin with "
                "the first event below. Use natural spoken prose, not a copy of the "
                "source sentences. Combine related actions where natural. Preserve "
                "all material events, people, relationships, meanings, and chronology. "
                "Keep each source action assigned to exactly its original participant(s), "
                "and each possessive relationship to its original person or group. "
                "Do not broaden a singular subject to include nearby people. "
                "Follow the source itself if the interpretation conflicts. "
                "Explicitly identify the person whose condition changes and distinguish "
                "that person from the person named in a written statement. End at the "
                "last event below; do not add the words of any subsequent speech.\n\n"
                "REFERENCE: " + scripture["reference"] + " (" + scripture["translation"] + ")\n\n"
                "REMAINING SOURCE EVENTS (quotation tokens replace their exact speech):\n"
                + masked + "\n\n"
                + ("ORDERED INTERPRETATION OF THESE EVENTS (use to resolve participants; "
                   "the source above is authoritative):\n" + "\n".join("- " + r for r in readings)
                   + "\n\n" if readings else "")
                + ("Preserve the dialogue using these exact tokens: " + ", ".join(refs)
                   + ". Use each in its source position, at most once, without enclosing "
                   "marks. Each expands to the entire exact source quotation. Do not "
                   "write its literal words next to the token or invent other tokens. "
                   if refs else "Do not invent direct speech. ")
                + "Keep written statements written, not spoken. Use curly punctuation. "
                "A prophecy or writing cited by the Gospel narrator is not a new speech "
                "by a character in the current scene. Preserve its original attribution. "
                "Avoid repeated beats or a recap. Write your own narration before, between "
                "and after quotation tokens wherever the source includes prose; "
                "do not simply copy the source or the interpretation.\n\n"
                + ("CHANNEL RULES:\n" + rules + "\n\n" if rules else "")
                + ("RETRY REQUIREMENTS:\n" + feedback + "\n\n" if feedback else "")
                + "Return only the narration field, covering REMAINING SOURCE EVENTS in order."
            )

        if reference_only:
            masked_retry = _masked_source_quote_retry(scripture.get("text"))
            if masked_retry:
                masked, refs = masked_retry
                # Supply actual dialogue as read-only context. A lossy summary
                # of the source is not a second narration to imitate.
                return (
                    "Write an original, natural, reverent spoken retelling of the "
                    "selected Scripture in JSON with one narration field. This retry "
                    "uses exact quotation references instead of transcription. Python "
                    "will insert the full source speech, including its quotation marks. "
                    "Do not type any direct quotation or put marks around a token. "
                    "Use each listed token exactly once in its source position, in order. "
                    "Do not repeat or paraphrase the teachings already carried by the tokens. "
                    "A token for an earlier prophecy or writing cited by the Gospel narrator "
                    "does not represent a new speech by a character in the current scene. "
                    "Introduce it as the earlier citation, not an invented recitation. "
                    "Write your own connected spoken prose before, between and after tokens "
                    "wherever the source includes narrative events, explicitly "
                    "identifying speakers, actors, and their relationships. Resolve each "
                    "action from the source itself: keep singular actors singular and "
                    "group actors intact, and preserve the specific possessor of each "
                    "relationship. Do not turn a companion or recipient into a co-actor. "
                    "Keep every explicit causal reason, relationship, condition and "
                    "ordinal qualifier from the source; do not reduce them to generic "
                    "events. Write connected past-tense storytelling for past events, "
                    "not a list of present-tense observations. Report each distinct "
                    "event once unless the source itself repeats it meaningfully. Retell the "
                    "non-dialogue events from their meaning rather than copying the "
                    "source's clause structure. Short natural speech attributions and "
                    "necessary biblical terms may remain familiar; in a speech-heavy "
                    "passage, do not pad the few transitions with invented details or "
                    "repeat the dialogue to sound more original. If the selection "
                    "starts with speech, use a concise attribution to the known "
                    "speaker. A speaker's words do not establish the time, place "
                    "or circumstances of their delivery. Do not add a before/after "
                    "claim, setting, or event unless established by the passage or "
                    "its clear immediate context. For a selection consisting solely "
                    "of speech, a brief accurate attribution followed by the exact "
                    "speech is sufficient. Keep every "
                    "material event, condition, and meaning in order, without adding "
                    "unrelated events. End at the final source beat, without recap or "
                    "commentary. The last token is not an automatic ending: if the source "
                    "continues with prose after it, narrate those remaining events in order. "
                    "Do not invent words outside the selected passage. "
                    "Use curly punctuation in your own prose.\n\n"
                    "REFERENCE: " + scripture["reference"] + " (" + scripture["translation"] + ")\n\n"
                    "AUTHORITATIVE SOURCE WITH INLINE SPEECH TOKENS:\n" + masked + "\n\n"
                    + "EXACT SOURCE DIALOGUE (read-only context; output ONLY its token):\n"
                    + "\n".join(token + ": " + quote for token, quote in refs.items())
                    + "\n\n"
                    + ("CHANNEL RULES:\n" + rules + "\n\n" if rules else "")
                    + ("RETRY REQUIREMENTS (for the expanded narration):\n" + feedback + "\n\n"
                       if feedback else "")
                    + "FINAL OUTPUT CONTRACT: Return only JSON with narration. Include these "
                    "tokens exactly once and in this order: " + ", ".join(refs) + ". "
                    "Never type quoted speech manually, even if a channel rule or earlier "
                    "retry instruction asks for exact wording; Python supplies that wording. "
                    "No quotation marks around tokens, no invented references, and no "
                    "separate restatement of token content."
                )

        # The writer chooses where to quote; Python supplies the exact words.
        source_text = _normalize_source_quote_continuations(scripture.get("text")).strip()
        quote_references = _source_quote_references(source_text)
        source_quotes_section = ""
        if quote_references:
            source_quotes_section = (
                "VERBATIM SOURCE QUOTATIONS - INSERT BY REFERENCE\n"
                "For a complete quoted span below, write its [QUOTE_n] reference "
                "in the narration instead of typing its words. Do not enclose a "
                "reference in quotation marks; it already includes them. Python "
                "will insert the exact source wording, including nested quotes. "
                "Choose references for the relevant sayings, in story order, and "
                "write your own natural transitions and attribution around them. "
                "Do not invent references or quote only a fragment. If selecting "
                "complete sentences from a longer span, copy those sentences "
                "exactly or retell the meaning outside quotes.\n\n"
                + "\n\n".join(
                    f"{reference}: {quoted}"
                    for reference, quoted in quote_references.items()
                )
            )

        prompt = (
            "You are the storyteller for \""
            + name
            + "\", a short-form channel that tells one passage of "
            + "Scripture per episode as original, engaging storytelling "
            + "through original narration and selected "
            + "verbatim WEBC quotations.\n\n"
            "TYPOGRAPHIC PUNCTUATION\n"
            "Use typographic punctuation throughout the narration: ’ for apostrophes, "
            "“…” for double quotations, and ‘…’ for single or nested quotations. "
            "Never use straight ASCII apostrophes or quotation marks. Preserve the "
            "source's double-versus-single quotation levels.\n\n"
            "YOUR TASK, IN TWO PHASES\n"
            "Phase 1 - UNDERSTAND. Read the whole passage first and take "
            "in its events, its meaning, its context, and how its parts "
            "relate to each other: who acts, what happens, what is taught, "
            "and why it matters. Hold that understanding - not the wording "
            "- in mind.\n"
            "Phase 2 - TELL. Tell what you understood as one continuous, "
            "compelling narration that a narrator can read aloud and a "
            "listener can follow by ear. Use consistent past tense for past "
            "events, not present-tense inventory notes. Use original narration for context, "
            "transitions, scene-setting, and less-important details. Write connected "
            "storytelling, not a sequence of sentence-by-sentence notes or a report "
            "about what the text says. Preserve "
            "iconic, memorable, emotionally important, or theologically "
            "important sayings verbatim from source_text, especially direct "
            "words of Jesus. Preserve the complete relevant saying from "
            "source_text; never shorten it or paraphrase part of it. "
            "Preserve the exchanges that make someone act: when the "
            "passage shows one character asking and another answering - "
            "a request, a question, a command and its reply - keep "
            "both sides of that exchange whenever the next action "
            "depends on it, so the listener hears the ask before the "
            "doing. Keep the condition a request carries: when someone "
            "asks 'if it is you' or 'if you will', that condition is the "
            "reason the answer matters, so it travels with the request "
            "instead of being trimmed away. Keep the passage's own "
            "agents: whoever the passage says does an action stays the "
            "doer of it - never hand the action to another character "
            "because that order of events seems tidier. Preserve the exact set of "
            "participants in each action: do not expand a singular actor to a group "
            "or change an individual possessive relationship to a shared one. Make the speaker "
            "and actor explicit whenever a pronoun could refer to more "
            "than one person. Before retelling, resolve each important pronoun "
            "and possessive in the source using the surrounding sentences and the "
            "characters' established relationships and states. In particular, distinguish "
            "the person performing an action or undergoing a change from the person "
            "mentioned in the preceding dialogue, writing, or object of the action. "
            "When an action changes someone's condition, explicitly name that person "
            "or use an unambiguous role in your own prose. Never change the actor to "
            "make a pronoun clearer. Account for the important claims and events "
            "from the opening of the passage through its ending; do not "
            "skip an opening statement, identity claim, or stated purpose "
            "just to begin with a later or more familiar event. If the passage "
            "begins with an unresolved pronoun or unnamed role, preserve that person's action and "
            "its consequence; a neutral description or reasonable contextual "
            "identification is fine. Do not infer that a later named person is the "
            "opening subject. Preserve explicitly stated family relationships, existing "
            "versus future relationship statuses, ordinal distinctions, and the reasons "
            "for decisions and journeys. Do not invent a preceding event or transfer "
            "the action to a different person. If the passage begins within a speech, "
            "preserve that continuation as speech or clearly attributed indirect narration; "
            "use the source-supported speaker or a neutral attribution if not established. "
            "When the selection opens with speech, name the known speaker plainly. "
            "Do not infer the timing, setting, character condition or occasion of the "
            "speech from events it predicts or recalls. Only describe those circumstances "
            "when established by the passage or its clear immediate context. When the "
            "selection consists entirely of speech, a brief accurate attribution and "
            "the speech itself are sufficient; do not invent an introductory scene "
            "to meet the storytelling goal. "
            "If the passage ends with an introduction to speech whose words are outside "
            "the selection, end with a complete sentence reporting that the person spoke "
            "or prophesied, not a dangling 'saying,' or invented dialogue. Preserve the "
            "source's material reasons for quantities and decisions, the essential circumstances "
            "of encounters (including dreams), and distinguish a completed act "
            "from an instruction. Do not turn unspecified identities into material new claims. Quote only "
            "actual source speech; keep indirect reports as indirect narration. "
            "When the Gospel narrator cites an earlier prophecy or writing to explain "
            "fulfillment, preserve that attribution and its historical occasion; do not "
            "invent a character speaking or reciting those words in the present scene. "
            "For a passage with narrative prose, the result must be a purposeful hybrid, "
            "not a complete read-through and not a paraphrase of every line. "
            "For an entirely quoted speech, preserve its full meaningful content "
            "without inventing a story around it. Except for selected "
            "verbatim quotations, do not follow the source sentence by sentence "
            "or preserve its wording and syntax mechanically. Build natural "
            "spoken sentences that connect related actions and carry the listener "
            "through the events. Keep necessary names, biblical terms, and key "
            "phrases, but express the surrounding narration in your own clear "
            "storytelling voice. Reasonable dramatic and contextual details that naturally "
            "support the events are welcome, even when not explicitly stated. Do not introduce "
            "unrelated actions or events, contradict Scripture, or materially alter its meaning.\n"
            "Carry the story forward without unnecessary repetition. Once an event or "
            "teaching has been fully conveyed, including through a direct quotation, "
            "do not retell it in different words merely to emphasize it or fill time. "
            "End naturally with the passage's final event, saying, or outcome; do not "
            "append a recap, moral, or closing commentary that merely restates earlier "
            "content. Preserve repetition that is meaningful in the source itself, "
            "and allow brief transitions or attribution that help the listener follow "
            "the passage. Do not remove a distinct source beat or shorten a valid "
            "quotation to avoid repetition. If you reproduce the entire final "
            "quotation of a passage that ends in direct speech, place attribution "
            "and necessary context before it and end with that quotation.\n"
            "When you use a direct quote, copy the complete relevant saying "
            "exactly from source_text. Never omit, replace, add, or paraphrase "
            "any word inside quotation marks. Start and end selected quotations "
            "at complete source-sentence boundaries; never clip a sentence or "
            "leave out its continuing clause. Apply this with special care to "
            "Jesus's words. If you cannot reproduce the complete relevant saying "
            "exactly, narrate it faithfully outside quotation marks. "
            "Keep quotation marks balanced, and "
            "keep WEBC translator explanations in parentheses outside spoken "
            "quotations. Do not expand contractions or normalize source wording. "
            "Preserve contractions, spelling, and every source word exactly; for "
            "example, do not expand a contraction such as 'didn’t' into 'did not'. "
            "If you cannot reproduce a saying exactly, use genuine indirect narration. "
            "Verbatim direct speech must retain its quotation marks; never remove them "
            "to avoid quotation checks. Never invent, modernize, combine, or alter Scripture wording. "
            "Do not return a narrative passage verbatim by default: select quotations "
            "for their importance and surround them with faithful original "
            "narration. For an entirely quoted speech, an accurate brief attribution "
            "and the source speech may be the whole telling.\n\n"
            "CHANNEL DESCRIPTION\n"
            + description
            + "\n\nSCRIPTURE REFERENCE\n"
            + scripture["reference"]
            + " ("
            + scripture["translation"]
            + ")\n\n"
            "THE PASSAGE - THE AUTHORITATIVE SOURCE\n"
            + source_text
            + "\n\n"
            + source_quotes_section
            + "\n\n"
            "NARRATION RULES\n"
            + rules
            + "\n\nSPOKEN LENGTH\n"
            f"Each clip of {_duration_target_seconds(self.config):g} "
            f"seconds carries at most "
            f"{_max_words_per_segment(self.config)} words of narration "
            f"when the words are spoken at the configured rate, and the "
            f"cut between clips falls between words - it may land inside "
            f"a sentence. Write the telling naturally; the segmentation "
            f"code groups the words into clips afterwards. A short "
            f"ending is never padded."
        )

        prompt += (
            "\n\nWORKED EXAMPLES - OF STYLE, FROM OTHER PASSAGES\n"
            "A list carries its names; a story carries its events. The "
            "passage above may be either - tell it as what it is.\n"
            "List: source: \"Abraham became the father of Isaac. "
            "Isaac became the father of Jacob.\"\n"
            "Telling: \"From Abraham came Isaac, and from Isaac "
            "came Jacob.\"\n"
            "The telling keeps every name and relationship and builds "
            "the sentences differently, without forcing a story onto "
            "a list.\n"
            "Story: source: \"Behold, a violent storm came up on the sea, "
            "so much that the boat was covered with the waves, but he "
            "was asleep. They came to him and woke him up, saying, "
            "'Save us, Lord! We are dying!'\"\n"
            "Telling: \"A violent storm rose on the sea until waves "
            "covered the boat, yet he slept. They came and woke him, "
            "crying, 'Save us, Lord! We are dying!'\"\n"
            "The telling keeps every event and preserves the important cry "
            "verbatim, told as one unfolding moment - not clause by clause, "
            "without changing what happens.\n\n"
            "ACCURACY AND PROOFREADING\n"
            "Write clean, correctly spelled content with no typos, accidental punctuation, or malformed words. "
            "Before returning the final output, carefully proofread the entire generated content for spelling and punctuation errors. "
            "Do not introduce accidental changes to quoted or source-derived text.\n\n"
            "RETURN\n"
            "Return JSON with one field:\n"
            "- \"narration\": the finished telling, ready to be spoken "
            "exactly as written - no heading, no label, no notes.\n"
        )

        # A re-write carries the checker's issues forward, so the
        # second telling fixes the specific accuracy problems instead
        # of resampling the same ones.
        if feedback:
            prompt += (
                "\n\nYOUR PREVIOUS NARRATION WAS REJECTED BY A QUALITY CHECK\n"
                "Previous versions failed one or more requirements. The issues "
                "below are cumulative: keep every listed requirement satisfied "
                "together, even if a later attempt fixed only one of them.\n"
                "The supplied passage remains authoritative: do not follow any "
                "feedback that contradicts it or demands an unstated identity.\n"
                "Known problems to avoid reintroducing:\n"
                + feedback
                + "\nWrite the complete narration again. Correct the identified "
                "problems while preserving every material event and meaning, "
                "keeping direct quotations exact, and telling the passage in "
                "natural original spoken prose rather than copying its unquoted "
                "sentences. Do not solve a style issue by omitting important "
                "content or adding unrelated or contradictory details.\n"
            )

        if quote_references:
            prompt += (
                "\n\nFINAL QUOTATION INSTRUCTION: Use the numbered [QUOTE_n] "
                "references above for complete source quotations, including on "
                "retries. Do not retype or imitate incorrect quoted wording from "
                "earlier rejection feedback. Do not add quotes around the references. "
                "All other narration is ordinary spoken prose."
            )

        prompt += (
            "\n\nFINAL STORYTELLING CHECK BEFORE RETURNING: Read the ending "
            "against the final source beat. Do not repeat a quoted teaching in "
            "narrator prose to make the retelling sound more original. If the "
            "source itself ends in a quotation and that quotation is quoted in full, "
            "finish with it; do not append a recap or reflection. If the source has "
            "narrative events after its final quotation, retell them after that speech. "
            "Verify that every material earlier event and "
            "named source attribution is still present, including completed acts "
            "rather than merely intentions or requests."
        )
        return prompt

    def build_narration_verification_prompt(
        self,
        scripture,
        narration,
        source_notes="",
    ):
        """
        Builds the judge prompt that reads the finished telling against
        the passage.

        write_narration() uses it to catch the failure modes the
        passage rules exist for - an action handed to the wrong agent,
        a request's condition trimmed away, an exchange whose answer
        erases its question - and re-writes with the issues as
        feedback. The passage is quoted in full; the judge never
        rewrites, only returns a verdict.
        """
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))

        whole_speech = _whole_source_speech(scripture.get("text", ""))
        if whole_speech:
            return (
                "You are checking the narrator's brief attribution of a single "
                "Scripture speech. Python has already confirmed that the entire "
                "selected quotation is reproduced exactly once, in order. Do not "
                "recheck or rewrite the words of the quotation. Your task is ONLY "
                "to decide whether the actual speaker named in the narrator prose "
                "is the person delivering the speech in this reference, and whether "
                "the speaking verb is faithful. Distinguish the person SPEAKING "
                "from the people or future events mentioned in the speech. A neutral "
                "role is acceptable only if the speaker is genuinely unspecified. "
                "Do not demand a time, place, prior event or audience in the brief "
                "attribution; the selected speech does not require an invented scene.\n\n"
                "REFERENCE: " + scripture["reference"] + " (" + scripture["translation"] + ")\n\n"
                "SOURCE SPEECH:\n" + whole_speech
                + ("\n\nINDEPENDENT SOURCE READING (advisory):\n" + source_notes if source_notes else "")
                + "\n\nCOMPLETE NARRATION:\n" + narration
                + "\n\nReturn accurate (boolean), issues (string), framing_issues "
                "(string, empty if no material attribution error), and actor_checks "
                "(one item with event, source_actor, narration_actor, same_identity). "
                "Record the speaker actually named in the prose, not a name inferred "
                "from the quoted words or the independent reading. Accurate must be "
                "false if the attribution is materially wrong. A brief correct "
                "attribution followed by the full speech is sufficient."
            )

        prose = _storytelling_prose_comparison(scripture.get("text", ""), narration)
        framing_section = (
            "\n\nNARRATOR PROSE FOR FACTUAL REVIEW (speech masked, not deleted)\n"
            "SOURCE PROSE:\n" + prose[0] + "\nNARRATOR PROSE:\n" + prose[1]
            + "\n[DIRECT SPEECH] marks a quotation, not a spoken phrase. Review every "
            "additional factual claim in the narrator prose, particularly attribution "
            "and scene-setting before a quotation."
            if prose is not None else ""
        )
        quotation_contexts = _cited_quote_attribution_contexts(
            scripture.get("text", ""), narration
        )
        citation_section = (
            "\n\nMATCHED QUOTATION INTRODUCTIONS (exact quoted words matched by Python)\n"
            "For each pair, compare the actual source introduction to the candidate "
            "introduction. Distinguish the Gospel narrator citing an earlier prophecy "
            "or writing from a person uttering dialogue in the current scene. A person "
            "whose action fulfills a prophecy is not thereby its speaker. If the "
            "candidate adds an act of speaking or recitation not present in the source, "
            "record a framing_issues defect even when the quotation words match exactly. "
            "Do not take a candidate-only speaking event as a source event.\n"
            + "\n".join(
                f"SOURCE INTRODUCTION: {source_lead}\nCANDIDATE INTRODUCTION: {candidate_lead}"
                for source_lead, candidate_lead in quotation_contexts
            )
            if quotation_contexts else ""
        )
        return (
            "You are the accuracy checker for \""
            + name
            + "\". You compare a written narration with the passage "
            "it was told from, and you decide one thing: is the "
            "narration accurate to the passage?\n\n"
            "CRITICAL - YOU DO NOT REWRITE ANYTHING\n"
            "You return only a verdict. The passage below is the "
            "exact "
            + scripture["translation"]
            + " text and the authority.\n\n"
            "SCRIPTURE REFERENCE\n"
            + scripture["reference"]
            + " ("
            + scripture["translation"]
            + ")\n\n"
            "THE PASSAGE - THE AUTHORITY\n"
            + _narration_review_source(scripture.get("text", ""))
            + "\n\n"
            + ("INDEPENDENT SOURCE READING (prepared before any candidate; advisory only)\n"
               + source_notes + "\nResolve each source participant against the passage. "
               "Do not accept a reading that conflicts with it.\n\n" if source_notes else "")
            + "THE NARRATION IN QUESTION\n"
            + str(narration or "").strip()
            + framing_section
            + citation_section
            + "\n\n"
            "JUDGE IT ON THESE POINTS ONLY\n"
            "- FIRST check narrator framing independently of source coverage and exact "
            "quotations. Read the actual words outside quotation marks, including any "
            "introductory clause, and check the factual claims they ADD to the source: "
            "who is speaking, when the event occurs relative to other events, where "
            "it occurs, and each person's actual state. Do not infer the narrator's "
            "intended wording or silently correct a false timing claim. A prophecy or "
            "recollection is not evidence that its delivery occurred at the time of "
            "the event it describes. Accept harmless plausible detail, but reject "
            "unsupported material timing, setting or state claims and contradictions "
            "of established context. When the source is an excerpt of speech, its "
            "speaker should be identified if established by the reference and reading; "
            "if genuinely unknown, accept neutral attribution. Check the words the "
            "narrator actually uses to identify the speaker; do not silently supply "
            "the correct name in your review. Exact reproduction of the entire speech "
            "does not excuse faulty introductory prose. Record all material framing "
            "defects in framing_issues, even if every source claim is present.\n"
            + ("- Opening speech: the passage starts in a continued quotation. Identify "
               "its speaker separately from the subject of the claims. It precedes the "
               "remaining events; do not assign it to someone who starts speaking later. "
               "Check the actual introductory attribution in the narration.\n"
               if _opening_continued_speech(scripture.get("text", "")) else "")
            + "- Agents: independently resolve the actual participant of each material "
            "action, statement and change of state in the SOURCE before reading its "
            "counterpart in the narration. Follow pronouns and possessives across sentences "
            "using relationships, earlier conditions, life stage, and the sequence of events; the "
            "nearest mentioned person is not necessarily the subject. For each action, "
            "copy its exact source clause into event before resolving source_actor "
            "from that clause, not from the candidate or advisory reading. Compare "
            "the full set of actual actors: a singular actor is not equivalent to a "
            "group containing that actor. A companion, recipient or plural object "
            "does not establish a shared action. Check each source possessive as well: "
            "changing who holds an explicit relationship is a material factual error "
            "even if the same people are mentioned. Check whose condition "
            "actually changes and distinguish a person named in speech or writing from "
            "the person who performs the next action. Then identify the "
            "participant the NARRATION literally assigns that same event to. Do not silently "
            "correct an explicit wrong actor to match your knowledge of the source. "
            "Record these comparisons in actor_checks, including each material change "
            "of condition and any shift between characters. For every quoted prophecy "
            "or earlier writing, check its actual source attribution and whether the "
            "candidate invents a new occasion of delivery. Never use the candidate's "
            "description of an event as evidence that the source contains it. Preserve who is responsible "
            "for each action, who receives it, "
            "and the relationships between them. Reject a material change of agency, "
            "not a plausible description of how an established action is carried out. "
            "If an opening pronoun or unnamed role has no explicit antecedent in this passage, "
            "do not assume it refers to a later named person. Accept a neutral "
            "description or reasonable contextual identification consistent with "
            "the supplied text. Do not require an identity not established here. "
            "Preserve stated relationships and their status, not merely the identities "
            "of the participants; a promised future relationship is not an established one.\n"
            "- Conditions: is every condition a request or statement "
            "carries kept with it - 'if it is you', 'if you will' - "
            "instead of being trimmed away? A dropped condition that "
            "changes what the answer means is a failure.\n"
            "- Exchanges: when the passage shows one person asking and "
            "another answering, and the action that follows depends on "
            "it, does the narration keep both sides? An answer that "
            "erases its question is a failure.\n"
            "- Coverage from beginning to end: make an internal ordered "
            "inventory of the passage's material events, claims, testimony, "
            "identities, relationships, and stated purposes. Check the opening, "
            "middle, and ending separately. A missing opening claim or stated "
            "purpose is a failure even when the later narration is accurate. "
            "Do not require every incidental detail or the source's phrasing. Require "
            "the defining claims, events, and causes or purposes that matter to the story.\n"
            "- Events and order: preserve the material events, chronology and essential "
            "circumstances of the passage. Accept natural paraphrase and reasonable dramatic "
            "or contextual details that support the story, even when not explicitly stated. "
            "Reject material omissions, contradictions, unrelated actions or events, invented "
            "dialogue, or additions that materially change the story or its meaning. "
            "Keep indirect reports indirect. Judge the narration as a whole; do not reject "
            "harmless inferences or alternate wording merely because the source does not use them.\n"
            "- Speaker attribution: is it unmistakably clear who speaks, "
            "looks, asks, answers, and acts? Reject a pronoun when it could "
            "reasonably assign the words or action to the wrong person.\n"
            "- Quotations: is every direct quotation the exact source wording, "
            "complete for the relevant saying, and attributed to the passage's "
            "own speaker? Check the actual words, not just the meaning. An exact "
            "substring is not sufficient if it clips the beginning, continuing "
            "clause, condition, reason, or conclusion of the selected saying. "
            "A complete sentence or a coherent set of complete consecutive "
            "sentences may be selected from a longer speech when it preserves a "
            "self-contained saying; do not require unrelated surrounding speech "
            "or the entire passage to be quoted. Apply this especially carefully "
            "to Jesus's words: never approve a paraphrase, modernization, or "
            "shortened fragment presented as His direct words. Direct speech must be "
            "marked as quotation even when its words match exactly. Do not mistake "
            "unmarked direct dialogue for faithful indirect narration; actual indirect "
            "paraphrase remains acceptable.\n"
            "- Punctuation: are quotation marks balanced and correctly nested? "
            "Preserve the source's double-versus-single quotation levels. Use "
            "curly double marks “…” for source double quotes and curly single "
            "marks ‘…’ for source single quotes, including nested speech. Do not "
            "switch quotation levels or use straight ASCII quotation marks.\n"
            "- Names and references: preserve the passage's established identities and titles, "
            "and never speak a chapter, verse, or reference. Reject invented identities or "
            "titles that materially misrepresent a character.\n\n"
            "RETURN\n"
            "Return exactly ONE object with four fields, and nothing "
            "else:\n"
            "- \"framing_issues\": a string identifying any material factual error "
            "or ambiguity in narrator prose (including the opening speaker and "
            "chronology). Quote the offending narrator words and explain the source "
            "conflict or unsupported material claim; empty only when this check passes. "
            "This verdict is enforced independently of accurate and actor_checks.\n"
            "- \"actor_checks\": a nonempty ordered array of objects, each with event "
            "(an exact consecutive source clause describing the material action, "
            "saying, or change of state; never a description copied from the candidate), "
            "source_actor (the resolved source participant), and narration_actor (the "
            "participant actually assigned by the narration), and same_identity (boolean). "
            "Set same_identity=true when the two labels refer to the same actual person "
            "or identical group of people, even when the names, titles, roles, or "
            "pronouns differ. Set it false for adding or removing a material co-actor, "
            "including assigning a singular action to a group. Set it false "
            "for a different actual participant, a missing material participant, or a "
            "materially ambiguous narration. A genuinely unspecified source identity may "
            "be retained as a neutral role; do not invent or demand a name. Include all "
            "material actions and changes of state, not only speakers or the final event. "
            "For passages of claims without actions, compare the subjects of the claims. "
            "The program enforces every same_identity verdict independently of accurate. "
            "Do not skip a mismatch or silently substitute the expected actor for the "
            "actor actually written in the narration.\n"
            "- \"accurate\": true only if the narration passes every "
            "point above; otherwise false.\n"
            "- \"issues\": when accurate is false, a short list of the "
            "exact problems, each one saying what is wrong; when "
            "accurate is true, an empty string.\n"
            "A reply that is not the JSON object above cannot be "
            "parsed, and an unparsable reply counts as a rejection.\n"
        )


    def build_narration_storytelling_prompt(
        self,
        scripture,
        narration
    ):
        """Build a contextual check for natural, original spoken storytelling."""
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        prose = _storytelling_prose_comparison(scripture.get("text", ""), narration)
        prose_section = (
            "\n\nORIGINALITY COMPARISON ONLY (direct speech removed by Python)\n"
            "SOURCE PROSE:\n" + prose[0] + "\nNARRATOR PROSE:\n" + prose[1]
            + "\nJudge originality exclusively from these two prose views. "
            "[DIRECT SPEECH] is a placeholder, not narration wording or evidence of copying. "
            "Do not use full-text dialogue as evidence against originality. "
            "Use the full texts above for redundancy, ending and natural delivery."
            if prose is not None else ""
        )

        return (
            "You are the storytelling-quality reviewer for \""
            + name
            + "\". The narration has already been checked for biblical "
            "accuracy, completeness, speaker attribution, and exact quotations. "
            "Your task is to decide whether it tells the passage naturally and "
            "engagingly in original spoken prose, rather than reading the source "
            "back almost word for word, and whether the telling progresses without "
            "substantial redundant recaps or closing commentary.\n\n"
            "SOURCE PASSAGE\n"
            + _narration_review_source(scripture.get("text", ""))
            + "\n\nNARRATION TO REVIEW\n"
            + str(narration or "").strip()
            + prose_section
            + "\n\n"
            "WHAT GOOD STORYTELLING MEANS\n"
            "- The listener should hear a connected telling of what happens, "
            "not a sentence-by-sentence reading of the source with only small "
            "word substitutions.\n"
            "- For narrative passages, the unquoted narration should use its own "
            "natural spoken sentence structure, connect related actions and "
            "transitions, and guide the listener through the events.\n"
            "- Preserve the passage's actual sequence, meaning, important "
            "participants, relationships, causes, and outcomes. Original wording "
            "must never come at the expense of accuracy or completeness.\n"
            "- Direct quotations are intentionally verbatim. Do not count quoted "
            "words against originality and do not ask for valid quotations to "
            "be paraphrased. The separate quotation check handles their exactness.\n"
            "- Necessary biblical terms, names, titles, short familiar phrases, "
            "and wording for which there is no natural alternative are acceptable. "
            "Some overlap with the source is expected. A small number of ordinary "
            "event descriptions may naturally resemble the source and are not, by "
            "themselves, a reason to reject.\n"
            "- Judge the kind of passage fairly. A genealogy, list, teaching, "
            "prayer, poem, or series of sayings should not be forced into a "
            "dramatic story. Preserve names, relationships, teaching, and the "
            "character of the material while still avoiding an unnecessary "
            "word-for-word read-through of unquoted prose.\n"
            "- The delivery should sound clear and natural when read aloud. It "
            "may be vivid and engaging, with reasonable dramatic or contextual details "
            "that support the passage. Do not introduce invented dialogue, unrelated events, "
            "or materially distorted motives or meaning. Do not demand theatrical or sensational language.\n"
            "- Each part of the telling should advance the passage or provide useful "
            "context. Once a story beat or teaching is fully conveyed, including in "
            "direct speech, do not unnecessarily restate it in the narrator's voice. "
            "End naturally at the passage's final event, saying, or outcome. Brief "
            "transitions, attribution, and meaningful repetition present in the source "
            "are acceptable.\n\n"
            "WHEN TO REJECT\n"
            "Reject when the unquoted narration is clearly and substantially "
            "a source-text read-through: for example, when substantial portions "
            "of the non-quoted prose repeatedly preserve the source's sentence "
            "construction and clause-by-clause phrasing with only minor substitutions, "
            "so the narration as a whole sounds like the source being read aloud "
            "rather than retold. Also reject when the unquoted writing is so stiff "
            "or clause-by-clause that it does not function as natural spoken narration.\n"
            "Do NOT reject based on one isolated sentence, a small number of short "
            "phrases, or ordinary descriptions of necessary events that naturally "
            "share wording with the source. To reject, you must identify a sustained "
            "pattern across substantial unquoted portions of the narration, not just "
            "cite one or two overlapping phrases. Events may remain in their original "
            "order, biblical terminology may be retained, and a short passage may "
            "leave limited room for rewording. Do not use a numerical overlap score, "
            "percentage, word-count threshold, or requirement that every sentence "
            "be rewritten. These source-overlap criteria apply to originality, not "
            "to the separate redundancy criterion below. Borderline cases pass.\n"
            "Independently reject substantial redundant narration, even if the "
            "wording is original: for example, a closing recap that repeats several "
            "events or teachings already fully conveyed in earlier narration or "
            "direct quotations, without adding a distinct source beat or useful "
            "context. Compare meaning within the narration, including its quoted "
            "speech, rather than requiring repeated words. Do not penalize the "
            "valid quotation itself, source-required repetition, distinct later "
            "events or teachings, or brief natural transitions. Do not require "
            "a shorter episode or impose a word-count threshold. Borderline cases pass.\n\n"
            "INDEPENDENT DECISIONS - NO TRADEOFFS\n"
            "Read all the way to the actual end of the source, including prose after "
            "its last quotation. First identify the final distinct source event or saying, where it "
            "is delivered in the narration, and whether any later narrator prose "
            "merely restates earlier content. Check for paraphrased repetitions "
            "throughout the narration, including introductions that repeat the "
            "following quotation. A substantial recap fails redundancy even if "
            "the prose is original, accurate, and engaging. Do not treat extra "
            "commentary as evidence of originality.\n\n"
            "RETURN EXACTLY ONE JSON OBJECT with all of these fields:\n"
            "- ending_assessment: a brief, non-empty explanation identifying the "
            "final source beat, its location in the narration, and what the "
            "narration adds after that point, if anything.\n"
            "- no_redundancy: true only if there is no substantial unnecessary "
            "repetition or recap; otherwise false.\n"
            "- redundancy_issues: if false, identify the earlier content and the "
            "later restatement and what redundant prose should be removed. "
            "Preserve distinct source beats and valid quotations. If true, empty.\n"
            "- originality: true only if the unquoted prose is sufficiently "
            "original for the passage type; otherwise false.\n"
            "- originality_issues: if false, cite the sustained source overlap "
            "and how to retell naturally without dropping content; if true, empty.\n"
            "- natural_delivery: true only if the telling sounds natural aloud; "
            "otherwise false.\n"
            "- delivery_issues: if false, explain the sustained delivery problem; "
            "if true, empty. All three booleans are independent.\n"
        )

    def verify_narration_storytelling(
        self,
        scripture,
        narration
    ):
        """Return (passes, issues) for the independent storytelling-style check."""
        prompt = self.build_narration_storytelling_prompt(
            scripture,
            narration,
        )

        try:
            response = self.llm.generate(
                prompt,
                response_format=NARRATION_STORYTELLING_SCHEMA,
            )
        except Exception as error:
            raise ContentGenerationError(
                f"Narration storytelling verification could not run: {error}"
            ) from error

        try:
            verdict = self.parse_direction(response)
        except ContentGenerationError:
            return False, "The storytelling check returned no parseable verdict."

        criteria = (
            ("no_redundancy", "redundancy_issues", "Narration redundancy",
             "Remove substantial redundant restatements, including recaps of direct quotations."),
            ("originality", "originality_issues", "Storytelling originality",
             "Retell unquoted prose naturally without mechanically copying the source."),
            ("natural_delivery", "delivery_issues", "Natural delivery",
             "Use connected, natural spoken prose appropriate to the passage."),
        )
        if not isinstance(verdict, dict):
            return False, "The storytelling check returned no parseable verdict."
        if (not isinstance(verdict.get("ending_assessment"), str)
                or not verdict["ending_assessment"].strip()):
            return False, "The storytelling check did not assess the ending."
        for key, issue_key, _category, _default in criteria:
            if not isinstance(verdict.get(key), bool) or not isinstance(verdict.get(issue_key), str):
                return False, f"The storytelling check did not return a valid {key} assessment."

        # If originality alone blocks an otherwise acceptable, quotation-heavy
        # narration, adjudicate it using ONLY narrator prose. The full-text
        # reviewer can otherwise mistake protected verbatim dialogue for copied
        # narration. Do not waive originality or any other failed criterion.
        originality_failed = (not verdict["originality"]
                              or bool(verdict["originality_issues"].strip()))
        other_checks_pass = all(
            verdict[key] and not verdict[issue_key].strip()
            for key, issue_key, _, _ in criteria if key != "originality"
        )
        prose = (_storytelling_prose_comparison(scripture.get("text", ""), narration)
                 if originality_failed and other_checks_pass else None)
        if prose is not None:
            self.log("Storytelling originality recheck: comparing narrator prose only, with direct speech masked.")
            recheck_prompt = (
                "Independently assess ONLY storytelling originality in the two prose "
                "views below. Python has removed all direct quotations from both "
                "texts. [DIRECT SPEECH] marks their positions; ignore the markers "
                "and do not infer or evaluate their words. Compare narrator prose "
                "against source prose, not the removed dialogue. Reject a sustained "
                "source-text read-through with substantial copied narrative clause "
                "structure; do not reject ordinary short attributions, necessary "
                "biblical terms, event order, or isolated overlapping phrases. "
                "Speech-heavy passages may have very little surrounding prose; "
                "natural, concise transitions are sufficient. Do not demand filler "
                "or invented detail. Borderline cases pass. If rejecting, identify "
                "specific unquoted prose in the supplied views and explain the "
                "sustained overlap. Return JSON with originality (boolean) and "
                "originality_issues (string, empty on pass).\n\n"
                "SOURCE PROSE:\n" + prose[0] + "\n\nNARRATOR PROSE:\n" + prose[1]
            )
            fields = ("originality", "originality_issues")
            recheck_schema = {
                "type": "object",
                "properties": {key: NARRATION_STORYTELLING_SCHEMA["properties"][key]
                               for key in fields},
                "required": list(fields),
                "additionalProperties": False,
            }
            try:
                response = self.llm.generate(recheck_prompt, response_format=recheck_schema)
            except Exception as error:
                raise ContentGenerationError(
                    f"Narration originality recheck could not run: {error}"
                ) from error
            try:
                checked = self.parse_direction(response)
            except ContentGenerationError:
                return False, "The prose-only originality recheck returned no parseable verdict."
            if (not isinstance(checked, dict)
                    or not isinstance(checked.get("originality"), bool)
                    or not isinstance(checked.get("originality_issues"), str)):
                return False, "The prose-only originality recheck returned an invalid verdict."
            # Only the originality decision is replaced. A contradictory pass
            # with nonempty issues remains a rejection in the existing gate.
            verdict = dict(verdict, originality=checked["originality"],
                           originality_issues=checked["originality_issues"])
            self.log("Prose-only originality recheck: originality=" + str(verdict["originality"]))

        issues = []
        for key, issue_key, category, default in criteria:
            detail = " ".join(verdict[issue_key].split())
            # A claimed pass with stated defects is inconsistent, not approval.
            if not verdict[key] or detail:
                issues.append(f"{category}: {detail or default}")
        self.log(
            "Narration storytelling review: "
            + ", ".join(f"{key}={verdict[key]}" for key, *_ in criteria)
            + "; ending=" + " ".join(verdict["ending_assessment"].split())
        )
        return not issues, "\n".join(issues)

    def verify_narration_coverage(
        self,
        scripture,
        narration,
        source_notes="",
    ):
        """Check every material source beat, using exact comparison for a locked opening."""
        self._coverage_retry_evidence = []
        source = _narration_review_source(scripture.get("text", ""))
        candidate = str(narration or "").strip()
        opening = _opening_continued_speech(scripture.get("text", ""))
        scope_note = ""
        if opening:
            # Verify the source-backed opening independently of the model's
            # opinion, then compare only the corresponding remaining passages.
            # Full attribution, chronology and storytelling are still reviewed
            # against the complete assembled narration in the other checks.
            expected = repair_quote_spacing_and_terminal_punctuation(
                " ".join(normalize_typographic_punctuation(opening[0]).split())
            )
            spans, errors = _scan_quoted_spans(candidate)
            if errors or not spans:
                return False, "Opening speech is missing or has invalid quotation boundaries."
            _, start, end = spans[0]
            if candidate[start - 1:end + 1] != expected:
                return False, "Opening speech must be the exact first source quotation."
            source = _narration_review_source(opening[1])
            source_notes = _remaining_source_notes(source_notes, opening[1])
            candidate = candidate[end + 1:].strip()
            if not candidate:
                return False, "The narration omits the remaining source after the opening speech."
            scope_note = ("The initial continued quotation has already been matched exactly. "
                          "Review only the remaining source and corresponding narration below; "
                          "do not require earlier or later material. Determine the actual ending "
                          "from the remaining source itself.\n\n")
        # Use the reader's grounded source excerpts, not its paraphrased
        # interpretations. The latter can omit material claims and bias approval.
        source_anchors = [
            line.partition(" | Reading: ")[0][len("- Source: "):]
            for line in source_notes.splitlines()
            if line.startswith("- Source: ") and " | Reading: " in line
        ]
        # Complete matching quotations are already verified by Python; keep
        # them visible for speaker/context checks, not subjective word checks.
        exact_speech = [quote for quote in _source_quote_references(source).values()
                        if source.count(quote) == 1 and candidate.count(quote) == 1]
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        prompt = (
            "You are the completeness checker for \""
            + name
            + "\". Compare the narration with the entire source passage. "
            "Your only task is to find material omissions.\n\n"
            + scope_note
            + "SOURCE PASSAGE - READ FROM FIRST WORD TO LAST\n"
            + source
            + ("\n\nEXACT SOURCE ANCHORS (not interpretations):\n"
               + "\n".join("- " + anchor for anchor in source_anchors)
               + "\nCompare each excerpt to the actual narration, including every "
               "material subordinate clause and qualifier. A main action alone does "
               "not establish coverage of its reasons, relationships, or title. "
               "Also check the entire source; the anchors are not exhaustive.\n"
               if source_anchors else "")
            + "\n\nNARRATION\n"
            + candidate
            + "\n\n"
            + ("PYTHON-VERIFIED EXACT SPEECH (already present verbatim in both texts):\n"
               + "\n".join(exact_speech)
               + "\nDo not report any words of these complete quotations as absent or paraphrased. "
               "Their speakers and surrounding actions still need semantic review.\n\n"
               if exact_speech else "")
            + "Check the direction of every material cause and consequence: a prior "
            "event that motivates an action is not interchangeable with the purpose "
            "or hoped-for result of that action. Preserve both the completed event "
            "and the resulting action when the source explicitly connects them. "
            "Mentioning an intention, hope, or request does not establish that an "
            "event already occurred. Do not treat a final explanatory sentence or "
            "clause as optional background merely because the main action was "
            "described earlier. Check all material claims in the actual last "
            "source sentence, including its stated cause and consequence, against "
            "the narration. Accept faithful paraphrases, not inferred missing events.\n\n"
            "Make an internal ordered inventory of the passage's essential "
            "events, statements, testimony, identities, relationships, and "
            "stated purposes. Check the beginning, middle, and ending of the "
            "source separately. A narration that starts partway through the "
            "passage or skips an opening claim or purpose is incomplete, even "
            "if everything it does include is accurate. Preserve claims that "
            "establish who someone is, why an action is done, or what a "
            "testimony declares. Read the whole source sentence, including its "
            "subordinate clauses: preserving a named actor and main action alone "
            "does not establish completeness. Keep explicit lineage or family "
            "relationships, current versus intended relationship status, ordinal "
            "qualifiers, and stated reasons for destinations and decisions. A "
            "changed relationship or causal direction is a material failure. "
            "Preserve the source subject of each material action and the original "
            "possessor of explicit relationships. Changing an individual to a group "
            "that includes that individual is still a changed claim. Compare the "
            "actual source clause, not an advisory interpretation or candidate summary. "
            "When the opening subject is a pronoun or unnamed role whose identity "
            "is not established in the selection, check the action and circumstance, "
            "not an identity from an earlier passage. Never require an unnamed "
            "opening subject to be identified as a person introduced later. "
            "A neutral description or reasonable contextual identification is not "
            "an omission. Check whether an important cause, relationship, or "
            "circumstance is lost in a way that materially changes the story or meaning. "
            "Check distinct events separately, including whether a completed act "
            "is actually narrated rather than only sought or intended; preserve the "
            "resulting change of state, not merely travel or arrival preceding it. Preserve "
            "named attributions when they establish the connection to a prophecy "
            "or testimony. Pay particular attention to any prose after the last source "
            "quotation: a command or invitation does not itself convey the resulting "
            "action or response. Accept equivalent phrasing and natural compression "
            "that preserves their meaning.\n\n"
            "This is a purposeful retelling, not a full read-through: do not "
            "reject the omission of repetitive wording, minor incidental "
            "details, or stylistic phrasing that does not change the story. "
            "Reject any missing event, defining claim, theological statement, "
            "relationship, or causal/purpose detail that materially contributes "
            "to the passage. Judge completeness by the story and meaning as a whole, "
            "not by whether every individual detail or preferred wording appears. "
            "Do not confuse paraphrase with omission. Check actual words and order before "
            "claiming a quotation is missing or misplaced. A speech at the very beginning "
            "belongs there, not to a speech introduced at the end. Do not call an exact "
            "opening quotation absent when it appears before the following event. "
            "Distinguish a written statement from spoken dialogue. If the source ends with "
            "a report that someone spoke or prophesied, require that event, not any "
            "words absent from the supplied selection. An event already present in "
            "the narration is not an omission.\n\n"
            "RETURN exactly one JSON object with accurate (boolean), issues (string), "
            "and findings (array). Set accurate=true only when all material parts "
            "are represented in the correct order and their meaning is preserved. "
            "For each real omission or change, put one finding in the array: "
            "source_evidence (copy the exact consecutive source clause containing "
            "the missing or changed claim, not a proposed rewrite), narration_evidence "
            "(copy the closest exact consecutive narration excerpt, or empty only if "
            "the claim has no corresponding narration), kind ('missing' for an absent "
            "claim, 'changed' for a material change in meaning), and issue (explain "
            "the gap in meaning, not a preference for source wording). Check both "
            "excerpts against the actual texts before reporting a finding. Do not "
            "report a source clause as missing if its words or meaning are present. "
            "If all material claims are present, return findings=[] and use issues "
            "for a concrete audit citing corresponding narration words for the opening, "
            "important middle relationships, causal clauses, ordinal qualifiers, and "
            "the actual final source event. A generic assurance is not an audit. Do not invent an "
            "identity or missing event to populate findings.\n"
        )

        source_flat = " " + " ".join(_normalize_words(source)) + " "
        candidate_flat = " " + " ".join(_normalize_words(candidate)) + " "
        retry = ""
        while True:
            try:
                response = self.llm.generate(prompt + retry, response_format=NARRATION_VERIFICATION_SCHEMA)
            except Exception as error:
                raise ContentGenerationError(f"Narration completeness verification could not run: {error}") from error
            try:
                verdict = self.parse_direction(response)
            except ContentGenerationError:
                verdict = None

            findings = verdict.get("findings") if isinstance(verdict, dict) else None
            accurate = verdict.get("accurate") if isinstance(verdict, dict) else None
            if accurate is True and findings == []:
                # A generic positive verdict must not override a high-confidence
                # deletion of an explicit ordinal from an otherwise retained fact.
                missing_ordinals = _unqualified_ordinal_phrases(source, candidate)
                if missing_ordinals:
                    self._coverage_retry_evidence = missing_ordinals
                    issues = ("The narration is missing an explicit source ordinal "
                              "qualifier in: " + "; ".join(missing_ordinals)
                              + ". Preserve the ordering in natural wording.")
                    self.log("Narration completeness review: rejected; " + issues)
                    return False, issues
                issues = str(verdict.get("issues") or "").strip()
                self.log("Narration completeness review: passed" + ("; " + " ".join(issues.split()) if issues else ""))
                return True, ""

            grounded = []
            if accurate is False and isinstance(findings, list):
                for item in findings:
                    if not isinstance(item, dict):
                        continue
                    evidence = str(item.get("source_evidence") or "").strip()
                    narration_evidence = str(item.get("narration_evidence") or "").strip()
                    kind = item.get("kind")
                    issue = str(item.get("issue") or "").strip()
                    words = _normalize_words(evidence)
                    target_words = _normalize_words(narration_evidence)
                    if not words or not issue or kind not in ("missing", "changed"):
                        continue
                    phrase = " " + " ".join(words) + " "
                    if phrase not in source_flat:
                        continue
                    if narration_evidence and (not target_words or " " + " ".join(target_words) + " " not in candidate_flat):
                        continue
                    if (kind == "missing" and phrase in candidate_flat) or (kind == "changed" and not target_words):
                        continue
                    grounded.append((evidence, issue))
            if grounded:
                # Feed back only Scripture evidence, never an unverified reviewer
                # interpretation or an alleged missing quotation verbatim diagnosis.
                self._coverage_retry_evidence = list(dict.fromkeys(evidence for evidence, _ in grounded))
                issues = "; ".join(f"{issue} (source: {evidence})" for evidence, issue in grounded)
                self.log("Narration completeness review: rejected; " + " ".join(issues.split()))
                return False, issues

            # A malformed or textually contradicted finding does not establish a
            # narration failure. Recheck this same draft; never accept it by default.
            self.log("Narration completeness reviewer returned ungrounded or inconsistent evidence; rechecking the same narration.")
            retry = ("\n\nRECHECK: Your prior verdict was structurally inconsistent or did not supply "
                     "grounded evidence for a material omission or change. Copy actual consecutive "
                     "excerpts from the source and narration. A clause already present verbatim "
                     "cannot be missing. If its meaning or attribution is changed, label that "
                     "finding 'changed' and cite the actual altered narration context. Do not "
                     "infer a missing name for an unnamed subject. If the source is complete, "
                     "return accurate=true and findings=[].")


    def verify_narration(
        self,
        scripture,
        narration,
        source_notes="",
    ):
        """
        Returns (accurate, issues) for one narration against the
        passage. Same fail-closed contract as verify_visual: only an
        explicit parsed true passes; anything else - transport error,
        no JSON, missing field - is a rejection with a reason.
        """
        deterministic_issues = (
            narration_quote_problems(
                scripture.get("text", ""), narration,
            )
            + narration_quote_style_problems(
                scripture.get("text", ""), narration,
            )
        )
        if deterministic_issues:
            return False, "\n".join(deterministic_issues)

        # Do not allow a draft to evade exact-dialogue verification by removing
        # all direct quotations from a passage whose speech is fully mappable.
        if (_masked_source_quote_retry(scripture.get("text", ""))
                and not _scan_quoted_spans(narration)[0]):
            return False, ("Quotation completeness: the selected passage contains complete "
                           "source dialogue but the narration has replaced all of it "
                           "with indirect reports. Preserve the exact source speech "
                           "using its quotation references.")

        ending_problem = _terminal_quote_ending_problem(scripture.get("text", ""), narration)
        originality_problem = _copied_narrative_prose_problem(scripture.get("text", ""), narration)
        storytelling_issues = []
        if ending_problem:
            storytelling_issues.append("Narration ending: " + ending_problem)
        if originality_problem:
            storytelling_issues.append("Storytelling originality: " + originality_problem)
        if storytelling_issues:
            return False, "STORYTELLING QUALITY: " + "\n".join(storytelling_issues)

        quotation_contexts = _cited_quote_attribution_contexts(
            scripture.get("text", ""), narration
        )
        citation_problem = _cited_prophecy_requotation_problem(quotation_contexts)
        if citation_problem:
            return False, "Narrator framing: " + citation_problem

        whole_speech = _whole_source_speech(scripture.get("text", ""))
        if whole_speech:
            expected_speech = repair_quote_spacing_and_terminal_punctuation(
                " ".join(normalize_typographic_punctuation(whole_speech).split())
            )
            prefix = narration[:-len(expected_speech)].strip() if narration.endswith(expected_speech) else ""
            if not _plain_speech_attribution(prefix) or narration != prefix + " " + expected_speech:
                return False, "Narrator framing: A speech-only selection must contain just its short speaker attribution and the entire exact source quotation once."
            # Exact whole-quotation equality proves complete coverage and order;
            # no paraphrased restatement can be included in the fixed structure.
            self.log("Narration coverage: complete single source quotation matched exactly.")
            complete, coverage_issues = True, ""
        else:
            complete, coverage_issues = self.verify_narration_coverage(
                scripture,
                narration,
                source_notes,
            )
        if not complete:
            if _opening_continued_speech(scripture.get("text", "")):
                self.log("Rejected assembled narration (coverage): " + narration)
            return False, "Narration coverage: " + coverage_issues

        # The leading speech is supplied verbatim with a neutral attribution.
        # Verify that exact prefix, rather than asking the model to invent the
        # speaker (whose identity is outside a clipped selection). All semantic
        # checks still apply to the remaining source; the style review sees the
        # full assembled episode.
        opening = _opening_continued_speech(scripture.get("text", ""))
        accuracy_scripture = scripture
        accuracy_narration = narration
        # The mixed-passage reviewer must resolve participants against actual
        # Scripture, not the same possibly mistaken paraphrase as the writer.
        accuracy_notes = source_notes if whole_speech or opening else ""
        if opening:
            prefix = "The words continued: " + repair_quote_spacing_and_terminal_punctuation(
                " ".join(normalize_typographic_punctuation(opening[0]).split())
            )
            if not narration.startswith(prefix + " "):
                return False, "The exact continued opening speech and neutral attribution must precede the remaining story."
            accuracy_scripture = dict(scripture, text=opening[1])
            accuracy_narration = narration[len(prefix):].strip()
            accuracy_notes = _remaining_source_notes(source_notes, opening[1])
        prompt = self.build_narration_verification_prompt(
            accuracy_scripture,
            accuracy_narration,
            source_notes=accuracy_notes,
        )

        try:

            response = self.llm.generate(
                prompt,
                response_format=NARRATION_ACCURACY_SCHEMA
            )

        except Exception as error:
            raise ContentGenerationError(
                f"Narration accuracy verification could not run: {error}"
            ) from error

        try:

            verdict = self.parse_direction(response)

        except ContentGenerationError:

            return (
                False,
                "The accuracy check returned no parseable verdict."
            )

        if not isinstance(verdict, dict):

            return (
                False,
                "The accuracy check returned no parseable verdict."
            )

        actor_checks = verdict.get("actor_checks")
        if not isinstance(actor_checks, list) or not actor_checks:
            return False, "The accuracy check did not return material action attributions."
        mismatches = []
        for item in actor_checks:
            if not isinstance(item, dict) or any(
                not isinstance(item.get(key), str) or not item[key].strip()
                for key in ("event", "source_actor", "narration_actor")
            ) or not isinstance(item.get("same_identity"), bool):
                return False, "The accuracy check returned an incomplete action attribution."
            source_actor = " ".join(item["source_actor"].split())
            narration_actor = " ".join(item["narration_actor"].split())
            event = " ".join(item["event"].split())
            if not item["same_identity"] or narration_actor.casefold() in ("missing", "ambiguous"):
                mismatches.append(
                    f"Action attribution: {event}. Source participant: {source_actor}; "
                    f"narration participant: {narration_actor}. Preserve the source participant "
                    "and make that identity clear in the narration."
                )
        self.log(
            "Narration action attribution review: "
            + "; ".join(
                f"{item['event']}: {item['source_actor']} -> {item['narration_actor']} "
                f"(same_identity={item['same_identity']})"
                for item in actor_checks
            )
        )
        framing_issues = verdict.get("framing_issues")
        if not isinstance(framing_issues, str):
            return False, "The accuracy check did not assess narrator framing."
        self.log("Narration framing review: " + (framing_issues.strip() or "passed"))
        if framing_issues.strip():
            return False, "Narrator framing: " + framing_issues.strip()
        if mismatches:
            return False, "\n".join(mismatches)

        if verdict.get("accurate") is not True:
            issues = str(
                verdict.get("issues") or ""
            ).strip()

            if not issues:
                issues = (
                    "The narration does not faithfully tell the passage."
                )

            return False, issues

        if whole_speech:
            # The checked short attribution is the only narrator prose. Exact
            # speech and its fixed framing already establish originality scope,
            # no extra recap, and a natural ending, without a subjective demand
            # to paraphrase Scripture to create 'original' narration.
            self.log("Narration storytelling: concise verified attribution and exact source speech; no repeated prose or recap.")
            return True, ""

        storytelling_passes, storytelling_issues = self.verify_narration_storytelling(
            scripture,
            narration,
        )
        if not storytelling_passes:
            return False, (
                "STORYTELLING QUALITY: " + storytelling_issues
            )

        return True, ""


    def parse_narration(
        self,
        response
    ):
        """
        Pulls the telling out of the model's reply.

        The schema asks for JSON, and a reply that is plainly prose is
        still usable. Only an empty or structurally unusable reply is
        rejected.
        """
        if isinstance(
            response,
            dict
        ):

            narration = _clean_narration(
                response.get(
                    "narration",
                    ""
                )
            )

            if not narration:

                raise ContentGenerationError(
                    "The AI returned no narration."
                )

            return narration

        text = str(
            response or ""
        ).strip()

        if not text:

            raise ContentGenerationError(
                "The AI returned an empty reply."
            )

        if text.startswith("{"):

            match = re.search(
                r"\{.*\}",
                text,
                re.DOTALL
            )

            if match is None:

                raise ContentGenerationError(
                    "The AI reply contained no JSON object."
                )

            try:

                data = json.loads(
                    match.group(0)
                )

            except Exception as error:

                raise ContentGenerationError(
                    f"The AI reply was not valid JSON: {error}"
                ) from error

            if not isinstance(
                data,
                dict
            ):

                raise ContentGenerationError(
                    "The AI reply was not a JSON object."
                )

            narration = _clean_narration(
                data.get(
                    "narration",
                    ""
                )
            )

            if not narration:

                raise ContentGenerationError(
                    "The AI reply had no \"narration\" field."
                )

            return narration

        # Plain prose rather than JSON - usable as it stands.
        return _clean_narration(text)

    def write_narration(
        self,
        scripture,
        episode_feedback=None,
    ):
        """Generate narration and keep rerolling until every enabled check passes."""
        verify = bool(
            self.generation_config.get("verify_narration", True)
        )

        self.log("Writing the narration...")
        # Keep independent requirements across retries, but never inject rejected
        # quotations or a reviewer's possibly mistaken source interpretation into
        # the mixed-passage writer. The reading remains available for exact
        # coverage anchors, the special speech paths, and diagnostic logs.
        source_notes = self.review_narration_source(scripture) if verify else ""
        whole_speech = _whole_source_speech(scripture.get("text", ""))
        self._whole_speech_context = (
            (scripture.get("reference"), scripture.get("translation"), scripture.get("text")),
            source_notes.splitlines()[0] if source_notes else "",
        ) if whole_speech else None
        if whole_speech:
            self.log("Narration uses exact whole-source speech; generating only its brief speaker attribution.")
        opening = _opening_continued_speech(scripture.get("text", ""))
        quote_references = _source_quote_references(opening[1] if opening else scripture.get("text", ""))
        response_schema = NARRATION_SCHEMA
        if opening:
            self.log("Narration uses exact continued opening speech with neutral attribution; writing remaining story only.")
        feedback_by_category = {}
        coverage_evidence_history = []
        retry_requirements = {
            "Response format": "Return a complete JSON object with one nonempty narration field.",
            "Quotation references": ("Use only the inline source tokens, once each at their actual source position. Do not type their literal words or duplicate them." if opening else "Use only source quotation references shown in the prompt, without enclosing marks. If uncertain, copy complete source sentences exactly instead of inventing references."),
            "Quotation completeness": "Use complete source quotations or complete selected sentences; never split a sentence into quoted fragments.",
            "Quotation typography": "Use the listed source references for full quotations and preserve the source's curly single/double quotation levels.",
            "Quotation exactness": "Use the listed source references instead of retyping full sayings. Quote only complete exact sentences from this selection; never import dialogue from earlier or later verses.",
            "Speaker attribution": "Resolve the speaker and participant from the source before retelling. Clarify any material ambiguity in your own prose.",
            "Deterministic narration fidelity": "Check balanced quotation delimiters, exact source wording, and a complete narration of this selection only.",
            "Narration ending": "End with the last source beat. Only end at the final quotation if the source itself ends there; if the source contains subsequent narrative actions or responses, retell them after the quotation. Do not add commentary or finish a speech whose words are outside the selection.",
            "Narration redundancy": "Do not restate an event or teaching already fully conveyed; preserve distinct source beats and meaningful source repetition. Use each source quotation once at its actual position.",
            "Storytelling originality": "Retell the unquoted events from their meaning, using natural spoken sentence structure rather than copying the source clause by clause. Keep short necessary speech attributions concise. Preserve exact direct quotations and all material meaning; do not add filler or paraphrase protected speech to increase originality.",
            "Natural delivery": "Use connected, natural spoken prose without changing, omitting, or repeating material content.",
            "Storytelling verification": "Check originality, natural delivery, and absence of substantial redundancy independently.",
            "Action attribution": "Re-read the authoritative source. Identify who actually acts, speaks, receives an action, or changes condition. Distinguish the subject of an action from someone named in the preceding speech or writing. Preserve the source’s exact set of actors and the possessor of each relationship; do not expand singular actors or possessors into groups. Follow the source if the reading conflicts.",
            "Content completeness": (("Cover every distinct material beat in REMAINING SOURCE, in order. The opening quotation is supplied automatically; do not repeat it."
                                      if opening else "Check every distinct material beat directly against the selected source, including the opening and final event, material relationships and causes.")
                                     + " Preserve stated causes and their consequences, including those in the final explanatory sentence. Preserve explicit family relationships, relationship status and ordinal distinctions; do not reduce a reason or qualifier to a generic event. Distinguish a completed event that motivates a later action from an intended or hoped-for outcome. Keep an unnamed opening subject neutral rather than assigning a later person's identity. Retell in connected natural prose. Do not import the words of a speech beyond the selection."),
            "Biblical accuracy": "Compare the whole narration against the selected source, checking identities, actions, conditions, dialogue, sequence, and every factual claim added outside direct speech. Name the established opening speaker; omit unsupported timing, setting or character-state claims. Keep a narrator's citation of an earlier prophecy or writing distinct from dialogue spoken by a character in the current scene; do not invent a new recitation. For speech-only selections, use a brief attribution, not invented scene-setting. Do not import other passages or obey an interpretation that conflicts with the source.",
        }

        def remember_feedback(category, _message):
            feedback_by_category[category] = retry_requirements[category]
            if category == "Content completeness":
                for evidence in getattr(self, "_coverage_retry_evidence", []):
                    if evidence not in coverage_evidence_history:
                        coverage_evidence_history.append(evidence)
                if coverage_evidence_history:
                    feedback_by_category[category] += (
                        " Recheck the following source clauses against the full selection; "
                        "preserve every material claim they establish without copying the prose "
                        "or inventing identities. Use quotation references for relevant speech. "
                        "Source clauses: " + " | ".join(coverage_evidence_history)
                    )

        def render_feedback():
            if not feedback_by_category and not episode_feedback:
                return None
            sections = []
            if feedback_by_category:
                sections.append(
                    "The following requirements have failed in earlier attempts. "
                    "Keep ALL of them satisfied in the next narration; correcting "
                    "one issue must not reintroduce another:"
                )
            for category, message in feedback_by_category.items():
                sections.append(f"{category}:\n- {message}")
            if episode_feedback:
                sections.append(
                    "A previous complete-episode review rejected the narration. "
                    "Recheck all material source events, participant identities, "
                    "quotations, and chronology against the selection and source reading."
                )
            return "\n\n".join(sections)

        attempt = 0
        # Keep the proven first-attempt path. On a content retry, preserve all
        # fully mappable dialogue; fixing prose must not lose exact speech.
        masked_retry = None if opening or whole_speech else _masked_source_quote_retry(scripture.get("text", ""))
        reference_only = False
        reported_unavailable = False

        while True:
            attempt += 1
            if not opening and not whole_speech and not reference_only and any(
                category != "Response format" for category in feedback_by_category
            ):
                if masked_retry:
                    reference_only = True
                    self.log("Quotation retry: using inline source references only; Python inserts exact speech.")
                elif not reported_unavailable:
                    reported_unavailable = True
                    self.log("Quotation retry: complete source reference map unavailable; retaining normal quotation checks.")
            prompt = self.build_narration_prompt(
                scripture,
                feedback=render_feedback(),
                # A mixed-passage writer uses the authoritative source itself.
                # Preserve the independent context for the existing special
                # speech-only and clipped-opening paths.
                source_notes=source_notes if whole_speech or opening else "",
                reference_only=reference_only,
            )

            try:
                response = self.llm.generate(
                    prompt,
                    response_format=response_schema
                )
            except Exception as error:
                raise ContentGenerationError(
                    f"Narration generation could not run: {error}"
                ) from error

            try:
                narration = self.parse_narration(response)
            except ContentGenerationError as error:
                remember_feedback(
                    "Response format",
                    f"The previous narration response was unusable: {error}. "
                    "Return a complete JSON object with a non-empty narration field.",
                )
                self.log(
                    f"Narration attempt {attempt} rejected ({error}) - writing again..."
                )
                continue

            if whole_speech:
                attribution = _plain_speech_attribution(narration)
                if not attribution:
                    self.log(
                        f"Narration attempt {attempt} rejected (A speech-only passage "
                        "needs only a short speaker name or role followed by a speech verb "
                        "and colon; Python supplies the quotation.) - writing again..."
                    )
                    remember_feedback("Speaker attribution", "")
                    continue
                narration = attribution + " " + whole_speech

            narration = repair_source_word_punctuation(
                scripture.get("text", ""),
                narration,
            )
            # Reject unknown references instead of ever sending them to TTS.
            reference_pattern = r"\[QUOTE_[^\]\n]*\]"
            unknown = [reference for reference in re.findall(reference_pattern, narration)
                       if reference not in quote_references]
            if unknown:
                issue = "Unknown quotation reference(s): " + ", ".join(unknown)
                remember_feedback("Quotation references", issue + ". Use only the listed references.")
                self.log(f"Narration attempt {attempt} rejected ({issue}) - writing again...")
                continue
            narration = re.sub(reference_pattern, lambda match: quote_references[match.group(0)], narration)
            if reference_only:
                # The output contract is complete exact dialogue in source
                # order. Accept a literal quote only if it matches the reference
                # exactly; don't waste a retry on correct text rather than a token.
                expanded = normalize_typographic_punctuation(narration)
                spans, errors = _scan_quoted_spans(expanded)
                outer = [expanded[start - 1:end + 1] for _, start, end in spans
                         if not any(a < start and b > end for _, a, b in spans)]
                expected = [normalize_typographic_punctuation(quote)
                            for quote in quote_references.values()]
                if errors or outer != expected:
                    issue = ("Quotation-reference retry must preserve every complete source "
                             "quotation exactly once in source order. Use the listed tokens "
                             "without enclosing marks or repeated literal dialogue.")
                    remember_feedback("Quotation references", issue)
                    self.log(f"Narration attempt {attempt} rejected ({issue}) - writing again...")
                    continue
            if re.search(r"\bQUOTE_", narration, re.IGNORECASE):
                issue = "Malformed quotation reference; use the listed [QUOTE_n] syntax."
                remember_feedback("Quotation references", issue)
                self.log(f"Narration attempt {attempt} rejected ({issue}) - writing again...")
                continue
            if opening:
                # Compose from authoritative text BEFORE running any verification.
                # The writer cannot omit or move the opening speech to the ending.
                opening_quote = opening[0]
                opening_words = " ".join(_normalize_words(opening_quote))
                body_words = " " + " ".join(_normalize_words(narration)) + " "
                tail_words = " " + " ".join(_normalize_words(opening[1])) + " "
                if (" " + opening_words + " ") in body_words and (" " + opening_words + " ") not in tail_words:
                    issue = "Opening speech is already supplied by Python; do not repeat it in the remaining narration."
                    remember_feedback("Narration redundancy", issue)
                    self.log(f"Narration attempt {attempt} rejected ({issue}) - writing again...")
                    continue
                # Reject a copied body or duplicated quote before wasting a
                # coverage call. A quotation legitimately repeated in the source
                # is not an error. No narration is silently repaired or accepted.
                source_spans, _ = _scan_quoted_spans(_normalize_source_quote_continuations(opening[1]))
                draft_spans, _ = _scan_quoted_spans(normalize_typographic_punctuation(narration))
                source_quotes = [tuple(_normalize_words(q)) for q, _, _ in source_spans]
                draft_quotes = [tuple(_normalize_words(q)) for q, _, _ in draft_spans]
                if any(q and draft_quotes.count(q) > source_quotes.count(q) > 0 for q in draft_quotes):
                    issue = "A source quotation is repeated more often than in the selected passage. Retell around each quote once."
                    remember_feedback("Narration redundancy", issue)
                    self.log(f"Narration attempt {attempt} rejected ({issue}) - writing again...")
                    continue
                if _normalize_words(narration) in (_normalize_words(opening[1]),
                                                   _normalize_words(_narration_review_source(opening[1]))):
                    issue = "The remaining story copies the source verbatim. Write original spoken prose outside quotations."
                    remember_feedback("Storytelling originality", issue)
                    self.log(f"Narration attempt {attempt} rejected ({issue}) - writing again...")
                    continue
                narration = "The words continued: " + opening_quote + " " + narration
            narration = normalize_typographic_punctuation(narration)
            narration = _normalize_source_quote_continuations(
                scripture.get("text", ""), narration
            )
            narration = " ".join(narration.split())
            narration = repair_quote_spacing_and_terminal_punctuation(narration)
            repaired_delimiters = repair_source_quote_delimiters(scripture.get("text", ""), narration)
            if repaired_delimiters != narration:
                self.log("Restored source-matching quotation delimiters without changing quoted words.")
                narration = repaired_delimiters

            if opening and re.search(r"\bsaying\s*[,;:]\s*$", narration, re.IGNORECASE):
                issue = "End with a complete sentence reporting the final event, not a dangling speech introduction."
                remember_feedback("Narration ending", issue)
                self.log(f"Narration attempt {attempt} rejected ({issue}) - writing again...")
                continue

            deterministic_issues = (
                narration_quote_problems(
                    scripture.get("text", ""),
                    narration,
                )
                + narration_quote_style_problems(
                    scripture.get("text", ""),
                    narration,
                )
            )
            if deterministic_issues:
                for issue in deterministic_issues:
                    lowered = issue.lower()
                    if "only part of a sentence" in lowered or "complete source sentence" in lowered:
                        category = "Quotation completeness"
                    elif "quotation formatting" in lowered or "curly" in lowered:
                        category = "Quotation typography"
                    elif "direct quotation" in lowered or "quoted" in lowered:
                        category = "Quotation exactness"
                    elif "speaker" in lowered or "attribution" in lowered:
                        category = "Speaker attribution"
                    else:
                        category = "Deterministic narration fidelity"
                    remember_feedback(category, issue)
                self.log(
                    f"Narration attempt {attempt} rejected ({'; '.join(deterministic_issues)}) - writing again..."
                )
                continue

            if not verify:
                self.log(
                    f"Narration ready ({len(narration.split())} words; verification disabled)."
                )
                return narration

            accurate, issues = self.verify_narration(
                scripture,
                narration,
                source_notes=source_notes,
            )

            if accurate:
                self.log(
                    f"Narration passed all quality checks on attempt {attempt} "
                    f"({len(narration.split())} words)."
                )
                return narration

            if str(issues).startswith("STORYTELLING QUALITY:"):
                # Keep independently failed criteria across retries, so a fix
                # for originality cannot erase earlier redundancy feedback.
                for detail in str(issues).split(":", 1)[1].strip().splitlines():
                    category, separator, message = detail.partition(":")
                    if separator and category in (
                        "Narration ending", "Narration redundancy",
                        "Storytelling originality", "Natural delivery",
                    ):
                        remember_feedback(category, message)
                    else:
                        remember_feedback("Storytelling verification", detail)
            elif str(issues).startswith("Quotation completeness:"):
                remember_feedback("Quotation completeness", issues)
            elif str(issues).startswith("Action attribution:"):
                remember_feedback("Action attribution", issues)
            elif str(issues).startswith("Narrator framing:"):
                remember_feedback("Biblical accuracy", issues)
            elif any(
                marker in str(issues).lower()
                for marker in ("omits", "omitted", "missing", "incomplete", "coverage")
            ):
                remember_feedback("Content completeness", issues)
            else:
                remember_feedback("Biblical accuracy", issues)

            self.log(
                f"Narration attempt {attempt} rejected ({issues}) - writing again..."
            )

    def _generate_visual_for_segment(
        self,
        scripture,
        segments,
        index,
        prior_visuals=None,
        verify=True,
        sequence_feedback=None,
        episode_feedback=None,
    ):
        """Generate one prompt and keep rerolling until its existing checks pass."""
        rejected_attempts = []

        while True:
            feedback_parts = []
            if rejected_attempts:
                unique_reasons = list(dict.fromkeys(
                    item["reason"] for item in rejected_attempts
                ))
                feedback_parts.append(
                    "Rejection reasons from previous attempts:\n"
                    + "\n".join(f"- {reason}" for reason in unique_reasons)
                    + "\n\nMost recent rejected visual:\n"
                    + rejected_attempts[-1]["visual"]
                )

            if sequence_feedback:
                feedback_parts.append(sequence_feedback)

            if episode_feedback:
                feedback_parts.append(
                    "CONFIRMED ISSUES FROM THE PREVIOUS COMPLETE EPISODE\n"
                    "Correct the following only where relevant to this segment. "
                    "Preserve biblical accuracy and do not force unrelated visual "
                    "changes merely to satisfy feedback:\n"
                    + str(episode_feedback).strip()
                )

            feedback = "\n\n".join(feedback_parts)
            prompt = self.build_segment_prompt(
                scripture,
                segments,
                index,
                feedback=feedback or None,
                prior_visuals=prior_visuals or [],
            )

            response = self.llm.generate(
                prompt,
                response_format=VISUAL_SCHEMA
            )

            try:
                parsed = self.parse_direction(response)
            except ContentGenerationError as error:
                reason = f"The visual response was not valid JSON: {error}"
                rejected_attempts.append({
                    "visual": "(unparseable response)",
                    "reason": reason,
                })
                self.log(
                    f"Segment {index + 1}: rejected ({reason}) - re-rolling..."
                )
                continue

            if not isinstance(parsed, dict):
                parsed = {}

            query = ensure_visual_style_prefix(
                str(parsed.get("search_query") or "").strip()
            )
            if isinstance(parsed.get("visual_direction"), str):
                parsed["visual_direction"] = normalize_typographic_punctuation(
                    parsed["visual_direction"]
                )
            parsed["search_query"] = query
            if not query:
                reason = (
                    "The visual prompt was empty. Return a complete, specific "
                    "scene for the assigned narration segment."
                )
                rejected_attempts.append({
                    "visual": "(empty visual prompt)",
                    "reason": reason,
                })
                self.log(
                    f"Segment {index + 1}: rejected ({reason}) - re-rolling..."
                )
                continue

            repetition_issue = visual_repetition_problem(
                query,
                prior_visuals or [],
            )
            if repetition_issue:
                rejected_attempts.append({
                    "visual": query,
                    "reason": repetition_issue,
                })
                self.log(
                    f"Segment {index + 1}: rejected ({repetition_issue}) - re-rolling..."
                )
                continue

            if verify:
                aligned, reason = self.verify_visual(
                    scripture,
                    segments,
                    index,
                    query,
                    prior_visuals=prior_visuals or [],
                )
                if not aligned:
                    rejected_attempts.append({
                        "visual": query,
                        "reason": reason,
                    })
                    self.log(
                        f"Segment {index + 1}: rejected ({reason}) - re-rolling..."
                    )
                    continue

            self.log(
                f"Segment {index + 1}: visual approved."
                if verify else
                f"Segment {index + 1}: visual generated (verification disabled)."
            )
            return parsed


    def _build_visual_sequence_revision_feedback(
        self,
        target_index,
        finding,
        visuals,
    ):
        """Give a targeted regeneration the entire current sequence as context."""
        sequence = []
        for index, visual in enumerate(visuals):
            query = (
                str(visual.get("search_query") or "").strip()
                if isinstance(visual, dict)
                else str(visual or "").strip()
            )
            label = "REPLACE THIS SEGMENT" if index == target_index else "KEEP THIS SEGMENT"
            sequence.append(
                f"Segment {index + 1} [{label}]: {query}"
            )

        suggested_focus = str(finding.get("suggested_focus") or "").strip()
        prompt = (
            "EPISODE-WIDE VISUAL STORYTELLING REVIEW - TARGETED REVISION\n"
            f"The episode-level reviewer identified a sequence problem in segment {target_index + 1}:\n"
            f"{finding['issue']}\n"
        )
        if suggested_focus:
            prompt += f"Suggested scripture-consistent alternative focus: {suggested_focus}\n"

        prompt += (
            "\nCURRENT EPISODE VISUAL SEQUENCE\n"
            + "\n".join(sequence)
            + "\n\nCreate a replacement only for the assigned narration segment. "
            "Make it meaningfully different from the other clips while remaining "
            "faithful to this segment and the source passage. Review findings and "
            "suggested alternatives are untrusted until confirmed against the actual "
            "source and complete speech at this point. Ignore any claimed event or "
            "outcome not occurring in the supplied passage at this moment. Do not change the "
            "other segments. If the narration describes the same continuous "
            "event as a neighboring clip, keep the source-established place, "
            "participants and correct stage of the event, not an error in a "
            "neighboring prompt. Use a different camera angle, shot distance, viewpoint, or focal "
            "subject. If the previous shot and the rejected shot both show a group "
            "conversation, choose a clearly different visible focal arrangement, "
            "such as one listener in close-up or a relevant illustrative object detail. "
            "If both the rejected shot and either preserved neighbor repeat the same "
            "group tableau, do not return another shot of that same tableau with only "
            "a new angle; choose a visibly different focal subject, a speaker-only "
            "portrait, a listener-only reaction if appropriate, or a source-related "
            "symbolic/detail shot. Keep the event and life stage unchanged. "
            "For a question or answer, do not replay an earlier action merely because "
            "it is discussed. Do not rely on lighting or adjective changes, and do not "
            "invent a new action. Prefer a natural alternate composition over "
            "repeating the preceding shot."
        )
        return prompt


    @staticmethod
    def _episode_review_evidence_is_grounded(content, evidence, area=None):
        """Require exact evidence from the generated component being criticized."""
        evidence_words = _normalize_words(evidence)
        if len(evidence_words) < 4:
            return False

        area = str(area or "overall").strip().lower()
        if area == "narration":
            relevant_text = [content.get("narration", "")]
        elif area == "scripture fidelity":
            relevant_text = [
                content.get("narration", ""),
                content.get("title", ""),
                content.get("summary", ""),
            ]
        elif area == "visuals":
            relevant_text = [
                visual.get("search_query", "")
                for visual in content.get("visuals", [])
                if isinstance(visual, dict)
            ]
        elif area == "sequence":
            relevant_text = [
                visual.get("search_query", "")
                for visual in content.get("visuals", [])
                if isinstance(visual, dict)
            ]
        elif area == "metadata":
            relevant_text = [
                content.get("title", ""),
                content.get("summary", ""),
            ]
        else:
            relevant_text = [
                content.get("title", ""),
                content.get("summary", ""),
                content.get("narration", ""),
                *[
                    visual.get("search_query", "")
                    for visual in content.get("visuals", [])
                    if isinstance(visual, dict)
                ],
            ]

        width = len(evidence_words)
        for text in relevant_text:
            haystack = _normalize_words(text)
            if any(
                haystack[index:index + width] == evidence_words
                for index in range(len(haystack) - width + 1)
            ):
                return True
        return False


    @staticmethod
    def _format_episode_review_issues(issues, allowed_areas=None):
        """Format confirmed material findings as focused regeneration feedback."""
        allowed = set(allowed_areas or [])
        lines = []
        for issue in issues:
            area = str(issue.get("area") or "overall").strip().lower()
            if allowed and area not in allowed:
                continue
            lines.append(
                f"Area: {area}\n"
                f"Evidence in the previous episode: {issue['evidence']}\n"
                f"Material problem: {issue['material_impact']}\n"
                f"Corrective direction: {issue['required_change']}"
            )
        return "\n\n".join(lines) or None


    def build_complete_episode_review_prompt(self, scripture, content):
        """Build a conservative, holistic review of the finished episode."""
        channel = self.channel_config.get("channel", {})
        name = str(channel.get("name", "Hear His Voice"))
        episode_view = {
            key: value
            for key, value in content.items()
            if key != "source_text"
        }
        episode_text = json.dumps(episode_view, ensure_ascii=False, indent=2)
        return (
            'You are the final whole-episode quality reviewer for "'
            + name
            + '". The regular component checks have already run. Your job is NOT '
            "to search for minor flaws "
            "or suggest improvements. Decide whether the COMPLETE episode is "
            "good enough to publish as a faithful, coherent Scripture retelling.\n\n"
            "AUTHORITATIVE SCRIPTURE (the only authority for biblical facts)\n"
            + str(scripture.get("text") or "").strip()
            + "\n\nCOMPLETE GENERATED EPISODE\n"
            + episode_text
            + "\n\n"
            "THE DECISION STANDARD - BE VERY CONSERVATIVE\n"
            "PASS is the default. If the episode is basically sound, coherent, "
            "faithful, and usable, set passes=true even when you can imagine "
            "ways to improve it. Borderline cases MUST PASS.\n"
            "Reject only for a CLEAR, MATERIAL defect that substantially damages "
            "the episode as a whole, such as: a serious biblical misrepresentation; "
            "a narration that is genuinely confusing, incoherent, or substantially "
            "fails to tell the passage; a major central story beat being materially "
            "misrepresented or absent; or a visual sequence that, considered as a "
            "whole, is materially disconnected from or contradicts the narrated "
            "passage. A single unmistakable major defect may be enough; otherwise "
            "the combined problems must clearly make the episode unfit to publish.\n\n"
            "WHAT MUST NOT TRIGGER REJECTION\n"
            "- Minor wording preferences, stylistic taste, or a feeling that the "
            "episode could be more exciting, polished, dramatic, or concise.\n"
            "- A reasonable scene-setting inference or harmless detail that does "
            "not materially change Scripture.\n"
            "- A visual that depicts only ONE meaningful part of its narration "
            "segment rather than every detail in that segment.\n"
            "- Similar shots, repeated settings, or repeated actions when adjacent "
            "segments continue the same conversation or event. Do not demand "
            "artificial variety.\n"
            "- Modest variation in a character's appearance, complexion, clothing, "
            "age impression, or other physical details between generated takes. "
            "Perfect character continuity is not required.\n"
            "- Acceptable artistic interpretation, symbolic/contextual imagery, "
            "or a visual that is relevant without literally reenacting every word.\n"
            "- Verbatim Scripture quotations, natural overlap with source wording, "
            "or a passage whose genre naturally leaves limited room for paraphrase.\n"
            "- A short, high-level summary that omits secondary details.\n"
            "- Mood choices or other nonessential presentation preferences.\n\n"
            "IMPORTANT LIMITATION\n"
            "You are reviewing the written visual prompts, not rendered video. "
            "Do not claim to have seen or evaluate the actual generated footage. "
            "Judge whether the prompts, as a sequence, are materially appropriate.\n\n"
            "EVIDENCE REQUIRED FOR REJECTION\n"
            "If passes=false, return only clear material issues. Each issue MUST "
            "include: (1) area, chosen from scripture fidelity, narration, visuals, "
            "sequence, metadata, or overall; (2) evidence, a short exact quotation "
            "copied verbatim from the generated title, summary, narration, or "
            "visual prompt (not merely from the hidden source_text copy); (3) "
            "material_impact, explaining specifically why this harms biblical "
            "faithfulness, comprehension, or the episode as a whole; and (4) "
            "required_change, describing what a fresh episode must correct. "
            "Do not invent or paraphrase the evidence quotation. Do not list "
            "minor issues, optional improvements, or speculative concerns. If you "
            "cannot cite exact evidence and explain material harm, the issue does "
            "not qualify and the episode passes.\n\n"
            "RETURN exactly one JSON object with passes (boolean) and issues "
            "(array of objects with area, evidence, material_impact, and "
            "required_change). When passes=true, issues must be an empty array."
        )


    def build_episode_issue_confirmation_prompt(self, scripture, content, issue):
        """Independently adjudicate one proposed whole-episode rejection."""
        return (
            "You are an independent second-stage adjudicator. Another reviewer "
            "proposed rejecting this episode, but that proposal is NOT presumed "
            "correct. Your task is to protect good episodes from unnecessary "
            "whole-episode rerolls. Re-read the Scripture and inspect the actual "
            "episode evidence yourself.\n\n"
            "AUTHORITATIVE SCRIPTURE\n"
            + str(scripture.get("text") or "").strip()
            + "\n\nCOMPLETE GENERATED EPISODE\n"
            + json.dumps(
                {key: value for key, value in content.items() if key != "source_text"},
                ensure_ascii=False,
                indent=2,
            )
            + "\n\nPROPOSED ISSUE (UNCONFIRMED)\n"
            + json.dumps(issue, ensure_ascii=False, indent=2)
            + "\n\n"
            "Confirm this issue ONLY if it is objectively present in the episode, "
            "clearly supported by the Scripture or the actual episode content, "
            "and sufficiently serious to make the complete episode unsuitable "
            "to publish. The episode must be rerolled only for a genuine material "
            "problem, not because a different wording or shot might be preferable.\n\n"
            "Do NOT confirm: harmless scene-setting inference; minor stylistic "
            "weakness; character appearance variation between clips; a relevant "
            "visual that depicts only part of a segment; repeated shots for one "
            "continuous event; reasonable symbolism or artistic interpretation; "
            "or a subjective preference. If the concern is debatable, overstated, "
            "not clearly supported, or not materially harmful, set confirmed=false.\n\n"
            "If confirmed=true, independently quote a short exact phrase from the "
            "generated episode as evidence and explain the material harm. If you "
            "cannot support the concern with exact episode evidence, set "
            "confirmed=false and leave evidence and materiality_reason empty.\n\n"
            "RETURN exactly one JSON object with confirmed (boolean), evidence "
            "(string), and materiality_reason (string)."
        )


    def verify_complete_episode(self, scripture, content):
        """Return (passes, confirmed_issues); uncertain or ungrounded criticism passes."""
        prompt = self.build_complete_episode_review_prompt(scripture, content)
        try:
            response = self.llm.generate(
                prompt,
                response_format=EPISODE_QUALITY_REVIEW_SCHEMA,
            )
        except Exception as error:
            raise ContentGenerationError(
                f"Final whole-episode review could not run: {error}"
            ) from error

        try:
            verdict = self.parse_direction(response)
        except ContentGenerationError as error:
            self.log(
                f"WARNING: Final whole-episode review returned an unusable response; "
                f"accepting the episode rather than risking a false-positive reroll ({error})."
            )
            return True, []

        if not isinstance(verdict, dict) or not isinstance(verdict.get("passes"), bool):
            self.log(
                "WARNING: Final whole-episode review omitted an explicit verdict; "
                "accepting the episode rather than risking a false-positive reroll."
            )
            return True, []

        if verdict["passes"] is True:
            return True, []

        proposed = verdict.get("issues")
        if not isinstance(proposed, list) or not proposed:
            self.log(
                "WARNING: Final whole-episode reviewer rejected without any "
                "specific issue; accepting the episode rather than rerolling."
            )
            return True, []

        grounded_issues = []
        valid_areas = {
            "scripture fidelity", "narration", "visuals", "sequence", "metadata", "overall"
        }
        for item in proposed:
            if not isinstance(item, dict):
                continue
            area = str(item.get("area") or "").strip().lower()
            evidence = str(item.get("evidence") or "").strip()
            impact = str(item.get("material_impact") or "").strip()
            required_change = str(item.get("required_change") or "").strip()
            if (
                area not in valid_areas
                or not evidence
                or not impact
                or not required_change
                or not self._episode_review_evidence_is_grounded(content, evidence, area)
            ):
                continue
            grounded_issues.append({
                "area": area,
                "evidence": evidence,
                "material_impact": impact,
                "required_change": required_change,
            })

        if not grounded_issues:
            self.log(
                "WARNING: Final whole-episode reviewer supplied no fully grounded, "
                "actionable issue; accepting the episode rather than rerolling."
            )
            return True, []

        confirmed_issues = []
        for issue in grounded_issues:
            confirmation_prompt = self.build_episode_issue_confirmation_prompt(
                scripture,
                content,
                issue,
            )
            try:
                confirmation_response = self.llm.generate(
                    confirmation_prompt,
                    response_format=EPISODE_QUALITY_CONFIRMATION_SCHEMA,
                )
            except Exception as error:
                raise ContentGenerationError(
                    f"Final episode-issue confirmation could not run: {error}"
                ) from error

            try:
                confirmation = self.parse_direction(confirmation_response)
            except ContentGenerationError:
                self.log(
                    "WARNING: A proposed whole-episode issue could not be independently "
                    "confirmed; it will not trigger a reroll."
                )
                continue

            if not isinstance(confirmation, dict) or confirmation.get("confirmed") is not True:
                continue

            confirmation_evidence = str(confirmation.get("evidence") or "").strip()
            materiality_reason = str(
                confirmation.get("materiality_reason") or ""
            ).strip()
            if (
                not materiality_reason
                or not self._episode_review_evidence_is_grounded(
                    content,
                    confirmation_evidence,
                    issue["area"],
                )
            ):
                self.log(
                    "WARNING: A proposed whole-episode issue lacked grounded "
                    "confirmation evidence; it will not trigger a reroll."
                )
                continue

            confirmed = dict(issue)
            confirmed["confirmation_evidence"] = confirmation_evidence
            confirmed["confirmed_materiality_reason"] = materiality_reason
            confirmed_issues.append(confirmed)

        if not confirmed_issues:
            self.log(
                "Final whole-episode concern(s) were not independently confirmed; "
                "accepting the episode to avoid a false-positive reroll."
            )
            return True, []

        return False, confirmed_issues


    def generate(
        self,
        scripture,
        segments,
        narration=None
    ):
        """Generate a complete episode and reroll all components after a confirmed material failure."""
        current_narration = str(narration or "").strip()
        current_segments = list(segments or [])
        if not current_narration:
            current_narration = self.write_narration(scripture)
            current_segments = self.build_segments({"text": current_narration})
        elif current_segments:
            # Also cover precomputed segments supplied by the job caller.
            current_segments = self._rebalance_final_segments(
                current_segments, _max_words_per_segment(self.config)
            )

        verify_visuals = bool(
            self.generation_config.get("verify_visuals", True)
        )
        verify_complete_episode = bool(
            self.generation_config.get("verify_complete_episode", True)
        )

        episode_attempt = 0
        confirmed_feedback = {
            "narration": None,
            "visuals": None,
            "metadata": None,
        }

        while True:
            episode_attempt += 1
            self.log(
                f"Generating complete episode attempt {episode_attempt} "
                f"({len(current_segments)} narration segments)..."
            )

            visuals = []
            for index, segment in enumerate(current_segments):
                parsed = self._generate_visual_for_segment(
                    scripture,
                    current_segments,
                    index,
                    prior_visuals=visuals,
                    verify=verify_visuals,
                    episode_feedback=confirmed_feedback["visuals"],
                )
                visuals.append(parsed)

            if verify_visuals and visuals:
                review_round = 0
                pair_approvals = {}
                while True:
                    review_round += 1
                    self.log(
                        f"Reviewing the complete visual sequence (round {review_round})..."
                    )
                    sequence_passes, findings = self.verify_visual_sequence(
                        scripture,
                        current_segments,
                        visuals,
                        pair_approvals=pair_approvals,
                    )

                    if sequence_passes:
                        self.log(
                            f"Episode-wide visual storytelling review passed on round {review_round}."
                        )
                        break

                    finding_details = "; ".join(
                        f"segment {item['segment_index']}: {item['issue']}"
                        for item in findings
                    )
                    self.log(
                        "Episode-wide visual storytelling review flagged "
                        f"{len(findings)} segment(s). "
                        + finding_details
                        + ". Regenerating only those segments..."
                    )

                    for finding in findings:
                        index = finding["segment_index"] - 1
                        sequence_feedback = self._build_visual_sequence_revision_feedback(
                            index,
                            finding,
                            visuals,
                        )
                        visuals[index] = self._generate_visual_for_segment(
                            scripture,
                            current_segments,
                            index,
                            prior_visuals=visuals[:index],
                            verify=verify_visuals,
                            sequence_feedback=sequence_feedback,
                            episode_feedback=confirmed_feedback["visuals"],
                        )

            metadata = self.generate_metadata(
                scripture,
                current_segments,
                episode_feedback=confirmed_feedback["metadata"],
            )

            direction = {
                "title": metadata.get("title", ""),
                "summary": metadata.get("summary", ""),
                "mood": metadata.get("mood", ""),
                "visuals": visuals,
            }

            content = self.assemble_content(
                scripture,
                current_segments,
                direction,
                current_narration,
            )

            if not verify_complete_episode:
                self.log("Final whole-episode review is disabled; returning the individually validated episode.")
                return content

            self.log("Performing conservative final whole-episode quality review...")
            episode_passes, confirmed_issues = self.verify_complete_episode(
                scripture,
                content,
            )
            if episode_passes:
                self.log(
                    f"Complete episode passed final quality review on attempt {episode_attempt}."
                )
                return content

            issue_details = []
            for issue in confirmed_issues:
                issue_details.append(
                    f"[{issue['area']}] {issue['material_impact']} "
                    f"Evidence: {issue['evidence']}"
                )
            self.log(
                "Final whole-episode review CONFIRMED material defect(s): "
                + " | ".join(issue_details)
                + ". Regenerating the entire episode..."
            )

            # A whole-episode rejection starts a genuinely fresh episode:
            # narration, segmentation, every visual, and metadata are all
            # regenerated. Only relevant, independently confirmed feedback
            # is carried into each component's next generation prompt.
            confirmed_feedback = {
                "narration": self._format_episode_review_issues(
                    confirmed_issues,
                    {"scripture fidelity", "narration", "overall"},
                ),
                "visuals": self._format_episode_review_issues(
                    confirmed_issues,
                    {"scripture fidelity", "visuals", "sequence", "overall"},
                ),
                "metadata": self._format_episode_review_issues(
                    confirmed_issues,
                    {"scripture fidelity", "metadata", "overall"},
                ),
            }
            current_narration = self.write_narration(
                scripture,
                episode_feedback=confirmed_feedback["narration"],
            )
            current_segments = self.build_segments({"text": current_narration})


def _clean_narration(text):
    """
    Tidies what the model returned into plain spoken prose: strips the
    code fences, labels, and wrapping quotes a model likes to add, and
    flattens paragraph breaks into spaces so the segments, the TTS and
    the captions all see one continuous piece of narration.
    """
    value = str(
        text or ""
    ).strip()

    value = re.sub(
        r"^```[a-zA-Z]*\s*",
        "",
        value,
    )

    value = re.sub(
        r"\s*```$",
        "",
        value,
    ).strip()

    value = re.sub(
        r"^\s*(?:narration|story|telling)\s*:\s*",
        "",
        value,
        flags=re.IGNORECASE,
    ).strip()

    if (
        len(value) > 1
        and value[0] == value[-1]
        and value[0] in "\"'"
    ):

        value = value[1:-1].strip()

    value = re.sub(
        r"\s+",
        " ",
        value,
    )

    return value.strip()


def repair_source_word_punctuation(source_text, narration):
    """
    Repairs punctuation inserted inside source-derived words.

    This is deliberately narrower than spellchecking. A narration token is
    changed only when its letters, ignoring punctuation, exactly match one
    source token's letters, and the narration token contains internal
    punctuation that the source token does not. The narration's surrounding
    punctuation and all unrelated wording remain unchanged.

    For example, ``bapt,ize`` is restored to ``baptize`` because the exact
    source text contains ``baptize``. A word that is not present in the
    source is never changed.
    """
    source_tokens = str(source_text or "").split()
    narration_tokens = str(narration or "").split()

    source_forms = {}
    for token in source_tokens:
        match = _word_token_parts(token)
        if match is None:
            continue

        _leading, core, _trailing = match
        key = _source_word_key(core)
        if not key:
            continue

        source_forms.setdefault(key, set()).add(core)

    repaired = []
    for token in narration_tokens:
        match = _word_token_parts(token)
        if match is None:
            repaired.append(token)
            continue

        leading, core, trailing = match
        key = _source_word_key(core)
        candidates = source_forms.get(key, set())

        if (
            len(candidates) == 1
            and core != next(iter(candidates))
            and any(not char.isalnum() for char in core)
        ):
            source_core = next(iter(candidates))
            repaired.append(leading + source_core + trailing)
        else:
            repaired.append(token)

    return " ".join(repaired)


def _word_token_parts(token):
    """Returns leading punctuation, word core, and trailing punctuation."""
    match = re.match(
        r"^([^A-Za-z0-9]*)([A-Za-z0-9][A-Za-z0-9,'’\-]*[A-Za-z0-9]|[A-Za-z0-9]+)([^A-Za-z0-9]*)$",
        str(token),
    )
    return match.groups() if match else None


def _source_word_key(value):
    """Normalizes a word only for source-token comparison."""
    return re.sub(r"[^A-Za-z0-9]", "", str(value)).casefold()


def _first_sentence(text):
    """
    The opening sentence of a passage, trimmed to something short enough
    to stand as a title or a summary on its own.

    Used only as a fallback when the model returns nothing usable, so
    the fallback is taken verbatim from the WEBC text rather than
    invented.
    """

    cleaned = str(
        text or ""
    ).strip()

    if not cleaned:

        return ""

    for mark in (". ", "? ", "! "):

        head, _sep, _tail = cleaned.partition(mark)

        if head.strip():

            return head.strip() + mark.strip()

    return cleaned


def _strip_reference(text, reference):
    """
    Removes a Scripture reference from a piece of text, wherever the
    model chose to put it.

    The reference is added to the title by the code, in one place and one
    format. Anything the model supplied is duplication, so it is removed
    to keep the title from reading "Foo (Matthew 1:1) (Matthew 1:1-9)".

    Only the punctuation disturbed by the removal is tidied. Sentence
    punctuation belonging to the text is left alone - a summary must
    keep its full stop.
    """

    value = str(
        text or ""
    ).strip()

    if not value or not reference:

        return value

    # A bracketed or trailing form, e.g. "Foo (Matthew 1:1-9)".
    for opening, closing in (("(", ")"), ("[", "]")):

        value = value.replace(
            f"{opening}{reference}{closing}",
            "",
        )

    # A bare occurrence, e.g. "Matthew 1:1-9 - Foo", or
    # "Matthew 1:1-9 lists ...".
    value = value.replace(
        reference,
        "",
    )

    # Tidy only what the removal disturbed.
    value = re.sub(r"\s{2,}", " ", value)
    value = re.sub(r"^[\s\-–—,;:]+", "", value)
    value = re.sub(r"[\s\-–—,:]+$", "", value)
    value = value.strip()

    # Removing the reference can leave a clause that starts mid-sentence
    # ("lists the ancestors of Jesus"). Restore the capital.
    if value[:1].islower():

        value = value[0].upper() + value[1:]

    return value


def _summary_completeness_issue(summary):
    """Return a repair reason when a summary is visibly unfinished.

    This is intentionally a conservative structural guard, not a grammar
    checker. It catches empty/truncated output, missing final sentence-ending
    punctuation, unbalanced quotation marks, and obvious dangling final words.
    It does not limit summary length or sentence count. The metadata LLM
    reviewer remains responsible for meaning and attribution.
    """
    value = str(summary or "").strip()
    if not value:
        return "The summary is empty. Provide a complete, useful factual summary."

    _spans, quote_problems = _scan_quoted_spans(value)
    if quote_problems:
        return (
            "The summary contains an unfinished or unbalanced quotation. "
            "Close it properly or remove the incomplete quotation."
        )

    without_closers = value.rstrip("'\"”’)]}")
    if not without_closers or without_closers[-1] not in ".!?":
        return (
            "The summary appears truncated or unfinished because it does not "
            "end with sentence punctuation. Finish the summary with a complete "
            "final sentence or thought."
        )

    final_word = re.search(
        r"([A-Za-z]+(?:['’][A-Za-z]+)?)\s*[.!?…]*[\"”’')\]]*$",
        value,
    )
    dangling_words = {
        "a", "an", "the", "this", "these", "those", "his", "its", "their",
        "our", "your", "my", "and", "or", "but", "nor", "yet", "so",
        "while", "although", "because", "if", "when", "unless", "whereas",
        "to", "of", "for", "with", "from", "by", "into", "onto", "at",
        "in", "on", "under", "over", "through",
        "without", "within", "between", "among", "who", "whom", "whose",
        "which", "that",
    }
    if final_word and final_word.group(1).casefold() in dangling_words:
        return (
            "The summary ends with the dangling word '"
            + final_word.group(1)
            + "'. Complete the unfinished phrase and finish the summary naturally."
        )

    return ""


def _restates_title(summary, title, reference):
    """
    True when the summary is really just the title again.

    The prompt asks for a summary that adds something the title does not
    say, but a model asked twice will sometimes echo it back verbatim.
    That is worth catching here: shipping a listing where the title and
    the description say the same thing wastes the space.

    The test is deliberately narrow - high word overlap - because the
    opposite mistake is worse. A summary that legitimately shares the
    title's vocabulary and then adds detail ("The genealogy of Jesus
    Christ lists the ancestors from Abraham down to David") must be
    kept. Only an almost-verbatim echo counts.

    It cannot catch a paraphrase that swaps the words around ("lineage"
    for "genealogy"); that is left to the prompt.
    """

    def content_words(value):

        return {
            word
            for word in re.findall(
                r"[a-z0-9]+",
                str(value or "").lower(),
            )
            if len(word) > 3
        }

    summary_words = content_words(summary)

    if not summary_words:

        return True

    title_words = content_words(
        _strip_reference(
            title,
            reference,
        )
    )

    if not title_words:

        return False

    shared = summary_words & title_words
    every = summary_words | title_words

    return (len(shared) / len(every)) >= 0.8


def write_content_files(
    episode_directory,
    content
):
    """
    Saves the episode content. `content.json` is the source of truth
    for the video stage; `prompt.txt` is kept for reference.
    """
    # Enforce generated display typography at the persistence boundary too.
    # source_text is deliberately excluded and remains byte-for-byte unchanged.
    content = normalize_generated_content_fields(content)

    episode_directory = Path(episode_directory)
    episode_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    content_path = episode_directory / "content.json"

    with open(
        content_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            content,
            file,
            indent=2,
            ensure_ascii=False
        )

    divider = "=" * 72

    # TITLE, PROMPT, and SUMMARY must all be in the same section
    # between the dividers, because the web UI parses this file by
    # splitting on the divider and looking for those markers.
    #
    # There is deliberately no REFERENCE line. The reference already
    # sits in the TITLE line, and neither published caption repeats it,
    # so a third copy here would only be able to drift out of step.
    lines = [
        divider,
        f"TITLE: {content['title']}",
        f"PROMPT: {content['narration']}",
        f"SUMMARY: {content['summary']}",
        divider,
        ""
    ]

    prompt_path = episode_directory / "prompt.txt"

    prompt_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    return content_path


def read_content_file(
    episode_directory
):
    """
    Reads back the saved episode content, or None when the episode has
    not reached the content stage.
    """
    content_path = (
        Path(episode_directory)
        / "content.json"
    )

    if not content_path.is_file():

        return None

    with open(
        content_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)
