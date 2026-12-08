import json
import asyncio
import time

from pathlib import Path

import edge_tts
from edge_tts.exceptions import NoAudioReceived

from moviepy import (
    AudioFileClip
)


MAX_SYNTHESIS_RETRIES = 3

SYNTHESIS_RETRY_BASE_DELAY_SECONDS = 2.0


class NarrationError(
    RuntimeError
):

    pass


async def _synthesize(
    text,
    voice,
    rate,
    pitch,
    output_path,
    words_path=None
):

    """
    Runs edge-tts once. Writes the narration audio to
    output_path and, when words_path is given, a JSON file of
    word-level timings (seconds) captured from the stream.
    """

    communicate = edge_tts.Communicate(
        text,
        voice,
        rate=rate,
        pitch=pitch,
        boundary="WordBoundary"
    )

    words = []

    with open(
        output_path,
        "wb"
    ) as audio_file:

        async for chunk in communicate.stream():

            if chunk["type"] == "audio":

                audio_file.write(
                    chunk["data"]
                )

            elif (
                chunk["type"] == "WordBoundary"
                and words_path is not None
            ):

                # Offsets and durations come in 100-nanosecond
                # units.

                start = (
                    chunk["offset"]
                    / 10_000_000
                )

                duration = (
                    chunk["duration"]
                    / 10_000_000
                )

                words.append(
                    {
                        "word": str(
                            chunk["text"]
                        ),
                        "start": round(
                            start,
                            3
                        ),
                        "end": round(
                            start + duration,
                            3
                        )
                    }
                )

    if words_path is not None:

        with open(
            words_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                words,
                file,
                indent=2,
                ensure_ascii=False
            )

    return words


def _rate_value(
    rate
):

    """
    Normalizes an edge-tts rate string like "+10%" / "-5%" / "+0%"
    to the signed integer percent.
    """

    text = str(
        rate or "+0%"
    ).strip().replace(
        "%",
        ""
    )

    try:

        return int(
            text
        )

    except ValueError:

        return 0


def generate_narration(
    text,
    audio_config,
    output_directory,
    notify=None
):

    """
    Generates the narration audio for an episode.

    Returns a dict with the narration mp3 path, its measured
    duration, and the word timings used for captions and footage
    segmentation:

        {
            "audio_path": ...,
            "words_path": ...,
            "duration": 57.3,
            "voice": "..."
        }

    The narration is synthesized once, at a natural pace, and its
    length is whatever the passage turns out to be. There is no target
    duration and no limit: the audio is never trimmed, padded,
    stretched, sped up, or re-synthesized to fit anything.
    """

    def report(
        message
    ):

        if notify is not None:

            notify(
                str(
                    message
                )
            )

    text = str(
        text or ""
    ).strip()

    if not text:

        raise NarrationError(
            "Narration text is empty."
        )

    audio_config = (
        audio_config or {}
    )

    narration_config = (
        audio_config.get(
            "narration",
            {}
        )
    )

    voice = str(
        narration_config.get(
            "voice",
            "en-US-AndrewMultilingualNeural"
        )
    )

    base_rate = _rate_value(
        narration_config.get(
            "rate",
            "+0%"
        )
    )

    pitch = str(
        narration_config.get(
            "pitch",
            "+0Hz"
        )
    )

    output_directory = Path(
        output_directory
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    audio_path = (
        output_directory
        /
        "narration.mp3"
    )

    words_path = (
        output_directory
        /
        "words.json"
    )

    # Reuse existing narration artifacts when both are present so the
    # user can delete only the audio/ folder to force regeneration.
    if audio_path.is_file() and words_path.is_file():

        report(
            "Narration audio already exists; reusing existing files."
        )

        duration = _audio_duration(
            audio_path
        )

        return {
            "audio_path": str(
                audio_path
            ),
            "words_path": str(
                words_path
            ),
            "duration": duration,
            "voice": voice,
        }

    report(
        f"Generating narration audio ({voice})..."
    )

    last_error = None

    for attempt in range(1, MAX_SYNTHESIS_RETRIES + 1):

        try:

            asyncio.run(
                _synthesize(
                    text,
                    voice,
                    f"{base_rate:+d}%",
                    pitch,
                    audio_path,
                    words_path
                )
            )

            break

        except NoAudioReceived as error:

            last_error = error

            # Remove any partial artifacts so a later attempt (or a later
            # run) does not reuse an incomplete file.

            for partial_path in (audio_path, words_path):

                try:

                    partial_path.unlink(missing_ok=True)

                except OSError:

                    pass

            if attempt < MAX_SYNTHESIS_RETRIES:

                delay = SYNTHESIS_RETRY_BASE_DELAY_SECONDS * attempt

                report(
                    f"Narration audio not received on attempt {attempt} "
                    f"of {MAX_SYNTHESIS_RETRIES}; retrying in "
                    f"{delay:.0f}s..."
                )

                time.sleep(delay)

                continue

            raise NarrationError(
                "Narration audio could not be synthesized after "
                f"{MAX_SYNTHESIS_RETRIES} attempts. Verify the voice, "
                "rate, and pitch settings, and that the Edge TTS "
                "service (speech.platform.bing.com) is reachable: "
                f"{last_error}"
            )

    duration = _audio_duration(
        audio_path
    )

    # The narration is the timeline. Whatever length the passage runs
    # to is the length of the film: the audio is never slowed down,
    # sped up, padded, or trimmed to fit a duration window, so the
    # video always covers the whole passage and nothing is cut off.

    report(
        f"Narration audio ready ({duration:.1f}s)."
    )

    return {
        "audio_path": str(
            audio_path
        ),
        "words_path": str(
            words_path
        ),
        "duration": duration,
        "voice": voice
    }


def _audio_duration(
    audio_path
):

    audio_clip = None

    try:

        audio_clip = AudioFileClip(
            str(
                audio_path
            )
        )

        return float(
            audio_clip.duration
        )

    except Exception as error:

        raise NarrationError(
            f"Generated narration audio could not be "
            f"read: {error}"
        )

    finally:

        if audio_clip is not None:

            audio_clip.close()


def load_word_timings(
    words_path
):

    words_path = Path(
        words_path
    )

    if not words_path.is_file():

        return []

    with open(
        words_path,
        "r",
        encoding="utf-8"
    ) as file:

        words = json.load(
            file
        )

    if not isinstance(
        words,
        list
    ):

        return []

    return [
        word
        for word in words
        if isinstance(
            word,
            dict
        )
        and "start" in word
        and "end" in word
    ]