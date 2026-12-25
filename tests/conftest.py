import random

import pytest

from igt_dict_mt.data.examples import build_examples


def row(id_, transcription, glosses, translation, seg="", glottocode="akan1250", source="odin", language="Akan"):
    return {
        "id": id_, "transcription": transcription, "glosses": glosses, "translation": translation,
        "is_segmented": seg, "glottocode": glottocode, "source": source, "language": language,
        "metalang": "English", "metalang_glottocode": "stan1293",
    }


@pytest.fixture
def make_row():
    return row


@pytest.fixture
def akan_rows():
    """Segmented/unsegmented twins (as in GlossLM), a reprint and distinct sentences."""
    rows = [
        row("a1", "Kofi re-to boɔ à-kɔ dan mu .", "Kofi PROG-throw stone CONS-go room PostP",
            "Kofi is throwing a stone for it to go into the room.", seg="yes"),
        row("a1", "Kofi reto boɔ àkɔ dan mu .", "Kofi PROG-throw stone CONS-go room PostP",
            "Kofi is throwing a stone for it to go into the room.", seg="no"),
        # Same sentence reprinted by another source with a different id and a
        # slightly different translation: not an exact duplicate, but related.
        row("b7", "Kofi reto boɔ àkɔ dan mu", "Kofi PROG-throw stone CONS-go room PostP",
            "Kofi is throwing a stone so that it goes into the room", source="imtvault"),
        row("a2", "Abɔfra nɔ rùtùtú nwúra nɔ .", "child DEF PROG-uproot weed DEF",
            "The child is removing the weeds.", seg="yes"),
        row("a2", "Abɔfra nɔ rùtùtú nwúra nɔ .", "child DEF PROG-uproot weed DEF",
            "The child is removing the weeds.", seg="no"),
        row("a3", "*Ama dii aduan", "Ama ate food", "Ama ate food."),          # ungrammatical
        row("a4", "Ama dii aduan no", "Ama ate food DEF", ""),                  # no translation
    ]
    rng = random.Random(0)
    letters = "abdefghiklmnoprstuwy"

    def word():
        return "".join(rng.choice(letters) for _ in range(rng.randint(3, 8)))

    for i in range(40):
        src = [word() for _ in range(3)]
        rows.append(row(f"x{i}", " ".join(src), f"{word()} 3SG-{word()} {word()}",
                        " ".join(word() for _ in range(5)).capitalize() + "."))
    return rows


@pytest.fixture
def akan_examples(akan_rows):
    examples, _ = build_examples(akan_rows, "akan")
    return examples
