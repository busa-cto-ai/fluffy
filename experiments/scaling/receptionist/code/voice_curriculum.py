"""Prosodic variation in one voice, with literal values drawn only from training."""

from .corpus import inventory
from .voice_text import phrases, reply

TIME_CARRIERS = (
    "Did you say {}?",
    "I heard {}.",
    "Let's try {} instead.",
    "I can offer {}, if that works for you.",
    "The appointment is at {}.",
    "At {}, please come to the front desk.",
    "We can meet at {}.",
    "Would {} be convenient?",
    "I've written down {}.",
    "The time you gave me was {}.",
    "Could you confirm {} for me?",
    "Thanks, I'll put you down for {}.",
)
ROOM_CARRIERS = (
    "Did you say room {}?",
    "That's room {}, down the hall.",
    "I'll repeat the number, {}.",
    "Please check the sign for room {}.",
    "For room {}, take the elevator.",
    "I heard room {}.",
)
NEUTRAL = (
    "Good morning. How can I help?",
    "Thanks for calling. What would you like to check?",
    "Could you repeat the last part?",
    "Let me check that for you.",
    "Could you spell that for me, please?",
    "I don't have that information.",
    "I'm sorry, I didn't catch the time.",
    "Certainly. Which day do you mean?",
    "Just a moment, please.",
    "Would you like me to repeat that?",
)


def rich_items():
    result = []
    for field, name, prefix, carriers in (
        (0, "opening", "We open at ", TIME_CARRIERS),
        (2, "room", "Please use room ", ROOM_CARRIERS),
    ):
        for value in inventory("train", name):
            # Abbreviations include the final sentence period. Spell the letters
            # explicitly so questions and mid-sentence pauses have one boundary.
            spoken = (
                reply(field, value)
                .removeprefix(prefix)
                .replace("a.m.", "ay em")
                .replace("p.m.", "pee em")
                .rstrip(".")
            )
            result.extend((carrier.format(spoken), value) for carrier in carriers)
    result.extend((text, None) for text in NEUTRAL)
    result.sort()
    original = {
        text for split in ("train", "development", "test") for text in phrases(split)
    }
    texts = {text for text, _ in result}
    if len(texts) != len(result) or texts & original:
        raise ValueError("Repeated or held-out utterance in training curriculum")
    return result
