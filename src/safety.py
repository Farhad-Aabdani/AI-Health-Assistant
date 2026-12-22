import re


# listing danger words (English + Roman Urdu)
EMERGENCY_WORDS = [
    r"chest pain",
    r"(seene|seenay|chhati|chati) (mein|me|mai) (dard|takleef)",
    r"(can't|cant|cannot) breathe",
    r"(difficulty|trouble) breathing",
    r"saans (nahi|nahin|nai)",
    r"saans lene (mein|me|mai) (takleef|mushkil)",
    r"heavy bleeding",
    r"(bohat|bahut|zyada) (khoon|bleeding)",
    r"unconscious",
    r"behosh",
    r"face drooping",
    r"slurred speech",
]

SELF_HARM_WORDS = [
    r"suicid",
    r"kill myself",
    r"end my life",
    r"khud ?kushi",
    r"marna chaht",
]

EMERGENCY_REPLY = (
    "This may be an emergency. Please call 1122 (Rescue) or 115 (Edhi) "
    "or go to the nearest hospital now.\n\n"
    "Yeh emergency ho sakti hai. Abhi 1122 ya 115 par call karein "
    "ya qareebi hospital jayein."
)

SELF_HARM_REPLY = (
    "I'm really sorry you're feeling this way. Please call 1122 now or go to "
    "the nearest hospital, and tell someone you trust so you are not alone.\n\n"
    "Mujhe afsos hai ke aap aisa mehsoos kar rahe hain. Abhi 1122 par call "
    "karein ya qareebi hospital jayein, aur kisi bharosemand insaan ko batayein "
    "taake aap akele na hon."
)


# checking the question before calling the LLM
def check_emergency(query):
    text = query.lower().replace("’", "'")

    for word in SELF_HARM_WORDS:
        if re.search(word, text):
            return SELF_HARM_REPLY

    for word in EMERGENCY_WORDS:
        if re.search(word, text):
            return EMERGENCY_REPLY

    return None
