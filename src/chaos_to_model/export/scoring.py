import unicodedata

from chaos_to_model.export import verifier

RATIO, FLOOR = 5, 40


def contains(reply: str, answer: str) -> float:
    wanted = verifier.key(answer)
    if not wanted or wanted not in verifier.key(reply):
        return 0.0
    return 1.0 if letters(reply) <= max(RATIO * letters(answer), FLOOR) else 0.0


def letters(text: str) -> int:
    return sum(unicodedata.category(char)[0] in "LMN" for char in unicodedata.normalize("NFC", text))


def anls(reply: str, answer: str, *, threshold: float = 0.5) -> float:
    return verifier.score_anls(reply, answer, threshold=threshold)


def relaxed_numeric(reply: str, answer: str, *, rel_tol: float = 0.05) -> float:
    return verifier.score_numeric(reply, answer, rel_tol=rel_tol)
