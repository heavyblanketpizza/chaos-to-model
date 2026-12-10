# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportAttributeAccessIssue=false, reportMissingImports=false

import NaturalLanguage

from chaos_to_model.store.rows import LanguageScore

_HYPOTHESES = 3


def identify(text: str) -> tuple[LanguageScore, ...]:
    if not text.strip():
        return ()
    recognizer = NaturalLanguage.NLLanguageRecognizer.alloc().init()
    recognizer.processString_(text)
    guesses = (
        LanguageScore(language=str(language), probability=round(float(probability), 6))
        for language, probability in recognizer.languageHypothesesWithMaximum_(_HYPOTHESES).items()
    )
    return tuple(sorted(guesses, key=lambda guess: (-guess.probability, guess.language)))
