import re

from chaos_to_model.core.model import Frozen

SUPPORTED = "supported"
CORRECT = "correct"

CRITERIA = (
    "The question can be answered from the evidence alone, without outside knowledge.",
    "The answer is correct according to the evidence, and states nothing the evidence does not.",
    "The short answer, if there is one, answers the question.",
)

CORRECTNESS = (
    "The answer, and the short answer if there is one, answer the question rightly according to the "
    "evidence, whether or not the answer also says more than the evidence does."
)

SKEW = 0.15


class Agreement(Frozen):
    judge: str
    judge_id: str
    verdicts: int
    true_pass: int
    false_pass: int
    false_fail: int
    true_fail: int
    language: str | None = None
    correct_true_pass: int = 0
    correct_false_pass: int = 0
    correct_false_fail: int = 0
    correct_true_fail: int = 0
    ordered: int = 0
    first_only: int = 0
    second_only: int = 0

    @property
    def correctness(self) -> "Agreement":
        return Agreement(
            judge=self.judge,
            judge_id=self.judge_id,
            verdicts=self.verdicts,
            true_pass=self.correct_true_pass,
            false_pass=self.correct_false_pass,
            false_fail=self.correct_false_fail,
            true_fail=self.correct_true_fail,
            language=self.language,
        )

    @property
    def p_first(self) -> float | None:
        if not self.ordered:
            return None
        return round(0.5 + (self.first_only - self.second_only) / (2 * self.ordered), 6)

    @property
    def position_bias(self) -> float | None:
        p_first = self.p_first
        return None if p_first is None else round(abs(p_first - 0.5), 6)

    @property
    def labels(self) -> int:
        return self.true_pass + self.false_pass + self.false_fail + self.true_fail

    @property
    def kappa(self) -> float | None:
        n, agreed = self.labels, self.true_pass + self.true_fail
        judge_pass, person_pass = self.true_pass + self.false_pass, self.true_pass + self.false_fail
        expected = judge_pass * person_pass + (n - judge_pass) * (n - person_pass)
        if n * n == expected:
            return None
        return round((n * agreed - expected) / (n * n - expected), 6)

    @property
    def prevalence(self) -> float | None:
        n = self.labels
        return None if not n else round((self.true_pass + self.false_fail) / n, 6)

    @property
    def skewed(self) -> bool:
        prevalence = self.prevalence
        return prevalence is not None and not SKEW <= prevalence <= 1 - SKEW

    @property
    def pabak(self) -> float | None:
        n = self.labels
        return None if not n else round(2 * (self.true_pass + self.true_fail) / n - 1, 6)

    @property
    def ac1(self) -> float | None:
        n = self.labels
        if not n:
            return None
        agreed = (self.true_pass + self.true_fail) / n
        mean_pass = (2 * self.true_pass + self.false_pass + self.false_fail) / (2 * n)
        chance = 2 * mean_pass * (1 - mean_pass)
        return round((agreed - chance) / (1 - chance), 6)

    @property
    def negatives(self) -> int:
        return self.false_pass + self.true_fail

    @property
    def specificity(self) -> float | None:
        negatives = self.negatives
        return None if not negatives else round(self.true_fail / negatives, 6)

    @property
    def decisive(self) -> bool:
        passed = self.true_pass + self.false_pass
        return 0 < passed < self.labels

    def agrees(self, *, min_kappa: float, min_ac1: float | None, min_specificity: float = 0.0) -> bool:
        specificity = self.specificity
        if min_specificity > 0 and (specificity is None or specificity < min_specificity):
            return False
        kappa = self.kappa
        if kappa is not None and kappa >= min_kappa:
            return True
        ac1 = self.ac1
        return min_ac1 is not None and self.skewed and self.decisive and ac1 is not None and ac1 >= min_ac1

    def trusted(
        self,
        *,
        min_labels: int,
        min_kappa: float,
        min_ac1: float | None = None,
        min_specificity: float = 0.0,
        min_negatives: int = 0,
    ) -> bool:
        return (
            self.labels >= min_labels
            and self.negatives >= min_negatives
            and self.agrees(min_kappa=min_kappa, min_ac1=min_ac1, min_specificity=min_specificity)
        )


class Gate(Frozen):
    min_labels: int
    min_kappa: float
    min_ac1: float
    per_language_labels: int
    min_specificity: float
    min_negatives: int
    max_position_bias: float = 0.1

    def languages(self, pooled: Agreement, by_language: tuple[Agreement, ...]) -> tuple[str, ...]:
        if min(pooled.labels, pooled.correctness.labels) < self.min_labels:
            return ()
        return tuple(
            sorted(
                found.language for found in by_language if found.language is not None and self._trusts(found)
            )
        )

    def _trusts(self, found: Agreement) -> bool:
        bias = found.position_bias
        return (
            found.trusted(
                min_labels=self.per_language_labels,
                min_kappa=self.min_kappa,
                min_ac1=self.min_ac1,
                min_specificity=self.min_specificity,
                min_negatives=self.min_negatives,
            )
            and found.correctness.trusted(
                min_labels=self.per_language_labels, min_kappa=self.min_kappa, min_ac1=self.min_ac1
            )
            and (bias is None or bias <= self.max_position_bias)
        )


_FAMILIES = (
    ("qwen", r"qwen|qwq"),
    ("gemma", r"gemma"),
    ("llama", r"llama"),
    ("mistral", r"mi[sx]tral|ministral|magistral|devstral|codestral|pixtral|voxtral"),
    ("phi", r"(?<![a-z])phi-?\d"),
    ("deepseek", r"deepseek"),
    ("glm", r"glm"),
    ("exaone", r"exaone"),
    ("granite", r"granite"),
    ("olmo", r"olmo"),
    ("smollm", r"smollm"),
    ("internlm", r"internlm|intern-?s1"),
    ("cohere", r"^(c4ai-)?command-?[ar]|^aya"),
    ("kanana", r"kanana"),
    ("hyperclova", r"hyperclova"),
    ("solar", r"solar"),
    ("gpt-oss", r"gpt-oss"),
)


def model_family(model: str) -> str | None:
    name = model.lower().rsplit("/", 1)[-1]
    return next((family for family, pattern in _FAMILIES if re.search(pattern, name)), None)
