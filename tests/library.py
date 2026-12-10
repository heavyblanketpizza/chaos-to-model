from collections.abc import Mapping
from pathlib import Path

from chaos_to_model.config import default_config_toml, load_config
from chaos_to_model.pipeline.runner import RunReport
from tests.curation import Seed, curate, paginated, seed_workspace

ANTHRACNOSE = "탄저병은 6월 하순부터 발생하기 시작하여 장마철에 급격히 늘어난다."
APPLES = paginated(
    [
        ("h1", "사과 재배 길잡이"),
        "사과나무는 물 빠짐이 좋은 땅에서 잘 자란다. 봄에는 가지를 솎아 햇빛이 고루 들게 한다.",
    ],
    [("h1", "병해충"), f"{ANTHRACNOSE} 농가에서는 비가 오기 전에 약제를 뿌려 예방한다."],
    [("h1", "수확"), "수확한 과실은 서늘한 저장고에 넣어 겨울까지 두고 먹는다."],
)
PRESSES = paginated(
    [
        ("h1", "On Presses"),
        "The press in the market town printed four hundred pamphlets in the week of the fair.",
    ],
    [("h1", "The Ledger"), "Its owner kept a ledger beside the type cases and counted every sheet by hand."],
)
MILLS = paginated(
    [
        ("h1", "Les Moulins de la vallée"),
        "Le meunier ouvrait les vannes à l'aube, et la rivière faisait tourner la roue.",
    ],
    [
        ("h1", "La moisson"),
        "Les villageois apportaient leur blé au moulin, et repartaient avec des sacs de farine.",
    ],
)
SEEDS = {"apples.pdf": APPLES, "presses.pdf": PRESSES, "mills.pdf": MILLS}


def scanned(document: str) -> Seed:
    return Seed(document, media_type="pdf", route="standard_force_ocr")


def shelved(root: Path, seeds: Mapping[str, Seed]) -> dict[str, str]:
    names = seed_workspace(root, seeds)
    if not (root / "c2m.toml").is_file():
        (root / "c2m.toml").write_text(default_config_toml(), encoding="utf-8")
    assert composed(root).exit_code == 0
    return names


def trilingual(root: Path) -> dict[str, str]:
    return shelved(root, {name: scanned(document) for name, document in SEEDS.items()})


def composed(root: Path) -> RunReport:
    return curate(root, load_config(root / "c2m.toml"))
