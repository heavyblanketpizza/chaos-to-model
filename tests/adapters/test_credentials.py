from pathlib import Path

from chaos_to_model.adapters.credentials import read_credentials
from chaos_to_model.adapters.metadata import Signal
from chaos_to_model.adapters.sniff import MediaType
from tests import corpus


def test_an_unsigned_file_and_a_format_c2pa_cannot_read_have_no_signals(tmp_path: Path) -> None:
    path = corpus.exif_jpeg(tmp_path / "plain.jpg", artist="A", copyright_notice="C")
    assert read_credentials(path, MediaType.JPEG) == ((), ())
    assert read_credentials(corpus.write(tmp_path / "note.md", "# Note"), MediaType.MARKDOWN) == ((), ())


def test_signed_jpeg_training_entries(tmp_path: Path) -> None:
    path = corpus.c2pa_signed_jpeg(
        tmp_path / "signed.jpg",
        {
            "cawg.ai_training": "notAllowed",
            "cawg.ai_generative_training": "constrained",
            "cawg.data_mining": "allowed",
        },
    )
    signals, errors = read_credentials(path, MediaType.JPEG)
    assert errors == ()
    assert set(signals) == {
        Signal("ai_training", "notAllowed", "c2pa"),
        Signal("ai_generative_training", "constrained", "c2pa"),
        Signal("data_mining", "allowed", "c2pa"),
    }


def test_a_damaged_container_is_an_error_entry(tmp_path: Path) -> None:
    path = corpus.write(tmp_path / "broken.epub", b"PK\x03\x04 not a zip")
    signals, errors = read_credentials(path, MediaType.EPUB)
    assert signals == ()
    assert len(errors) == 1
    assert errors[0].startswith("c2pa:")
