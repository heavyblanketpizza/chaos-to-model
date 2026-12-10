from chaos_to_model.pipeline.fingerprint import collect_fingerprint


def test_fingerprint_names_every_tool_that_changes_curation() -> None:
    fingerprint = collect_fingerprint({})
    for package in ("ftfy", "phonenumbers", "c2pa-python", "numpy", "tiktoken"):
        assert fingerprint[package] not in {"", "absent"}, package
    assert fingerprint["system"]
    assert fingerprint["machine"]
