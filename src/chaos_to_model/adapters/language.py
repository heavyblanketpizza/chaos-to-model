import sys

if sys.platform == "darwin":
    from chaos_to_model.adapters.natural_language import identify
else:
    from chaos_to_model.adapters.lingua_language import identify

__all__ = ["identify"]
