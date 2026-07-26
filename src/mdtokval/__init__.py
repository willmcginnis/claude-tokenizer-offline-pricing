"""Validate the reconstructed Claude tokenizer against count_tokens on dense technical markdown.

The tokenizer itself is NOT reimplemented here. Everything that decides a token count is
imported from the parent project (``~/claude-chat/workspaces/sonnet5-tokenizer-reconstruction``)
via :mod:`mdtokval.parent`. This package contributes only the validation apparatus: a
multi-slot credential pool, a durable oracle cache, corpus sampling, boundary-type
calibration, and agreement statistics.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
