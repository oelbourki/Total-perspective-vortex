from __future__ import annotations

# Re-export symbols from the current top-level model module so that
# pickles made with module path 'simplified_tpv.model' still unpickle.

try:
    from ..model import EnsureFloat64Transformer, CustomCSP, build_csp_lda_pipeline, epochs_to_Xy
except Exception:  # pragma: no cover
    # Fallback if relative import fails when executed differently
    from model import EnsureFloat64Transformer, CustomCSP, build_csp_lda_pipeline, epochs_to_Xy

__all__ = [
    "EnsureFloat64Transformer",
    "CustomCSP",
    "build_csp_lda_pipeline",
    "epochs_to_Xy",
]


