"""The six calls that the tracks share. Encoders, transforms and predictors are injected; none is imported here."""

import numpy as np

from .artifacts import score, seal
from .contracts import ContractError, Feature, Prediction, TaskSupport, Unsupported, digest
from .labels import inference, training_targets
from .replay import VisiblePrefix, visible_prefix

__all__ = ["encode_visible", "predict", "score", "seal", "training_targets", "visible_prefix"]


def encode_visible(prefix, fit_transform, encoder_registry):
    """{event ID: Feature} of the active evidence of a prefix.

    encoder_registry: `payloads` (event ID -> payload) and `encoders` (modality -> object with `encode(record, payload, references)` and a
    `revision`). references: payloads of the recordings a view is compared with, as far as they are visible. fit_transform: None, or an
    object with `scope` (digest of its FitScope), `revision` and `apply(modality, values, valid)`; it is fitted elsewhere and frozen here.
    """
    if not isinstance(prefix, VisiblePrefix):
        raise ContractError("only a visible prefix can be encoded")
    out = {}
    with inference():
        for r in prefix.active:
            e, m = r.event_id, r.acquisition.modality
            if m not in encoder_registry.encoders:
                raise ContractError(f"no encoder is registered for {m}")
            enc = encoder_registry.encoders[m]
            refs = {q: prefix.payload(encoder_registry.payloads, q) for q in prefix.references.get(e, ()) if q in prefix.event_ids}
            values, valid = enc.encode(r, prefix.payload(encoder_registry.payloads, e), refs)
            revision, scope = enc.revision, None
            if fit_transform is not None:
                values, valid = fit_transform.apply(m, values, valid)
                revision, scope = digest([revision, fit_transform.revision]), fit_transform.scope
            out[e] = Feature((e,), m, np.asarray(values), np.asarray(valid), r.acquisition.payload_unit, revision, scope)
    return out


def predict(prefix, checkpoint, scenario, rng):
    """One forecast from a frozen model. checkpoint: object with `forecast(prefix, scenario, rng)`, `scope` (FitScope), `digest`,
    `config_digest` and `seed`.

    Labels cannot be read while the model runs. A numerical failure or an unsupported input gives a failed forecast, which stays in every
    denominator; any other exception is a defect and is raised.
    """
    if not isinstance(prefix, VisiblePrefix):
        raise ContractError("predict accepts only a visible prefix")
    if checkpoint.scope.allows(prefix.query.asset):
        raise ContractError(f"{prefix.query.asset.key} is a training asset of this model")
    q = prefix.query
    try:
        with inference():
            out = checkpoint.forecast(prefix, scenario, rng)
    except (Unsupported, ArithmeticError) as e:
        reason = getattr(e, "code", None) or f"{type(e).__name__}: {e}"
        out = Prediction(q.query_id, q.asset, q.order, q.exposure, q.unit, checkpoint.digest, checkpoint.config_digest, checkpoint.scope.digest,
                         checkpoint.seed, prefix.intervention, {}, (TaskSupport("all", False, reason),), prefix.lineage, q.clock_quality, failed=reason)
    if not isinstance(out, Prediction) or out.query_id != q.query_id or out.cutoff_order != q.order:
        raise ContractError("the model answered another question")
    return out
