"""Calibration applied to the fixed e479 DNANet TRAIN views."""

import copy
import math
import torch
from model.common import state as c
from model.common.sampling import view_hash
from . import objectives as o
from .preparation import groups, vector_norm
from .adagrad_exact import full_adagrad
from .guards import proposal_audit

TERMS = ("SSR", "TR2", "N", "LOC")


def aggregate_scales(rows, targets, maximum):
    if len(rows) < 2 or len(rows) % 2:
        raise ValueError("Two equal nonempty groups required")
    if set(targets) != set(TERMS) or not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Scale settings")
    for row in rows:
        vals = [row["main_norm"], *[row["aux_norms"][k] for k in TERMS]]
        if any(not math.isfinite(x) or x < 0 for x in vals):
            raise ValueError("Nonfinite/negative norm")
    half = len(rows) // 2
    scales = {}
    details = {}
    for key in TERMS:
        if not math.isfinite(targets[key]) or targets[key] <= 0:
            raise ValueError("Scale target")
        ratios = []
        energies = []
        for start in (0, half):
            subset = rows[start : start + half]
            main = math.sqrt(math.fsum(r["main_norm"] ** 2 for r in subset) / half)
            aux = math.sqrt(math.fsum(r["aux_norms"][key] ** 2 for r in subset) / half)
            if not math.isfinite(main + aux) or main <= 1e-12:
                raise ValueError("Unmeasured group main reference")
            ratios.append(aux / main)
            energies.append(dict(main_rms=main, auxiliary_rms=aux))
        den = max(ratios)
        if den <= 1e-12:
            raise ValueError("Unmeasured auxiliary " + key)
        raw = targets[key] / den
        scales[key] = min(maximum, raw)
        details[key] = dict(
            groups=energies,
            group_ratios=ratios,
            raw=raw,
            capped=scales[key],
            cap_active=raw > maximum,
            zero_batches=sum(r["aux_norms"][key] == 0 for r in rows),
        )
    return scales, details


def nearest_rank(values, q):
    if not values or not 0 < q <= 1 or any(not math.isfinite(v) for v in values):
        raise ValueError("Quantile input")
    return sorted(values)[math.ceil(q * len(values)) - 1]


def select_factor(trials, settings):
    if [t["factor"] for t in trials] != settings["common_factors"]:
        raise ValueError("Unregistered factor ladder")
    for row in trials:
        values = [x["relative_difference"] for x in row["rows"]]
        if len(values) != settings["batches"]:
            raise ValueError("Incomplete displacement population")
        row["p95"] = nearest_rank(values, 0.95)
        row["maximum"] = max(values)
        row["passes"] = (
            row["p95"] <= settings["combined_relative_difference_p95_max"]
            and row["maximum"] <= settings["combined_relative_difference_max"]
            and all(x["proposal_pass"] for x in row["rows"])
        )
    selected = next((t["factor"] for t in trials if t["passes"]), None)
    if selected is None:
        raise ValueError("CALIBRATION_STOP_NO_REGISTERED_FACTOR_PASSES")
    return selected


def combine(base, gradients, scales, factor=1.0):
    result = []
    for i, g in enumerate(base):
        value = None if g is None else g.detach()
        for key in TERMS:
            a = gradients[key][i]
            if a is not None:
                term = a.detach() * (scales[key] * factor)
                value = term if value is None else value + term
        result.append(value)
    return result


def delta_metrics(named, baseline, candidate, floor):
    base_sq = delta_sq = dot = 0.0
    for name, p in named:
        b = baseline[name].detach().double() - p.detach().double()
        d = candidate[name].detach().double() - baseline[name].detach().double()
        base_sq += float(b.square().sum())
        delta_sq += float(d.square().sum())
        dot += float((d * b).sum())
    base = math.sqrt(base_sq)
    delta = math.sqrt(delta_sq)
    if not math.isfinite(base + delta + dot) or base <= floor:
        raise ValueError("Unmeasured actual main displacement")
    return dict(
        main_displacement_l2=base,
        difference_l2=delta,
        relative_difference=delta / base,
        difference_cosine_main=None if delta == 0 else dot / (delta * base),
    )


def gradient_record(method, views, ids, epoch):
    method.ensure(calibration_forwards=1, autograd_calls=5)
    device = next(method.model.parameters()).device
    x, y, uids = views.batch(ids, epoch, "scales", device)
    hashes = [view_hash(a, b, i) for a, b, i in zip(x, y, uids, strict=True)]
    params = tuple(method.model.native.parameters())
    with c.isolated(method.model):
        method.model.train()
        out = method.model(x, epoch, capture=True)
        method.counts["calibration_forwards"] += 1
        seg = method.model.main_loss(out, y, epoch)
        obj = o.prepare_objects(out.feature.detach(), out.probability, y, uids)
        w = o.weights(method.gate, method.head, obj, epoch, detach=True)
        terms = o.object_terms(out.probability, obj, w, method.theta, logits=out.logits)
        base = tuple(
            g.detach() if g is not None else None
            for g in method.grad(seg, params, retain_graph=True, allow_unused=True)
        )
        gradients = {
            k: tuple(
                g.detach() if g is not None else None
                for g in method.grad(
                    terms[k], params, retain_graph=(k != TERMS[-1]), allow_unused=True
                )
            )
            for k in TERMS
        }
    main = vector_norm(base)
    aux = {k: vector_norm(gradients[k]) for k in TERMS}
    dots = {
        k: sum(
            float((g.double() * a.double()).sum())
            for g, a in zip(base, gradients[k], strict=True)
            if g is not None and a is not None
        )
        for k in TERMS
    }
    return (
        base,
        gradients,
        dict(
            uids=uids,
            view_hashes=hashes,
            main_norm=main,
            aux_norms=aux,
            cosine={k: None if main * aux[k] == 0 else dots[k] / (main * aux[k]) for k in TERMS},
            population=obj["mass_statistics"],
        ),
    )


def protected(method, optimizer):
    return copy.deepcopy(
        dict(
            model=method.model.native.state_dict(),
            optimizer=optimizer.state_dict(),
            head=None if method.head is None else method.head.state_dict(),
            gate=None if method.gate is None else method.gate.state_dict(),
            head_optimizer=(
                None if method.head_optimizer is None else method.head_optimizer.state_dict()
            ),
            gate_optimizer=(
                None if method.gate_optimizer is None else method.gate_optimizer.state_dict()
            ),
            rng=c.rng_state(),
            modes={n: m.training for n, m in method.model.named_modules()},
        )
    )


def calibrate(method, optimizer, views, policy, *, emit=lambda stage, row: None):
    """Three deterministic passes; 192 forwards, 960 grad calls, 832 virtual proposals.

    No neural optimizer step. The caller persists emit records, including failed trials.
    CPU synthetic calls exercise mechanics only, never qualify a mature CUDA parent.
    """
    settings = method.config["feedback_calibration"]
    if views.bank is None:
        raise ValueError("Missing source-specific native training bank")
    views.attach(views.bank)
    initial_bank_sha256 = views.bank["digest"]
    if views.role != "TRAIN":
        raise ValueError("TRAIN-only calibration")
    if method.scales is not None:
        raise ValueError("New branch scales must be uncalibrated")
    before = protected(method, optimizer)
    epoch = settings["view_epoch"]
    ids = views.order(
        epoch, settings["order_purpose"], settings["batches"] * settings["batch_size"]
    )
    batches = list(groups(ids, settings["batch_size"]))
    if len(batches) != settings["batches"] or any(
        len(b) != settings["batch_size"] for b in batches
    ):
        raise ValueError("Calibration coverage")
    rows = []
    named = list(method.model.native.named_parameters())

    def proposal(gradients):
        method.ensure(calibration_proposals=1)
        with torch.no_grad():
            value, _ = full_adagrad(
                named, gradients, optimizer, method.config["main_gradient_clip"]
            )
        method.counts["calibration_proposals"] += 1
        return value

    try:
        for batch in batches:
            _, _, row = gradient_record(method, views, batch, epoch)
            rows.append(row)
            emit("norms", row)
        raw, details = aggregate_scales(
            rows, method.config["scale_targets"], settings["raw_scale_cap"]
        )
        trials = [dict(factor=f, rows=[]) for f in settings["common_factors"]]
        for j, batch in enumerate(batches):
            base, gradients, row = gradient_record(method, views, batch, epoch)
            if row != rows[j]:
                raise ValueError("Calibration repeat is not exact")
            baseline = proposal(base)
            for trial in trials:
                proposed = proposal(combine(base, gradients, raw, trial["factor"]))
                metric = delta_metrics(
                    named, baseline, proposed, settings["displacement_reference_floor"]
                )
                from .guards import QualificationStop

                try:
                    metric["proposal"] = proposal_audit(named, proposed, optimizer, policy)
                    metric["proposal_pass"] = True
                except QualificationStop as exc:
                    metric["proposal_pass"] = False
                    metric["stop_codes"] = exc.codes
                trial["rows"].append(metric)
                emit("trial", dict(batch=j, factor=trial["factor"], **metric))
        factor = select_factor(trials, settings)
        scales = {k: v * factor for k, v in raw.items()}
        final = []
        for j, batch in enumerate(batches):
            base, gradients, row = gradient_record(method, views, batch, epoch)
            if row != rows[j]:
                raise ValueError("Calibration final repeat differs")
            baseline = proposal(base)
            combined = proposal(combine(base, gradients, scales))
            metric = delta_metrics(
                named, baseline, combined, settings["displacement_reference_floor"]
            )
            proposal_audit(named, combined, optimizer, policy)
            expected = next(t for t in trials if t["factor"] == factor)["rows"][j]
            for key in (
                "main_displacement_l2",
                "difference_l2",
                "relative_difference",
                "difference_cosine_main",
            ):
                if metric[key] != expected[key]:
                    raise ValueError("Selected scale displacement replay differs")
            individual = {}
            for key in TERMS:
                isolated = {k: (scales[k] if k == key else 0.0) for k in TERMS}
                individual[key] = delta_metrics(
                    named,
                    baseline,
                    proposal(combine(base, gradients, isolated)),
                    settings["displacement_reference_floor"],
                )
            row = dict(batch=j, combined=metric, individual=individual)
            final.append(row)
            emit("accepted_dose", row)
        if not c.equal(before, protected(method, optimizer)):
            raise ValueError("Calibration mutated protected learning state")
        method.scales = scales
        return dict(
            identity=settings["identity"],
            initial_bank_sha256=initial_bank_sha256,
            scales=scales,
            raw_scales=raw,
            common_factor=factor,
            details=details,
            rows=rows,
            trials=trials,
            final=final,
            scope="ALL_NATIVE_PARAMETERS",
            protected_learning_state_exact=True,
            formal_updates=0,
            TEST_pixels_read=0,
        )
    finally:
        if not c.equal(before, protected(method, optimizer)):
            raise ValueError("CALIBRATION_STATE_PROTECTION_FAILED")
