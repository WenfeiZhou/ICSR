"""continuous-risk area loss on prediction components' strict GT-zero pixels."""

import math
import numpy as np
import torch
from skimage import measure
from .runtime import Method, isolated_model
from . import state, calibration
from .backbone import segmentation_loss

VERSION = "continuous_background_risk"


def add_background_population(objects, p, target):
    if p.shape != target.shape or p.ndim != 4 or p.shape[1] != 1:
        raise ValueError("Matching native B1HW probabilities and soft masks required")
    if not torch.isfinite(target).all() or bool(((target < 0) | (target > 1)).any()):
        raise ValueError("Finite native soft masks in [0,1] required")
    rows = []
    eligible = torch.zeros_like(objects["candidates"].valid)
    stats = dict(
        valid_components=int(eligible.numel() and objects["candidates"].valid.sum()),
        eligible_components=0,
        eligible_matched_components=0,
        eligible_unmatched_components=0,
        prediction_component_pixels=0,
        strict_zero_action_pixels=0,
        excluded_nonzero_GT_pixels=0,
        population_pixels=target.numel(),
        operative_theta=None,
        definition="FULL_P_GREATER_0_5_8_CONNECTED_COMPONENT_INTERSECT_SOFT_GT_EXACTLY_ZERO",
    )
    for i, (prob, gt) in enumerate(
        zip(p.detach()[:, 0].cpu().numpy(), target.detach()[:, 0].cpu().numpy())
    ):
        labels = measure.label(prob > 0.5, connectivity=2)
        components = objects["candidates"].components[i]
        if len(components) != int(objects["candidates"].valid[i].sum()) or int(labels.max()) != len(
            components
        ):
            raise ValueError("Foreground component counts differ between the prediction and its descriptors")
        for j, component in enumerate(components):
            label = component["component_label"]
            mask = labels == label
            if int(mask.sum()) != component["area"] or not mask[tuple(component["seed_yx"])]:
                raise ValueError("Full component differs from the risk descriptor source")
            ids = np.flatnonzero(mask & (gt == 0))
            count = len(ids)
            stats["prediction_component_pixels"] += int(mask.sum())
            stats["strict_zero_action_pixels"] += count
            stats["excluded_nonzero_GT_pixels"] += int(mask.sum()) - count
            if count:
                eligible[i, j] = True
                stats["eligible_components"] += 1
                key = (
                    "eligible_unmatched_components"
                    if bool(objects["labels"][i, j])
                    else "eligible_matched_components"
                )
                stats[key] += 1
                rows.append((i, j, torch.as_tensor(ids, device=p.device, dtype=torch.long)))
    objects["mass_background_rows"] = rows
    objects["mass_eligible"] = eligible
    objects["mass_statistics"] = stats
    return objects


def risk_mass_loss(p, objects, weights):
    """Equal image weight; pixel sum / H*W retains area, unlike object means."""
    total = p.sum() * 0
    for i, j, ids in objects["mass_background_rows"]:
        values = p[i, 0].flatten()[ids]
        nll = -torch.log1p(-values.clamp(max=1 - 1e-6))
        total = total + weights["risk"][i, j].detach() * weights["suppression"][i, j] * nll.sum()
    return total / p.numel()


class RiskMassMethod(Method):
    def __init__(self, model, config, ledger):
        if config["risk_mass_policy"] != VERSION:
            raise ValueError("Wrong component mass policy")
        super().__init__(model, config, ledger)
        self.mass_calibrated = False
        self.inherited_ssr_scale = None
        self.mass_statistics = None

    def prepare_objects(self, feature, p, target, uids):
        return add_background_population(
            super().prepare_objects(feature, p, target, uids), p, target
        )

    def object_terms(self, p, objects, w, theta):
        terms = super().object_terms(p, objects, w, theta)
        terms["SSR"] = risk_mass_loss(p, objects, w)
        if not w["suppression"].requires_grad:
            mask = objects["mass_eligible"]
            self.mass_statistics = dict(
                objects["mass_statistics"],
                unweighted_loss=float(terms["SSR"].detach()),
                mean_continuous_risk=float(w["risk"][mask].mean()) if bool(mask.any()) else None,
            )
        return terms

    def step(self, *args, **kwargs):
        if not self.mass_calibrated:
            raise ValueError("New SFCR scale must be TRAIN-calibrated before formal updates")
        try:
            row = super().step(*args, **kwargs)
            if self.mass_statistics is None:
                raise ValueError("Applied SFCR population not observed")
            row["risk_mass"] = dict(
                self.mass_statistics,
                scale=self.scales["SSR"],
                weighted_loss=self.scales["SSR"] * row["terms"]["SSR"],
            )
            return row
        finally:
            self.mass_statistics = None

    def state(self):
        return dict(
            super().state(),
            risk_mass=dict(
                version=VERSION,
                calibrated=self.mass_calibrated,
                inherited_ssr_scale=self.inherited_ssr_scale,
            ),
        )

    def load(self, s):
        extra = s["risk_mass"]
        if extra["version"] != VERSION or not isinstance(extra["calibrated"], bool):
            raise ValueError("Wrong SFCR state identity")
        super().load(s)
        self.mass_calibrated = extra["calibrated"]
        self.inherited_ssr_scale = extra["inherited_ssr_scale"]
        if self.mass_calibrated and (
            self.scales is None
            or not 0 < self.scales["SSR"] <= self.config["risk_mass_maximum_scale"]
        ):
            raise ValueError("Invalid restored component mass scale")


def calibrate_risk_mass(method, optimizer, dataset, *, branch, epoch, batches=16):
    if batches != 16 or method.mass_calibrated:
        raise ValueError("Fresh fixed 16-batch mass calibration required")
    before = state.digest(
        (method.model.state_dict(), optimizer.state_dict(), method.state(), state.rng_state())
    )
    params = tuple(method.model.parameters())
    device = next(method.model.parameters()).device
    keys = calibration.keys(
        dataset, branch=branch, epoch=epoch, phase="scales", count=256, target_only=True
    )
    rows = []
    from .objectives import weights

    for i in range(16):
        x, y, uids = calibration.batch(dataset, keys[i * 16 : (i + 1) * 16], device)
        with isolated_model(method.model, training=True):
            method.add("calibration_forwards")
            outputs = method.model(x)
            seg = segmentation_loss(outputs, y)
            obj = method.prepare_objects(method.tap.d2, outputs[-1], y, uids)
            w = weights(method.gate, method.head, obj, epoch, detach=True)
            ssr = risk_mass_loss(outputs[-1], obj, w)
            gm = method.grad(seg, params, retain_graph=True, allow_unused=True)
            gs = method.grad(ssr, params, allow_unused=True)
            norm = lambda grads: math.sqrt(
                sum(float(g.detach().double().square().sum()) for g in grads if g is not None)
            )
            mn, sn = norm(gm), norm(gs)
            if mn <= 1e-12:
                raise ValueError("No finite full-backbone reference gradient")
            ratio = sn / mn
            if not all(math.isfinite(v) for v in [mn, sn, ratio]):
                raise FloatingPointError("Nonfinite SFCR calibration")
            rows.append(
                dict(
                    batch=i + 1,
                    uids=uids,
                    main_norm=mn,
                    SFCR_norm=sn,
                    ratio=ratio,
                    **obj["mass_statistics"],
                )
            )
            del gm, gs, ssr, seg, outputs, obj, w
        method.tap.clear()
    rms = [math.sqrt(sum(r["ratio"] ** 2 for r in rows[i : i + 8]) / 8) for i in (0, 8)]
    if max(rms) <= 1e-12:
        raise ValueError("No TRAIN component-mass gradient; frozen execution STOP")
    raw = method.config["risk_mass_gradient_target"] / max(rms)
    actual = min(method.config["risk_mass_maximum_scale"], raw)
    if not math.isfinite(actual) or actual <= 0:
        raise ValueError("Invalid SFCR scale")
    after = state.digest(
        (method.model.state_dict(), optimizer.state_dict(), method.state(), state.rng_state())
    )
    if before != after:
        raise ValueError("Scale calibration altered model/BN/Adam/method/RNG")
    inherited = method.scales["SSR"]
    method.scales["SSR"] = actual
    method.inherited_ssr_scale = inherited
    method.mass_calibrated = True
    return dict(
        version=VERSION,
        rows=rows,
        group_RMS=rms,
        target=method.config["risk_mass_gradient_target"],
        raw_scale=raw,
        actual_scale=actual,
        maximum_scale=method.config["risk_mass_maximum_scale"],
        cap_truncated=raw > actual,
        inherited_SSR_scale=inherited,
        inherited_ITR_scales={k: method.scales[k] for k in ["TR2", "N", "LOC"]},
        original_learning_state_BN_RNG_unchanged_before_explicit_scale_assignment=True,
        new_optimizer_updates=0,
        scope="TRAIN_800_FULL_BACKBONE_PRECLIP_RAW_GRADIENT_RATIO_NOT_ADAM_DISPLACEMENT",
        old_theta_retained_as_provenance_not_operative=method.theta,
    )
