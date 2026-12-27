"""Window-level masked SVD6 + residual ICA1 fitting (see svd6ica1.py)."""

from pathlib import Path

import cv2
import numpy as np

try:
    from . import svd6ica1 as S
except ImportError:
    import svd6ica1 as S


def fit_window(paths, substrate, cfg: S.FitConfig, persistent=None, case=None, frame_protect=None):
    """Fit one background model (mean + 6 modes + one ICA map) per window.

    The window is a continuous sequence of one recording / optical group /
    combustion stage.  Frames share mean, modes and the validated ICA map; each
    target only gets its own robust coefficient fit (block cross-fit).
    `persistent` is an optional teacher-derived mask of particles that do not
    move within the window; those pixels are excluded from every fit.
    """
    torch = S._torch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    arr = np.stack([S.gray(p) for p in paths])
    t, h, w = arr.shape
    teacher_meta = None
    if frame_protect is None and case is not None and cfg.use_teacher:
        import teacher as T

        try:
            sigma0 = S.robust_sigma(arr)
            frame_protect, teacher_meta = T.frame_masks(paths, case, sigma0, frames=arr)
        except Exception as exc:  # recorded, not hidden
            teacher_meta = dict(used=False, error=f"{type(exc).__name__}: {exc}")
            frame_protect = None
    masks = S.build_masks(arr, substrate, cfg.mask, frame_protect=frame_protect)
    if persistent is not None and persistent.any():
        protect = masks["protect"] | persistent[None]
        masks["protect"] = protect
        masks["valid"] = masks["valid"] & ~protect
        masks["valid_fraction"] = masks["valid"].mean(axis=(1, 2)).tolist()
    sub_median = np.median(arr[:, substrate], axis=0).astype(np.float32) if substrate.any() else np.zeros(0, np.float32)
    valid = torch.from_numpy(masks["valid"]).to(dev)
    stack = torch.from_numpy(arr).to(dev, torch.float32)
    flat = stack.reshape(t, -1)
    fv = valid.reshape(t, -1)
    cnt = fv.sum(0).clamp_min(1)
    mean = (flat * fv).sum(0) / cnt
    for _ in range(2):
        r = flat - mean
        sample = r[:, :: max(1, r.shape[1] // 60000)]
        scale = torch.median(sample.abs(), dim=1).values.clamp_min(0.5) * 1.4826
        rc = torch.clamp(r, -2.5 * scale[:, None], 2.5 * scale[:, None])
        mean = mean + (rc * fv).sum(0) / cnt
    cf = torch.where(fv, flat - mean, torch.zeros_like(flat))
    for _ in range(cfg.iterations):
        modes, coeff, _ = S._gram_svd(cf, cfg.rank)
        cf = torch.where(fv, flat - mean, coeff @ modes)
    modes, coeff, info = S._gram_svd(cf, cfg.rank)
    energy = info["values"].cpu().numpy()
    spectrum = dict(values=energy[: max(cfg.rank + 2, 8)].tolist(),
                    explained=float(energy[: cfg.rank].sum() / max(energy.sum(), 1e-9)))

    resid = torch.where(fv, cf - coeff @ modes, torch.zeros_like(cf))
    rscale = float((torch.median(resid[fv].abs()) * 1.4826).clamp_min(0.5))
    resid = torch.clamp(resid, -cfg.residual_clip * rscale, cfg.residual_clip * rscale)
    rv_modes, rv_coeff, rv_info = S._gram_svd(
        resid, min(cfg.residual_rank, max(1, t - cfg.rank - 1)))
    rvals = rv_info["values"].cpu().numpy()
    eff = int(np.sum(rvals > max(1e-9, rvals[0] * 1e-4))) if len(rvals) else 0
    r = int(min(cfg.residual_rank, max(0, eff), t - 1 - cfg.rank))
    ica = dict(requested_rank=cfg.residual_rank, rank=r, effective_rank=eff,
               singular=rvals.tolist(), residual_scale_dn=rscale, converged=None,
               n_iter=None, seed=cfg.ica_seed)
    phi = None
    if r >= 1:
        y = rv_coeff[:, :r].cpu().numpy()
        try:
            src, model = S._fastica(y, cfg.ica_seed)
            maps = model.mixing_.T @ rv_modes[:r].cpu().numpy()
            union = masks["valid"].mean(axis=0) > 0.5
            # flame / flow region = strongest temporal variation among observed pixels
            xv = torch.stack([cf[i] for i in range(t)]).cpu().numpy()
            var = np.var(xv, axis=0).reshape(h, w)
            order_v = var[union]
            cut = float(np.quantile(order_v, 0.75)) if order_v.size else 0.0
            flame = union & (var >= cut)
            area_frac = float(flame.sum() / max(union.sum(), 1))
            prot = masks["protect"].mean(axis=0) > 0.5
            scores = []
            for j in range(r):
                m = maps[j].reshape(h, w)
                rms = float(np.sqrt(np.mean(m[union] ** 2)) + 1e-9)
                m = m / rms
                es = cv2.GaussianBlur(m, (0, 0), 5.0)
                gy, gx = np.gradient(es)
                grad = float(np.mean(np.hypot(gx, gy)))
                sc = float(np.sqrt(np.mean(es ** 2)) + 1e-12)
                broad = 1.0 / (1.0 + grad / (sc / 24.0 + 1e-9))
                tot = float(np.sum(m ** 2))
                fl = float(np.sum(m[flame] ** 2) / (tot + 1e-12))
                enrich = fl / max(area_frac, 1e-6)
                pr = float(np.sum(m[prot] ** 2) / (tot + 1e-12))
                c = src[:, j]
                smooth = float(np.mean(np.abs(np.diff(c))) / (np.std(c) + 1e-9))
                score = (enrich * broad * max(0.0, 1.0 - min(1.0, pr / 0.25))
                         / (1.0 + 0.6 * smooth))
                scores.append(dict(component=int(j), flame_fraction=fl, flame_area_fraction=area_frac,
                                   enrichment=enrich, protect_fraction=pr, broadness=broad,
                                   temporal_roughness=smooth, score=score, rms_dn=rms,
                                   map_sha256=S.hashlib.sha256(
                                       m.astype(np.float32).tobytes()).hexdigest()))
            order = sorted(range(r), key=lambda j: scores[j]["score"], reverse=True)
            ica.update(converged=bool(model.n_iter_ < model.max_iter),
                       n_iter=int(model.n_iter_), candidates=scores)
            best = order[0]
            ok = (scores[best]["enrichment"] > cfg.min_enrichment
                  and scores[best]["protect_fraction"] < cfg.max_protect_fraction
                  and scores[best]["broadness"] > cfg.min_broadness
                  and scores[best]["score"] > cfg.min_score)
            if ok:
                phi = maps[best].reshape(h, w).astype(np.float32)
                phi /= float(np.sqrt(np.mean(phi[union] ** 2)) + 1e-9)
                ica["selected"] = int(best)
                ica["selected_metrics"] = scores[best]
            else:
                ica["rejected"] = "no component passed the physical criteria"
        except Exception as exc:  # pragma: no cover
            ica["error"] = f"{type(exc).__name__}: {exc}"
    return dict(mean=mean.reshape(h, w).cpu().numpy(), modes=modes.cpu().numpy(), phi=phi,
                ica=ica, spectrum=spectrum, sigma=masks["sigma"],
                paths=[str(p) for p in paths], alpha=cfg.alpha, substrate=substrate,
                valid_fraction=masks["valid_fraction"], protect=masks["protect"],
                valid=masks["valid"], common=masks["common"], case=case,
                teacher=teacher_meta,
                persistent=None if persistent is None else persistent,
                substrate_median=sub_median)


def fit_target(state, frame_index, cfg: S.FitConfig):
    """Robustly fit the modal coefficients and the ICA amplitude of one frame."""
    torch = S._torch()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    xt = torch.from_numpy(S.gray(Path(state["paths"][frame_index]))).to(dev, torch.float32).reshape(-1)
    wt = torch.from_numpy(state["valid"][frame_index]).to(dev).reshape(-1)
    modes = torch.from_numpy(state["modes"]).to(dev)
    mean = torch.from_numpy(state["mean"]).to(dev).reshape(-1)
    h, w = state["mean"].shape
    design = torch.cat([torch.ones(modes.shape[1], 1, device=dev), modes.T], dim=1)
    beta = torch.zeros(design.shape[1], device=dev)
    rw = torch.ones_like(xt)
    for _ in range(cfg.robust_rounds):
        ww = wt.float() * rw
        col = torch.sqrt((design * design * ww[:, None]).sum(0)).clamp_min(1e-12)
        ds = design / col
        a = ds.T @ (ds * ww[:, None]) + torch.eye(design.shape[1], device=dev) * 1e-8
        b = ds.T @ (xt * ww)
        beta = torch.linalg.solve(a, b) / col
        res = xt - design @ beta
        s = torch.median(res[wt].abs()).clamp_min(0.5) * 1.4826
        rw = torch.clamp(1.0 - (res / (4.685 * s)) ** 2, min=0.0) ** 2
    b6 = beta[0] + modes.T @ beta[1:]
    b = b6.clone()
    c_t, beta_ica = 0.0, 0.0
    if state["phi"] is not None:
        phi = torch.from_numpy(state["phi"]).to(dev).reshape(-1)
        denom = (phi[wt] ** 2).sum().clamp_min(1e-9)
        c_t = float(((xt - b6)[wt] * phi[wt]).sum() / denom)
        beta_ica = float(state["alpha"] * c_t)
        b = b + state["alpha"] * c_t * phi
    sub = state.get("substrate_median")
    if sub is not None and state["substrate"].any():
        smask = torch.from_numpy(state["substrate"]).to(dev)
        st = torch.from_numpy(sub).to(dev)
        b = b.reshape(h, w).clone()
        b[smask] = st
        b6 = b6.reshape(h, w).clone()
        b6[smask] = st
        b = b.reshape(-1)
        b6 = b6.reshape(-1)
    resid = xt - b
    return dict(status="ok", path=state["paths"][frame_index],
                b=b.reshape(h, w).cpu().numpy(), b6=b6.reshape(h, w).cpu().numpy(),
                coeff=beta.cpu().numpy(), c=c_t, beta_ica=beta_ica,
                residual=resid.reshape(h, w).cpu().numpy(),
                valid=state["valid"][frame_index],
                fit_rmse=float(torch.sqrt((resid[wt] ** 2).mean())),
                fit_mad=float(torch.median(resid[wt].abs())), alpha=state["alpha"])


def save_window_state(path: Path, state):
    np.savez_compressed(
        path, mean=state["mean"].astype(np.float32), modes=state["modes"].astype(np.float32),
        phi=(state["phi"] if state["phi"] is not None else np.zeros((1,), np.float32)),
        valid=state["valid"], common=state["common"].astype(np.float32))
    S.write_json(path.with_suffix(".json"), dict(
        ica=state["ica"], spectrum=state["spectrum"], sigma=state["sigma"],
        alpha=state["alpha"], paths=state["paths"], valid_fraction=state["valid_fraction"],
        method=S.METHOD))
