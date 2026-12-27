"""Production adapter for the frozen temporal detector and track scorer."""

from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

from hybrid_all_focus import draw_events
from hybrid_event_modes import NEAR_EVENTS, event_mode
from hybrid_release import EVENT_DATA_SHA256, EVENT_RELEASE, EVENT_STUDY, RELEASE, verify_assets
from holography_core.substrate_reference import tracked_substrate_mask
from pod_attention_worker import write_json


EVENT_FIELDS = (
    "event_id", "frame_index", "previous_frame_index", "source_image", "previous_image",
    "x_px", "row_px_from_top", "score", "detector_score", "depth_branch", "small_head", "window_first_frame",
)


class EventRecognizer:
    def __init__(self, device):
        self.device = device
        self.assets = verify_assets("event_detector", "event_tracker", "event_scorer")
        script_dir = (EVENT_RELEASE / "changed_files" / "codexing temp file" / EVENT_STUDY.name
                      / EVENT_RELEASE.name / "scripts")
        if not (script_dir / "fit_temporal_track_input.py").is_file():
            raise FileNotFoundError(f"找不到冻结微爆推理依赖：{script_dir}")
        if str(script_dir) not in sys.path:
            sys.path.insert(0, str(script_dir))
        # Reuse frozen inference functions without calling training initialization.
        import finetune_detector as protocol
        import fit_temporal_track_input as tracks

        self.protocol = protocol
        self.tracks = tracks
        self.read_gray = protocol.base.load_gray
        checkpoints = [torch.load(self.assets[key]["path"], map_location="cpu", weights_only=True)
                       for key in ("event_detector", "event_tracker", "event_scorer")]
        if any(model["dataset_index_sha256"] != EVENT_DATA_SHA256 for model in checkpoints):
            raise ValueError("微爆权重的训练索引版本不一致。")
        detection, observation, scoring = checkpoints
        self.detector = self.protocol.multi.Pyramid(False, True)
        self.detector.load_state_dict(detection["state"])
        self.detector.to(device=device, memory_format=torch.channels_last).eval()
        self.observer = self.protocol.multi.Pyramid(False, True)
        self.observer.head = torch.nn.Conv2d(16, 6, 1)
        self.observer.load_state_dict(observation["state"])
        self.observer.to(device=device, memory_format=torch.channels_last).eval()
        self.scorer = self.tracks.CandidateScorer().eval()
        self.scorer.load_state_dict(scoring["state"])
        self.threshold = scoring["selected"]["threshold"]
        self.branch = scoring["branch"]
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    @torch.inference_mode()
    def predict(self, frames, group, mask, check_stop, *, pitch_um):
        h, w = frames[0].shape
        if (h, w) not in ((1024, 1280), (1024, 1024)) or any(im.shape != (h, w) for im in frames):
            raise ValueError("微爆模型支持同尺寸的 1280×1024 或 1024×1024 原始连续灰度帧。")
        if mask is not None and mask.shape != (h, w):
            raise ValueError("基底掩膜与待处理图像的尺寸不一致。")
        with torch.cuda.device(self.device):
            x = self.protocol.main30.input_features(frames, pitch_um).cpu().unsqueeze(0)
            check_stop()
            clip = dict(width=w, height=h, group=group)
            pool = self.protocol.rank(self.detector, x, [clip])
            check_stop()
            logits = self.protocol.multi.predict(self.observer, x)
            surface = self.protocol.origin.substrate_distance(mask) if mask is not None and mask.any() else None
            paths = self.protocol.origin.clip_tracks(logits, clip, surface)
            tensors = self.tracks.candidate_inputs(pool, [paths])
            scores = self.tracks.adjusted(self.scorer, pool, self.tracks.branch_inputs(self.branch, pool, tensors))
        return [p for p in scores if p["score"] >= self.threshold]


def run_events(job, output, paths, windows, device, progress, check_stop, *, pitch_um, substrate):
    mode = event_mode(job)
    progress(0, "正在加载时序检测器与轨迹评分头")
    recognizer = EventRecognizer(device)
    optics = job["optics"]
    group = "CF3" if optics in ("CF4", "CF5") else optics
    review, reviews, review_fields = None, [], ()
    if mode == NEAR_EVENTS:
        from hybrid_near_event_review import REVIEW_FIELDS, NearEventReview

        review = NearEventReview(group, pitch_um, device)
        review_fields = ("temporal_candidate_id", "detector_channel", *REVIEW_FIELDS)
    initial_mask, substrate_metadata, substrate_reference = substrate
    event_dir = output / "events"
    event_dir.mkdir()
    mask_file = None
    if initial_mask is not None and initial_mask.any():
        mask_file = "events/sequence_substrate.png"
        Image.fromarray(initial_mask.astype(np.uint8) * 255).save(output / mask_file)
    overlays, by_frame, events, processed = {}, {}, [], []
    cached = {}
    for ordinal, (start, left, right) in enumerate(windows, 1):
        check_stop()
        progress(100 * (ordinal - 1) / len(windows), f"微爆 · 时序窗口 {ordinal}/{len(windows)}")
        indices = range(start, start + 6)
        cached = {i: cached[i] if i in cached else recognizer.read_gray(paths[i]) for i in indices}
        frames = list(cached.values())
        mask = initial_mask if substrate_reference is None else tracked_substrate_mask(
            substrate_reference, paths[start], frames[0])
        window_mask_file = mask_file
        if substrate_reference is not None and mask.any():
            window_mask_file = f"events/window_{ordinal:05d}_substrate.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(output / window_mask_file)
        points = recognizer.predict(frames, group, mask, check_stop, pitch_um=pitch_um)
        check_stop()
        for point in sorted(points, key=lambda p: (p["transition"], -p["score"])):
            pair = start + point["transition"]
            if left <= pair < right:
                current = pair + 1
                event = dict(event_id=len(events) + 1, frame_index=current + 1, previous_frame_index=pair + 1,
                             source_image=str(paths[current]), previous_image=str(paths[pair]),
                             x_px=point["x"], row_px_from_top=point["y"], score=point["score"],
                             detector_score=point["base_score"], depth_branch=("near" if point["channel"] == 0 else "far"),
                             small_head=point["small_head"], window_first_frame=start + 1)
                if review is not None:
                    check_stop()
                    evidence = review.inspect(cached[pair], point, mask, pair + 1)
                    event.update(evidence, temporal_candidate_id=len(reviews) + 1, detector_channel=point["channel"],
                                 depth_branch="near_100mm" if evidence["physics_status"] == "eligible" else None)
                    reviews.append(dict(event, event_id=event["event_id"] if event["depth_branch"] else None))
                    if event["physics_status"] != "eligible":
                        continue
                events.append(event)
                by_frame.setdefault(current + 1, []).append(event)
        for index in range(left + 1, right + 1):
            if index + 1 in by_frame:
                overlay = Image.fromarray(np.asarray(cached[index], dtype=np.uint8)).convert("RGB")
                draw_events(overlay, by_frame[index + 1])
                name = f"events/{index + 1:05d}_{paths[index].stem}.png"
                overlay.save(output / name)
                overlays[str(index + 1)] = name
        processed.append(dict(first_frame=start + 1, last_frame=start + 6, first_pair=left + 1,
                              last_pair=right, substrate_mode=substrate_metadata["mode"], substrate_mask=window_mask_file,
                              substrate_source=substrate_metadata["reference_source"],
                              substrate_threshold=substrate_metadata["threshold_uint8"],
                              substrate_best_z_mm=substrate_metadata.get("reference_z_mm"),
                              substrate_mask_fraction=float(mask.mean()) if mask is not None else 0.))
        write_json(output / "microburst_events.json", events)
        physics = {}
        depth_branches = {"near": "near_field", "far": "far_field_1000_to_2000_mm_specialist"}
        if review is not None:
            depth_branches = {"near_100mm": "template support inside the 0-100 mm scope"}
            physics = dict(event_mode=mode, physics_review=review.metadata(),
                           physical_review_counts=dict(Counter(row["physics_status"] for row in reviews)),
                           temporal_candidates=len(reviews), review_table="microburst_physics_review.csv")
            with (output / "microburst_physics_review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=EVENT_FIELDS + review_fields)
                writer.writeheader()
                writer.writerows(reviews)
        write_json(output / "microburst_manifest.json", dict(
            release=RELEASE, optics=optics, model_group=group, effective_pixel_size_um=pitch_um,
            models=recognizer.assets, score_threshold=recognizer.threshold,
            branch=recognizer.branch, evaluated_pairs=sum(p["last_pair"] - p["first_pair"] + 1 for p in processed),
            total_selected_frame_pairs=len(paths) - 1, frames=[str(p) for p in paths], windows=processed,
            substrate_mask_source=substrate_metadata["reference_source"], overlays=overlays,
            validated_on="frozen_temporal_detector_only" if review else "synthetic_holdout",
            depth_branches=depth_branches, **physics,
            coordinate_convention="x right and row down in raw sensor pixels",
        ))
    with (output / "microburst_events.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=EVENT_FIELDS + review_fields)
        writer.writeheader()
        writer.writerows(events)
    if review is not None:
        progress(100, f"微爆 · {len(events)}/{len(reviews)} 个候选通过 100 mm 物理复核")
    else:
        progress(100, f"微爆 · {len(events)} 个待复核候选")
    return by_frame
