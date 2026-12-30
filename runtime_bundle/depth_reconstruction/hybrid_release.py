"""Frozen CF2/CF3 production choices and sequence rules for Hybrid."""

from hashlib import file_digest
from math import isfinite
from pathlib import Path
import re

from pod_attention_worker import adjacent_path


WORKSPACE = Path(__file__).resolve().parent.parent
ARCHIVE = WORKSPACE / "codexing file"
FOCUS_RELEASE = ARCHIVE / "combustion_field_pod_attention_20261130" / "attention_crop_finetune_20261201"
RANK1_IRREGULAR_RELEASE = FOCUS_RELEASE.parent / "hybrid_rank1_irregular_deploy_20261206" / "weights"
IRREGULAR_BASE = FOCUS_RELEASE.parent / "ordinary_retrain_irregular_20261203"
IRREGULAR_CHAIN = FOCUS_RELEASE.parent / "ordinary_focus_retrain_20261203"
RADIAL_PIPELINE = "yolo_radial"
IRREGULAR_PIPELINE = "yolo_radial_irregular"
B5_PIPELINE = "holoresnet_b5"
B5_RELEASE = "2026-12-22"
V4_B5_PIPELINE = "holoresnet_v4_dual_b5"
V4_PGA_PIPELINE = "holoresnet_v4_dual_pga"
V4_RAW_PIPELINE = "holoresnet_v4_raw_only"
V5_PHYS_PIPELINE = "holoresnet_v5_phys"
ORTHO_PGA_PIPELINE = "ortho_dual_pga"
CLEAN_POD4_PIPELINE = "clean_pod4"
PLANB_SELECTIVE_PIPELINE = "planb_selective_sup"
PLANB_NESTED_PIPELINE = "planb_nested_sup"
PLANB_SELFSUP_PIPELINE = "planb_nested_selfsup"
PLANB_PIPELINES = (PLANB_SELECTIVE_PIPELINE, PLANB_NESTED_PIPELINE, PLANB_SELFSUP_PIPELINE)
V4_B5_RELEASE = "2026-12-24"
V5_RELEASE = "2026-12-27"
TRAIN009_RELEASE = "2026-12-29"
TRAIN010_RELEASE = "2026-12-30"
B5_PIPELINES = (
    PLANB_SELECTIVE_PIPELINE,
    PLANB_NESTED_PIPELINE,
    PLANB_SELFSUP_PIPELINE,
    CLEAN_POD4_PIPELINE,
    ORTHO_PGA_PIPELINE,
    V5_PHYS_PIPELINE,
)
B5_CANDIDATE_BUDGET = 350
B5_DECODE_LIMIT = 600
OVERLAP3D_PIPELINE = "v2_3d20_s2"
OVERLAP3D_T3_PIPELINE = "v2_3d20_s2_t3_hybrid"
OVERLAP3D_PIPELINES = (OVERLAP3D_PIPELINE, OVERLAP3D_T3_PIPELINE)
OVERLAP3D_RELEASE = "2026-12-10"
OVERLAP3D_WEIGHTS = Path(__file__).resolve().parent / "overlap3d_v2/weights"
PHYS_DEFORM_PIPELINE = "phys_deform_v2"
PHYS_DEFORM_RELEASE = "2026-12-18"
PHYS_DEFORM_WEIGHTS = Path(__file__).resolve().parent / "phys_deform_v2/weights"
TINY_RELEASES = tuple(FOCUS_RELEASE.parent / name for name in (
    "scale_relative_depth_ap50_20261202", "tiny_particle_priority_20261202",
    "tiny_single_step_selector_20261202", "tiny_budgeted_rl_20261202",
))
TINY_SENSOR_SHAPE = (1024, 1280)
EVENT_STUDY = ARCHIVE / "microburst_temporal_recognition_20261130"
EVENT_RELEASE = EVENT_STUDY / "main30_substrate_finetune_ablation_20261201"
EVENT_DATA_SHA256 = "789fc0de93b9c521cb1f5135071661d10e0c530f0abcb44dab15c67a7d0ee43a"
RELEASE = "2026-12-01"
RADIAL_RELEASE = "2026-12-06"
IRREGULAR_RELEASE = "2026-12-03b"
MICROBURST_COLOR = "#ffbf64"
ASSETS = {
    OVERLAP3D_PIPELINE: (OVERLAP3D_WEIGHTS / "v2_3d20_s2_last.pt",
                         "83223d5eab5a00a98eea6e43a1baaf44200d3ca3632710fc428ed427c13eec22"),
    OVERLAP3D_T3_PIPELINE: (OVERLAP3D_WEIGHTS / "v2_3d20_s2_t3_hybrid_last.pt",
                            "aa919bf769e8a8aa2410c15904c5cff14f63775a7a5544bda34aaf7cf79c4f89"),
    PHYS_DEFORM_PIPELINE: (PHYS_DEFORM_WEIGHTS / "phys_deform_v3_step2400_ema.pt",
                           "c8019127a25cb82fd374040592498c3806ebadef80311d390853a183a2507471"),
    PLANB_SELECTIVE_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_planb_selective_sup_step400_ema.pt",
                               "4b765454bb8a927b24952c048f5b62d3483e76ed47887d1dc8f6f88383a5543d"),
    PLANB_NESTED_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_planb_nested_sup_step400_ema.pt",
                            "a386807926562d2960bffadce6dbd0e5f054df2abe36c84e91535100be420538"),
    PLANB_SELFSUP_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_planb_nested_selfsup_step400_ema.pt",
                             "b3c1132c1611c304d3cf7f08ae36223d9477b78e5e88028fe62b56c7eeda6bfd"),
    ORTHO_PGA_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_ortho_dual_pga_step400_ema.pt",
                         "da6dec0f7ac4e76fd53bf4dd23dafbc05fdce4719ce3faab2fcc78b084dfccb6"),
    CLEAN_POD4_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_clean_pod4_step400_ema.pt",
                          "bf99406ba60cf1e83396bb45f6c86d5eddb981306eada0798098486dc6f9b9b3"),
    # Backward-compatible aliases pointing to latest TRAIN-010 replacements
    V4_PGA_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_ortho_dual_pga_step400_ema.pt",
                      "da6dec0f7ac4e76fd53bf4dd23dafbc05fdce4719ce3faab2fcc78b084dfccb6"),
    B5_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_clean_pod4_step400_ema.pt",
                  "bf99406ba60cf1e83396bb45f6c86d5eddb981306eada0798098486dc6f9b9b3"),
    V4_RAW_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_clean_pod4_step400_ema.pt",
                      "bf99406ba60cf1e83396bb45f6c86d5eddb981306eada0798098486dc6f9b9b3"),
    V5_PHYS_PIPELINE: (Path(__file__).resolve().parent / "holoresnet_b5_weights/v5_phys_step100_ema.pt",
                       "1a79662bee8b3d64051cc9e9406bd4021f351a8faa3ab45f34ffd3ebb487edae"),
    "attention": (FOCUS_RELEASE / "weights/augmented_crop_lr0.00050.pt",
                  "34a59ba8aa9bce6df5fc1639637770cc5220de204278e4d071d3e212edbeba22"),
    "radial_yolo": (RANK1_IRREGULAR_RELEASE / "yolo26n_p2_150.pt",
                    "3baf9761e87ca4ced5e08cf3823cdcabaf35c031db0bdad063767225348749b6"),
    "radial_coarse_cnn": (RANK1_IRREGULAR_RELEASE / "depth_cnn.pt",
                          "a672efcc00d9573c067dd424731d70463fc9527633107326388c2614adb6faac"),
    "radial_pod_attention": (RANK1_IRREGULAR_RELEASE / "pod_attention_best.pt",
                             "84d7650782293068a6f6334071d6cb7b8102ca07595e865b7443eb7ef6cfb3a8"),
    "radial_peak": (RANK1_IRREGULAR_RELEASE / "peak_best.pt",
                    "989c377d0e31b40b144b3a247c9277d522d419c59af6d69c90271c59b6100f76"),
    "radial_peak_features": (RANK1_IRREGULAR_RELEASE / "peak_features.npz",
                             "2f8ce2ced0b718d820bb31a54ce61c0b261466250ca94f07c650b78164eac5d3"),
    "radial_size": (RANK1_IRREGULAR_RELEASE / "size_best.pt",
                    "12f4a4f5900417003ff56ace80ba4d06d8e0b4c1ce52560eabdcbb05602d061d"),
    "irregular_yolo": (IRREGULAR_BASE / "yolo26n_p2_150.pt",
                       "5e9d7d5a7cef6e5fa7b93c635f1cd353301bb2117ac6074bf929acde9f7cc581"),
    "irregular_coarse_cnn": (IRREGULAR_BASE / "depth_cnn.pt",
                             "485d4548e5cffb0363e2fa397317d7640f80df334be6e89ca99c66abaa24b174"),
    "irregular_pod_attention": (IRREGULAR_CHAIN / "pod_attention_best.pt",
                                "c2e1705a0b9e688764095f6f3d96a165f1526bc87c4e9972898675561c74c64d"),
    "irregular_peak": (IRREGULAR_CHAIN / "peak_best.pt",
                       "3f7102ce74c8262da4fc028f1021ebd852f48b835606b35d60ad35b80d53024e"),
    "irregular_peak_features": (IRREGULAR_CHAIN / "peak_features.npz",
                                "8fece31d27ba4c552f7119317362c152ee09e6db5f04daf60ed6c18e7002670d"),
    "irregular_size": (IRREGULAR_CHAIN / "size_best.pt",
                       "62adbd01eb50ae4896bf496606cef925e48cd4f2bf54d29e7a8bca3435c663c9"),
    "event_detector": (EVENT_RELEASE / "weights/lr0.00012_w8_s73364.pt",
                       "dcf9ceb5dcd087eabc1383c4209961e167ff61adf44aebe0a6f7bfc9c1233435"),
    "event_tracker": (EVENT_RELEASE / "weights/track_head.pt",
                      "dafe82d61c1c577ba774726bd181470e7371db20eccac1e6e8206a2c4252708f"),
    "event_scorer": (EVENT_RELEASE / "weights/candidate_plus_substrate.pt",
                     "d72993c6e869c79e64e032706f4f66f697399897891201ba0bc3e6f2b33e4632"),
}


def b5_score_threshold(value):
    if value is None or value == "":
        return None
    threshold = float(value)
    if not isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("B5 分数阈值须在 0–1 之间，留空按候选上限。")
    return threshold


def upgrade_hybrid_pipeline(pipeline):
    return {"automatic": CLEAN_POD4_PIPELINE, "gated_a2": CLEAN_POD4_PIPELINE, "current40": OVERLAP3D_PIPELINE,
            "current": CLEAN_POD4_PIPELINE,
            V4_RAW_PIPELINE: CLEAN_POD4_PIPELINE,
            "difference_only": ORTHO_PGA_PIPELINE,
            B5_PIPELINE: CLEAN_POD4_PIPELINE,
            V4_PGA_PIPELINE: ORTHO_PGA_PIPELINE,
            V4_B5_PIPELINE: ORTHO_PGA_PIPELINE,
            OVERLAP3D_T3_PIPELINE: ORTHO_PGA_PIPELINE,
            RADIAL_PIPELINE: PHYS_DEFORM_PIPELINE,
            IRREGULAR_PIPELINE: PHYS_DEFORM_PIPELINE}.get(pipeline, pipeline)

for release, assets in zip(TINY_RELEASES, (
    {
        "locked_policy.json": "185dfc8a8a0adc5e046440c26d49c7c773d893de3d0be8f07027ef68472a05a7",
        "learned_locked_policy.json": "f32426cf8e11022c81df15956824e897d9251058c619282625057f57042f7001",
        "scale_calibration.joblib": "7e50b8ec87ed9808890a54b8fc831ef8df5b1e0bc932dd430c95fe34ba95229a",
        "scripts/evaluate_scales.py": "4303e66e5aa2777f77c0364acdb38876d2aeb2e4e3bbcf949f67089be45e94f9",
        "scripts/extract_candidates.py": "8fbf09add29618b6c043d54fdd3c9685628704428623d92fdeccf177ec5e5650",
        "scripts/learn_calibration.py": "19c8db0d0892c6e2885fdecc176a701fde203b0477cddaa5cf7690a190637379",
    },
    {
        "policy.json": "bcaaa7c6d112690d2403be816c09f45ea9e35aaf45f3a113571c05d745343c7b",
        "tiny_particle_models.joblib": "9a2d06a8f146da015e57fbacfa8c502fe18b3a34a79157b7bd543edb9a8d5585",
        "scripts/tiny_hypotheses.py": "da65e007e2ff7d5887d7a773b13f9a930e50a41e278c9b6ba909afe4acaf1418",
        "scripts/fit_tiny.py": "657cc355e96c891f710937acf969098c99e2e40909894cd84128c4623e2b9670",
    },
    {
        "policy.json": "874e53bfe2a794556d0f5daf17810c26c3e343d2f0d4d2734cc3105d0d932b95",
        "action_cost_models.joblib": "4907065eac96a9998e3c043ee6286d9695fe800513734be284f1bc0b7e7456cf",
        "scripts/peak_features.py": "0625ad6bf885234b02581bc429b6d37e36b428eda69f0a2f0fa81527c6ca76d4",
        "scripts/train_selector.py": "2d1bb49b76fad27552f02d1e63405e14bf855abdbddd81920fdcd18a96149cd9",
    },
    {
        "policy.json": "f1d906b65554e533feffa54e09dd233585065c333c0b84e06f4cc21548440662",
        "normalization.npz": "e69022a0f6f7909844362872eaf90a98d97503d60b90065822aabd9043067bc1",
        "budgeted_q.pt": "c473ac0b2ea7d35e4f8162fa51de10fa5923df0858e2476dc090bccc4f52a602",
        "scripts/acquire_views.py": "21ccc09c948a0d71d8ae8d9c07b1f3453b11b0e2dd48f492502a62ec4acb8bd4",
        "scripts/train_budgeted_q.py": "07dcee07060c586b1b86e9de27136c9cda6dcef8437da906120b1b63a4871ae7",
    },
), strict=True):
    ASSETS.update({f"tiny/{release.name}/{name}": (release / name, sha) for name, sha in assets.items()})

TINY_ASSET_KEYS = tuple(name for name in ASSETS if name.startswith("tiny/"))
RADIAL_ASSET_KEYS = tuple(name for name in ASSETS if name.startswith("radial_"))
IRREGULAR_ASSET_KEYS = tuple(name for name in ASSETS if name.startswith("irregular_"))

# The default and historical irregular bundles both use nine planes at 1 mm spacing.
RADIAL_SPECS = {
    RADIAL_PIPELINE: dict(release=RADIAL_RELEASE, prefix="radial", layers=9, adaptive=False,
                          source="yolo26n_p2_150_rank1_irregular"),
    IRREGULAR_PIPELINE: dict(release=IRREGULAR_RELEASE, prefix="irregular", layers=9, adaptive=False,
                             source="yolo26n_p2_150"),
}
RADIAL_PIPELINE_ASSETS = {RADIAL_PIPELINE: RADIAL_ASSET_KEYS, IRREGULAR_PIPELINE: IRREGULAR_ASSET_KEYS}
RADIAL_PIPELINES = tuple(RADIAL_SPECS)


def verify_assets(*keys):
    records = {}
    for key in keys:
        path, expected = ASSETS[key]
        with path.open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Hybrid 冻结权重的 SHA-256 不匹配：{path}")
        records[key] = {"path": str(path), "sha256": digest}
    return records


def recording_key(path):
    match = re.fullmatch(r"(.*?)(\d+)", path.stem)
    return path.parent, match[1].casefold() if match else None


def reserve_hybrid_output(folder, positioning_label, paths):
    """Reserve a readable, unique directory using the actual selected frame names."""
    first, last = paths[0], paths[-1]
    begin = re.fullmatch(r"(.*?)(\d+)", first.stem)
    end = re.fullmatch(r"(.*?)(\d+)", last.stem)
    same_recording = begin and end and recording_key(first) == recording_key(last)
    if same_recording:
        source = begin[1].rstrip("_.- ") or first.parent.name
        start, finish = begin[2], end[2]
    else:
        source = first.stem
        start = begin[2] if begin else "1"
        finish = start if first == last else last.stem

    def safe(value, limit):
        return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)[:limit].rstrip(" ._") or "帧"

    label = positioning_label.replace(" + ", "")
    base = f"{safe(label, 38)}_{safe(source, 80)}_{safe(start, 38)}_{safe(finish, 70)}"
    counter = 1
    while True:
        path = folder / (base if counter == 1 else f"{base}_{counter:02d}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            counter += 1


def validate_focus_inputs(paths):
    if len(set(paths)) != len(paths):
        raise ValueError("待处理范围包含重复帧。")
    if len(paths) >= 3 and len({recording_key(path) for path in paths}) != 1:
        raise ValueError("燃烧时序 POD 的输入须来自同一录像、同一燃烧阶段。请分段运行。")


def tiny_windows(paths):
    start = 0
    for end in range(1, len(paths) + 1):
        if end < len(paths) and adjacent_path(paths[end - 1], paths[end]):
            continue
        while end - start > 6:
            size = min(6, end - start - 3)
            yield start, start + size
            start += size
        yield start, end
        start = end


def event_windows(paths):
    """Return six-frame windows with disjoint owned transitions, favoring central context."""
    spans = []
    start = 0
    for end in range(1, len(paths) + 1):
        if end == len(paths) or not adjacent_path(paths[end - 1], paths[end]):
            if end - start >= 6:
                spans.append((start, end))
            start = end
    for first, end in spans:
        windows = list(range(first, end - 5, 3))
        if windows[-1] != end - 6:
            windows.append(end - 6)
        left = first
        for i, start in enumerate(windows):
            right = (start + windows[i + 1] + 4) // 2 + 1 if i + 1 < len(windows) else end - 1
            yield start, left, right
            left = right
