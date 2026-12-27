"""Event-only settings shared by the Hybrid GUI and worker."""


LEGACY_EVENTS = "temporal_release"
NEAR_EVENTS = "near100_radial_review_v1"
EVENT_MODES = {"时序微爆（原版）": LEGACY_EVENTS, "100 mm 物理复核（实验）": NEAR_EVENTS}
MIN_PARENT_UM = {"CF2": 50.0, "CF3": 40.0}
MAX_DISTANCE_MM = 100.0


def event_mode(job):
    mode = job.get("event_mode", LEGACY_EVENTS)
    if mode not in EVENT_MODES.values():
        raise ValueError(f"未知的微爆算法：{mode}")
    if job.get("task", "both") != "focus" and mode == NEAR_EVENTS and job["optics"] not in MIN_PARENT_UM:
        raise ValueError("100 mm 物理复核目前仅支持 CF2 和 CF3。")
    return mode
