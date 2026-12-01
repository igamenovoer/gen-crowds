"""Schema-v1 JSON exchange for a joint crowd audit."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..motion.io import _read_json_file, _validate_envelope, _write_json_payload
from ..scene.io import (
    NAVSCENE_FRAME,
    NAVSCENE_UNITS,
    _normalize_payload_for_hash,
    compute_payload_fingerprint,
)
from .types import AuditViolation, AvatarAuditSummary, Stage5CrowdAudit

AUDIT_SCHEMA_VERSION = 1


def _audit_payload(audit: Stage5CrowdAudit) -> dict[str, Any]:
    return _normalize_payload_for_hash(
        {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "artifact_type": "crowd_audit",
            "units": NAVSCENE_UNITS,
            "frame": NAVSCENE_FRAME,
            "scene_fingerprint": audit.scene_fingerprint,
            "episode_fingerprint": audit.episode_fingerprint,
            "crowd_fingerprint": audit.crowd_fingerprint,
            "passed": audit.passed,
            "min_wall_clearance_m": audit.min_wall_clearance_m,
            "min_pairwise_body_gap_m": audit.min_pairwise_body_gap_m,
            "max_root_drift_m": audit.max_root_drift_m,
            "max_foot_penetration_m": audit.max_foot_penetration_m,
            "max_stance_gap_m": audit.max_stance_gap_m,
            "total_violation_severity": audit.total_violation_severity,
            "avatar_summaries": {
                aid: asdict(summary) for aid, summary in audit.avatar_summaries.items()
            },
            "violations": [asdict(v) for v in audit.violations],
        }
    )


def compute_crowd_audit_fingerprint(audit: Stage5CrowdAudit) -> str:
    return compute_payload_fingerprint(_audit_payload(audit))


def save_crowd_audit(audit: Stage5CrowdAudit, path: str | Path) -> Path:
    """Save the canonical audit and its SHA-256 fingerprint."""
    payload = _audit_payload(audit)
    payload["fingerprint"] = audit.fingerprint
    return _write_json_payload(payload, path)


def load_crowd_audit(
    path: str | Path, *, verify_fingerprint: bool = True
) -> Stage5CrowdAudit:
    """Load an audit, verifying the stored fingerprint and derived metrics by default."""
    data = _validate_envelope(
        _read_json_file(path, "crowd_audit"),
        expected_artifact_type="crowd_audit",
        verify_fingerprint=verify_fingerprint,
    )
    try:
        summaries = {
            aid: AvatarAuditSummary(**entry)
            for aid, entry in data["avatar_summaries"].items()
        }
        if any(aid != summary.avatar_id for aid, summary in summaries.items()):
            raise ValueError("Avatar summary ID differs from its key")
        audit = Stage5CrowdAudit(
            scene_fingerprint=data["scene_fingerprint"],
            episode_fingerprint=data["episode_fingerprint"],
            crowd_fingerprint=data["crowd_fingerprint"],
            avatar_summaries=summaries,
            violations=tuple(AuditViolation(**entry) for entry in data["violations"]),
            total_violation_severity=data["total_violation_severity"],
        )
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError(f"Invalid crowd_audit payload: {exc}") from exc
    if verify_fingerprint and audit.fingerprint != data["fingerprint"]:
        raise ValueError(
            "Stored crowd audit metrics disagree with the reconstructed report"
        )
    return audit
