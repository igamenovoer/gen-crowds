"""Recover failing crowd motion windows under a bounded generation budget."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from dataclasses import replace

import numpy as np

from gen_crowds.compile import CrowdEpisode
from gen_crowds.ground import (
    GroundingBackend,
    GroundingConfig,
    ground_animated_crowd,
    ground_skeleton_track,
)
from gen_crowds.motion import AnimatedCrowd, MotionGenerator, synthesize_window_retake
from gen_crowds.scene import NavScene

from .audit import audit_animated_crowd
from .types import (
    VIOLATION_KINDS,
    AuditConfig,
    RetakeAttemptRecord,
    RetakeConfig,
    Stage5CrowdAudit,
    VerifiedCrowdResult,
)


_Window = tuple[str, int]
_Pair = frozenset[_Window]
_PRIORITY = {kind: index for index, kind in enumerate(VIOLATION_KINDS)}


def _window_drift(
    crowd: AnimatedCrowd, episode: CrowdEpisode, window: _Window
) -> float:
    avatar_id, index = window
    track = crowd.tracks[avatar_id]
    plan = episode.avatars[avatar_id]
    span = plan.windows[index]
    # Match the realized output clock even when the generator and simulator run at different rates.
    in_window = (track.timestamps_s >= span.t_start_s) & (
        track.timestamps_s <= span.t_end_s
    )
    times = track.timestamps_s[in_window]
    reference_xy = np.column_stack(
        [
            np.interp(times, episode.timestamps_s, plan.positions_xyz[:, axis])
            for axis in (0, 1)
        ]
    )
    distances = np.linalg.norm(
        track.root_positions_xyz[in_window, :2] - reference_xy, axis=1
    )
    return float(np.max(distances, initial=0.0))


def _targets(
    crowd: AnimatedCrowd,
    episode: CrowdEpisode,
    audit: Stage5CrowdAudit,
    prior_pairs: set[_Pair],
) -> Iterator[tuple[_Window, str, _Pair | None]]:
    drifts: dict[_Window, float] = {}
    seen: set[tuple[str, _Window | _Pair]] = set()
    for violation in sorted(
        audit.violations, key=lambda v: (_PRIORITY[v.kind], v.avatar_id, v.window_index)
    ):
        window = (violation.avatar_id, violation.window_index)
        if violation.kind != "pairwise_collision":
            key = (violation.kind, window)
            if key not in seen:
                seen.add(key)
                yield window, violation.kind, None
            continue

        peer = (violation.peer_avatar_id, violation.peer_window_index)
        if peer[0] is None or peer[1] is None:
            raise ValueError("A pairwise collision must identify both avatar windows")
        pair = frozenset((window, peer))
        key = (violation.kind, pair)
        if key in seen:
            continue
        seen.add(key)
        for member in pair:
            if member not in drifts:
                drifts[member] = _window_drift(crowd, episode, member)
        first, second = sorted(pair, key=lambda member: (-drifts[member], member))
        yield first, violation.kind, pair
        if pair in prior_pairs:
            yield second, violation.kind, pair


def _advance_rejected_attempts(
    source: AnimatedCrowd,
    avatar_id: str,
    indices: range,
    last_attempt: dict[_Window, int],
) -> AnimatedCrowd:
    # Stage 3 derives the next seed from the previous retake index. Rejected takes
    # still consume that index, but must never replace the accepted motion or its provenance.
    provenance = list(source.provenance[avatar_id])
    changed = False
    for index in indices:
        previous = last_attempt.get((avatar_id, index), provenance[index].retake_index)
        if previous != provenance[index].retake_index:
            provenance[index] = replace(provenance[index], retake_index=previous)
            changed = True
    if changed:
        return replace(
            source,
            provenance={**source.provenance, avatar_id: provenance},
            fingerprint="",
        )
    return source


def verify_and_recover_crowd(
    scene: NavScene,
    episode: CrowdEpisode,
    crowd: AnimatedCrowd,
    generator: MotionGenerator,
    *,
    audit_config: AuditConfig | None = None,
    retake_config: RetakeConfig | None = None,
    grounding_config: GroundingConfig | None = None,
    grounding_backend: GroundingBackend | None = None,
) -> VerifiedCrowdResult:
    """Ground, audit and selectively regenerate failing windows, retaining each attempt's outcome."""
    if not isinstance(generator, MotionGenerator):
        raise TypeError("generator must implement the MotionGenerator protocol")
    config = retake_config if retake_config is not None else RetakeConfig()
    if not isinstance(config, RetakeConfig):
        raise TypeError("retake_config must be a RetakeConfig")
    # Retain the pre-grounding source for stitching, including crowds reloaded without a window cache.
    source = crowd
    current = crowd
    report = None
    if config.auto_ground:
        grounded = ground_animated_crowd(
            scene,
            episode,
            crowd,
            backend=grounding_backend,
            config=grounding_config,
        )
        current, report = grounded.crowd, grounded.report

    initial = audit_animated_crowd(scene, episode, current, config=audit_config)
    audit = initial
    history: list[RetakeAttemptRecord] = []
    counts: Counter[_Window] = Counter()
    last_attempt: dict[_Window, int] = {}
    prior_pairs: set[_Pair] = set()
    remaining = config.max_total_retakes
    for round_index in range(1, config.max_rounds + 1):
        if audit.passed or remaining == 0:
            break
        attempted: set[_Window] = set()
        new_pairs: set[_Pair] = set()
        while remaining and not audit.passed:
            # Each accepted candidate changes the joint audit. Select only from the latest violations.
            for window, reason, pair in _targets(current, episode, audit, prior_pairs):
                if window in attempted:
                    continue
                avatar_id, index = window
                end = index + 1
                if generator.capabilities().continuation_mode == "seed_keyframe":
                    end = len(episode.avatars[avatar_id].windows)
                indices = range(index, end)
                if len(indices) <= remaining and all(
                    counts[avatar_id, i] < config.max_retakes_per_window
                    for i in indices
                ):
                    break
            else:
                break

            attempted.update((avatar_id, i) for i in indices)
            if pair is not None:
                new_pairs.add(pair)
            retake_source = _advance_rejected_attempts(
                source, avatar_id, indices, last_attempt
            )
            candidate_source = synthesize_window_retake(
                retake_source,
                episode,
                generator,
                avatar_id=avatar_id,
                window_index=index,
                tightness_override="strict",
            )
            remaining -= len(indices)
            for i in indices:
                counts[avatar_id, i] += 1
                last_attempt[avatar_id, i] = candidate_source.provenance[avatar_id][
                    i
                ].retake_index

            candidate = candidate_source
            candidate_report = report
            if report is not None:
                grounded_track = ground_skeleton_track(
                    scene,
                    candidate_source.tracks[avatar_id],
                    episode.avatars[avatar_id],
                    episode.timestamps_s,
                    backend=grounding_backend,
                    config=grounding_config,
                )
                candidate = replace(
                    candidate_source,
                    tracks={**current.tracks, avatar_id: grounded_track.track},
                    fingerprint="",
                )
                candidate_report = replace(
                    report, avatars={**report.avatars, avatar_id: grounded_track.report}
                )
            after = audit_animated_crowd(scene, episode, candidate, config=audit_config)
            improved = (
                after.total_violation_severity < audit.total_violation_severity - 1e-6
            )
            accepted = after.passed or improved or not config.keep_best
            provenance = candidate_source.provenance[avatar_id][index]
            history.append(
                RetakeAttemptRecord(
                    round_index=round_index,
                    avatar_id=avatar_id,
                    window_index=index,
                    reason=reason,
                    retake_index=provenance.retake_index,
                    seed=provenance.seed,
                    tightness_override="strict",
                    before_violation_count=len(audit.violations),
                    after_violation_count=len(after.violations),
                    before_severity=audit.total_violation_severity,
                    after_severity=after.total_violation_severity,
                    accepted=accepted,
                )
            )
            if accepted:
                source, current, audit, report = (
                    candidate_source,
                    candidate,
                    after,
                    candidate_report,
                )

        prior_pairs.update(new_pairs)
        if not attempted:
            break
    return VerifiedCrowdResult(current, initial, audit, report, tuple(history))
