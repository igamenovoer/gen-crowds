"""Stage 3 multi-avatar motion synthesis orchestrator, bounded concurrency, and targeted retakes."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import math
from typing import TYPE_CHECKING

import numpy as np

from .capabilities import MotionBackendCapabilities
from .contracts import (
    VALID_TIGHTNESS_TIERS,
    AnimatedCrowd,
    ConstraintSample,
    MotionWindowRequest,
    PoseSnapshot,
    SkeletonTrack,
    TightnessTier,
    WindowProvenance,
)
from .protocol import BatchMotionGenerator, MotionGenerator
from .stitch import StitchSelector, stitch_window_tracks

if TYPE_CHECKING:
    from gen_crowds.compile.types import CompiledAvatarTrack, CrowdEpisode, MotionWindow


def derive_window_seed(
    base_seed: int,
    avatar_id: str,
    window_index: int,
    retake_index: int = 0,
) -> int:
    """Derive a deterministic cross-platform 31-bit seed for one (avatar, window, retake)."""
    key = f"{int(base_seed)}:{avatar_id}:w{int(window_index)}:r{int(retake_index)}".encode("utf-8")
    digest = sha256(key).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False) & 0x7FFFFFFF


def _resample_window_arrays(
    av_track: CompiledAvatarTrack,
    window: MotionWindow,
    episode_ts: np.ndarray,
    episode_dt_s: float,
    output_fps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    sf = window.start_frame
    ef = window.end_frame
    src_ts = episode_ts[sf : ef + 1]
    src_pos = av_track.positions_xyz[sf : ef + 1]
    src_hdg = av_track.headings_rad[sf : ef + 1]
    src_spd = av_track.speeds_mps[sf : ef + 1]

    target_dt = 1.0 / output_fps
    if abs(episode_dt_s - target_dt) <= 1e-6 or src_ts.size <= 1:
        return src_ts.copy(), src_pos.copy(), src_hdg.copy(), src_spd.copy()

    # Snap endpoints onto a shared global output_fps grid so adjacent windows share exact timestamps.
    k0 = int(round(float(src_ts[0]) * output_fps))
    k1 = int(round(float(src_ts[-1]) * output_fps))
    if k1 <= k0:
        k1 = k0 + 1
    out_ts = np.arange(k0, k1 + 1, dtype=np.float64) / output_fps
    clamped_t = np.clip(out_ts, float(src_ts[0]), float(src_ts[-1]))

    out_pos = np.empty((out_ts.size, 3), dtype=np.float64)
    for axis in range(3):
        out_pos[:, axis] = np.interp(clamped_t, src_ts, src_pos[:, axis])
    unwrapped = np.unwrap(src_hdg)
    out_hdg = (np.interp(clamped_t, src_ts, unwrapped) + math.pi) % (2.0 * math.pi) - math.pi
    out_spd = np.maximum(0.0, np.interp(clamped_t, src_ts, src_spd))
    return out_ts, out_pos, out_hdg, out_spd


def _remap_constraints(
    window: MotionWindow,
    out_ts: np.ndarray,
    caps: MotionBackendCapabilities,
    tightness_override: TightnessTier | None,
) -> tuple[ConstraintSample, ...]:
    remapped: list[ConstraintSample] = []
    for sample in window.constraints:
        local_idx = int(np.argmin(np.abs(out_ts - sample.time_s)))
        tier = tightness_override if tightness_override is not None else sample.tightness
        constrain_hdg = sample.constrain_heading or (tier == "strict")
        budget = sample.drift_budget_m
        if tightness_override == "strict":
            budget = min(budget, caps.expected_drift_margin_m)
        remapped.append(
            ConstraintSample(
                time_s=float(out_ts[local_idx]),
                frame_index=local_idx,
                position_xyz=sample.position_xyz,
                heading_rad=sample.heading_rad,
                speed_mps=sample.speed_mps,
                tightness=tier,
                drift_budget_m=budget,
                constrain_heading=constrain_hdg,
                gaze_target_xyz=sample.gaze_target_xyz,
                surface_id=sample.surface_id,
                portal_id=sample.portal_id,
                bottleneck_id=sample.bottleneck_id,
            )
        )
    return tuple(remapped)


def _build_window_request(
    episode: CrowdEpisode,
    avatar_id: str,
    window: MotionWindow,
    caps: MotionBackendCapabilities,
    *,
    seed: int,
    retake_index: int = 0,
    initial_pose: PoseSnapshot | None = None,
    tightness_override: TightnessTier | None = None,
) -> MotionWindowRequest:
    av = episode.avatars[avatar_id]
    out_ts, out_pos, out_hdg, out_spd = _resample_window_arrays(
        av, window, episode.timestamps_s, episode.dt_s, caps.output_fps
    )
    constraints = _remap_constraints(window, out_ts, caps, tightness_override)
    return MotionWindowRequest(
        avatar_id=avatar_id,
        window_index=window.window_index,
        retake_index=retake_index,
        seed=seed,
        t_start_s=float(out_ts[0]),
        t_end_s=float(out_ts[-1]),
        output_fps=caps.output_fps,
        timestamps_s=out_ts,
        root_positions_xyz=out_pos,
        root_headings_rad=out_hdg,
        root_speeds_mps=out_spd,
        acts=window.acts,
        constraints=constraints,
        body_radius_m=av.body_radius_m,
        height_m=av.height_m,
        role=av.role,
        entry_seam=window.entry_seam,
        exit_seam=window.exit_seam,
        initial_pose=initial_pose,
        tightness_override=tightness_override,
        episode_fingerprint=episode.fingerprint,
        scene_fingerprint=episode.scene_fingerprint,
    )


def prepare_motion_window(
    episode: CrowdEpisode,
    avatar_id: str,
    window_index: int,
    capabilities: MotionBackendCapabilities,
    *,
    seed: int | None = None,
    initial_pose: PoseSnapshot | None = None,
    retake_index: int = 0,
    tightness_override: TightnessTier | None = None,
) -> MotionWindowRequest:
    """Prepare the neutral request on the backend's output clock, without generation.

    An explicit seed is the final window seed. By default it is derived from
    the episode, avatar, window and retake. For pose-seeded continuation the
    effective runtime request also includes the preceding window's tail pose.
    """
    windows = episode.avatars[avatar_id].windows
    if isinstance(window_index, bool) or not isinstance(window_index, int):
        raise ValueError("window_index must be an integer")
    if not 0 <= window_index < len(windows):
        raise IndexError(f"Window {window_index} outside avatar {avatar_id!r}'s {len(windows)} windows")
    if not isinstance(capabilities, MotionBackendCapabilities):
        raise TypeError("capabilities must be MotionBackendCapabilities")
    if seed is None:
        seed = derive_window_seed(episode.seed, avatar_id, window_index, retake_index)
    return _build_window_request(
        episode, avatar_id, windows[window_index], capabilities,
        seed=seed, initial_pose=initial_pose, retake_index=retake_index,
        tightness_override=tightness_override,
    )


def _validate_generated_window(request: MotionWindowRequest, track: SkeletonTrack) -> SkeletonTrack:
    if not isinstance(track, SkeletonTrack):
        raise ValueError(
            f"Generator returned {type(track).__name__} instead of SkeletonTrack "
            f"for avatar {request.avatar_id!r} window {request.window_index}"
        )
    if track.avatar_id != request.avatar_id:
        raise ValueError(
            f"Generator returned avatar_id {track.avatar_id!r}, expected {request.avatar_id!r}"
        )
    if track.num_frames != request.num_frames:
        raise ValueError(
            f"Generator returned {track.num_frames} frames for avatar {request.avatar_id!r} "
            f"window {request.window_index}, expected {request.num_frames}"
        )
    if abs(track.fps - request.output_fps) > 1e-3:
        raise ValueError(
            f"Generator returned fps={track.fps}, expected {request.output_fps} "
            f"for avatar {request.avatar_id!r} window {request.window_index}"
        )
    max_dt_err = float(np.max(np.abs(track.timestamps_s - request.timestamps_s)))
    if max_dt_err > (0.5 / request.output_fps + 1e-6):
        raise ValueError(
            f"Generator timestamps deviate by {max_dt_err:.4f}s from request clock "
            f"for avatar {request.avatar_id!r} window {request.window_index}"
        )
    return track


def _extract_tail_pose(track: SkeletonTrack) -> PoseSnapshot:
    tail_state = track.backend_metadata.get("tail_backend_state")
    if isinstance(tail_state, Mapping):
        return track.pose_snapshot(-1, backend_state=tail_state)
    return track.pose_snapshot(-1)


def _assemble_avatar_provenance(
    *,
    avatar_id: str,
    windows: tuple[MotionWindow, ...],
    requests: list[MotionWindowRequest],
    window_tracks: list[SkeletonTrack],
    seam_root_gaps: tuple[float | None, ...],
    seam_joint_gaps: tuple[float | None, ...],
    seam_warnings: tuple[tuple[str, ...], ...],
    caps: MotionBackendCapabilities,
) -> tuple[WindowProvenance, ...]:
    out: list[WindowProvenance] = []
    for idx, (win, req, wtrack) in enumerate(zip(windows, requests, window_tracks)):
        out.append(
            WindowProvenance(
                avatar_id=avatar_id,
                window_index=win.window_index,
                retake_index=req.retake_index,
                seed=req.seed,
                t_start_s=float(wtrack.timestamps_s[0]),
                t_end_s=float(wtrack.timestamps_s[-1]),
                num_frames=wtrack.num_frames,
                backend_name=caps.backend_name,
                continuation_mode=caps.continuation_mode,
                tightness_override=req.tightness_override,
                seam_in_kind=win.entry_seam.kind if win.entry_seam is not None else None,
                seam_overlap_s=win.entry_seam.overlap_s if win.entry_seam is not None else 0.0,
                seam_root_gap_m=seam_root_gaps[idx],
                seam_max_joint_gap_m=seam_joint_gaps[idx],
                warnings=seam_warnings[idx],
                artifact_refs=wtrack.artifact_refs,
            )
        )
    return tuple(out)


def _slice_stitched_track_for_window(
    stitched: SkeletonTrack,
    window: MotionWindow,
    output_fps: float,
) -> SkeletonTrack:
    tol = 0.55 / output_fps
    mask = (stitched.timestamps_s >= window.t_start_s - tol) & (
        stitched.timestamps_s <= window.t_end_s + tol
    )
    indices = np.where(mask)[0]
    if indices.size == 0:
        raise ValueError(
            f"Cannot recover window {window.window_index} slice for avatar {stitched.avatar_id!r}"
        )
    i0, i1 = int(indices[0]), int(indices[-1]) + 1
    local_rot = (
        stitched.local_joint_rotations[i0:i1] if stitched.local_joint_rotations is not None else None
    )
    return SkeletonTrack(
        avatar_id=stitched.avatar_id,
        fps=stitched.fps,
        timestamps_s=stitched.timestamps_s[i0:i1],
        joint_names=stitched.joint_names,
        parent_indices=stitched.parent_indices,
        semantics=stitched.semantics,
        joint_world_positions_xyz=stitched.joint_world_positions_xyz[i0:i1],
        root_positions_xyz=stitched.root_positions_xyz[i0:i1],
        root_headings_rad=stitched.root_headings_rad[i0:i1],
        local_joint_rotations=local_rot,
        rotation_format=stitched.rotation_format,
        rest_offsets_xyz=stitched.rest_offsets_xyz,
        artifact_refs=stitched.artifact_refs,
        backend_metadata=stitched.backend_metadata,
    )


def _execution_settings(
    episode: CrowdEpisode, generator: MotionGenerator, seed: int | None, max_workers: int | None
) -> tuple[MotionBackendCapabilities, int, int]:
    if not isinstance(generator, MotionGenerator):
        raise TypeError("generator must implement the MotionGenerator protocol")
    caps = generator.capabilities()
    if not isinstance(caps, MotionBackendCapabilities):
        raise TypeError("generator.capabilities() must return MotionBackendCapabilities")

    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")
    base_seed = int(episode.seed if seed is None else seed)

    if max_workers is not None:
        if isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1:
            raise ValueError(f"max_workers must be an integer >= 1, got {max_workers!r}")
        effective_workers = min(int(max_workers), caps.max_concurrency)
    else:
        effective_workers = caps.max_concurrency

    return caps, base_seed, effective_workers


def _selector(generator: MotionGenerator, explicit: StitchSelector | None) -> StitchSelector | None:
    selected = explicit if explicit is not None else getattr(generator, "stitch_selector", None)
    if selected is not None and not callable(selected):
        raise TypeError("stitch_selector must be callable")
    return selected


def iter_avatar_motion(
    episode: CrowdEpisode,
    generator: MotionGenerator,
    *,
    avatar_ids: Iterable[str] | None = None,
    seed: int | None = None,
    max_workers: int | None = None,
    stitch_selector: StitchSelector | None = None,
) -> Iterator[AnimatedCrowd]:
    """Yield single-avatar results bound to the original episode, retaining bounded work.

    Overlap-blend windows use the worker pool within one active avatar.
    Independent pose-seeded chains can run concurrently across avatars and
    yield in completion order. Consumers identify each result by avatar ID.
    """
    caps, base_seed, workers = _execution_settings(episode, generator, seed, max_workers)
    selector = _selector(generator, stitch_selector)
    ids = episode.avatar_ids if avatar_ids is None else tuple(avatar_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Selected avatar IDs must be unique")
    for aid in ids:
        if aid not in episode.avatars:
            raise KeyError(f"Unknown avatar ID {aid!r}")

    if caps.continuation_mode == "overlap_blend" or workers == 1 or len(ids) <= 1:
        for aid in ids:
            yield _synthesize_selection(episode, generator, (aid,), caps, base_seed, workers, selector)
        return

    # Keep at most one active actor per worker, even if the consumer pauses.
    remaining = iter(ids)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        def submit(aid: str):
            return pool.submit(_synthesize_selection, episode, generator, (aid,), caps, base_seed, 1, selector)

        pending = {submit(next(remaining)) for _ in range(min(workers, len(ids)))}
        try:
            while pending:
                finished = next(as_completed(pending))
                pending.remove(finished)
                yield finished.result()
                del finished
                next_id = next(remaining, None)
                if next_id is not None:
                    pending.add(submit(next_id))
        finally:
            for future in pending:
                future.cancel()


def synthesize_crowd_motion(
    episode: CrowdEpisode,
    generator: MotionGenerator,
    *,
    seed: int | None = None,
    max_workers: int | None = None,
    stitch_selector: StitchSelector | None = None,
) -> AnimatedCrowd:
    """Synthesize articulated 3D skeletons for all avatars in a Stage 2 CrowdEpisode."""
    caps, base_seed, workers = _execution_settings(episode, generator, seed, max_workers)
    selector = _selector(generator, stitch_selector)
    return _synthesize_selection(episode, generator, episode.avatar_ids, caps, base_seed, workers, selector)


def _synthesize_selection(
    episode: CrowdEpisode,
    generator: MotionGenerator,
    ordered_ids: Sequence[str],
    caps: MotionBackendCapabilities,
    base_seed: int,
    effective_workers: int,
    stitch_selector: StitchSelector | None,
) -> AnimatedCrowd:
    requests_by_avatar: dict[str, list[MotionWindowRequest]] = {}
    window_tracks_by_avatar: dict[str, list[SkeletonTrack]] = {}

    if caps.continuation_mode == "seed_keyframe":
        # Windows within each avatar run sequentially (passing tail PoseSnapshot);
        # distinct avatars execute concurrently up to effective_workers.
        def _run_avatar_sequential(aid: str) -> tuple[str, list[MotionWindowRequest], list[SkeletonTrack]]:
            av = episode.avatars[aid]
            reqs: list[MotionWindowRequest] = []
            tracks: list[SkeletonTrack] = []
            prev_pose: PoseSnapshot | None = None
            for win in av.windows:
                win_seed = derive_window_seed(base_seed, aid, win.window_index, 0)
                req = _build_window_request(
                    episode,
                    aid,
                    win,
                    caps,
                    seed=win_seed,
                    retake_index=0,
                    initial_pose=prev_pose,
                )
                wtrack = _validate_generated_window(req, generator.generate_window(req))
                reqs.append(req)
                tracks.append(wtrack)
                prev_pose = _extract_tail_pose(wtrack)
            return aid, reqs, tracks

        if effective_workers == 1 or len(ordered_ids) <= 1:
            results = [_run_avatar_sequential(aid) for aid in ordered_ids]
        else:
            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                results = list(pool.map(_run_avatar_sequential, ordered_ids))
        for aid, reqs, tracks in results:
            requests_by_avatar[aid] = reqs
            window_tracks_by_avatar[aid] = tracks
    else:
        # All (avatar, window) jobs are independent and may run concurrently.
        flat_requests: list[MotionWindowRequest] = []
        for aid in ordered_ids:
            av = episode.avatars[aid]
            av_reqs: list[MotionWindowRequest] = []
            for win in av.windows:
                win_seed = derive_window_seed(base_seed, aid, win.window_index, 0)
                req = _build_window_request(
                    episode,
                    aid,
                    win,
                    caps,
                    seed=win_seed,
                    retake_index=0,
                    initial_pose=None,
                )
                av_reqs.append(req)
                flat_requests.append(req)
            requests_by_avatar[aid] = av_reqs

        if caps.supports_batch and isinstance(generator, BatchMotionGenerator) and flat_requests:
            if effective_workers == 1 or len(flat_requests) == 1:
                raw_batch = list(generator.generate_batch(flat_requests))
                if len(raw_batch) != len(flat_requests):
                    raise ValueError(
                        f"generate_batch returned {len(raw_batch)} tracks for {len(flat_requests)} requests"
                    )
                flat_tracks = [
                    _validate_generated_window(r, t) for r, t in zip(flat_requests, raw_batch)
                ]
            else:
                chunk_size = max(1, math.ceil(len(flat_requests) / effective_workers))
                chunks = [
                    flat_requests[i : i + chunk_size]
                    for i in range(0, len(flat_requests), chunk_size)
                ]

                def _run_batch_chunk(chunk: list[MotionWindowRequest]) -> list[SkeletonTrack]:
                    out = list(generator.generate_batch(chunk))
                    if len(out) != len(chunk):
                        raise ValueError(
                            f"generate_batch returned {len(out)} tracks for {len(chunk)} requests"
                        )
                    return [_validate_generated_window(r, t) for r, t in zip(chunk, out)]

                with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                    chunk_results = list(pool.map(_run_batch_chunk, chunks))
                flat_tracks = [t for group in chunk_results for t in group]
        elif effective_workers == 1 or len(flat_requests) <= 1:
            flat_tracks = [
                _validate_generated_window(req, generator.generate_window(req))
                for req in flat_requests
            ]
        else:
            def _run_one(req: MotionWindowRequest) -> SkeletonTrack:
                return _validate_generated_window(req, generator.generate_window(req))

            with ThreadPoolExecutor(max_workers=effective_workers) as pool:
                flat_tracks = list(pool.map(_run_one, flat_requests))

        # Reassemble into canonical sorted (avatar_id, window_index) order.
        cursor = 0
        for aid in ordered_ids:
            count = len(requests_by_avatar[aid])
            window_tracks_by_avatar[aid] = flat_tracks[cursor : cursor + count]
            cursor += count

    stitched_tracks: dict[str, SkeletonTrack] = {}
    provenance_by_avatar: dict[str, tuple[WindowProvenance, ...]] = {}
    cached_window_tracks: dict[str, tuple[SkeletonTrack, ...]] = {}

    for aid in ordered_ids:
        wtracks = window_tracks_by_avatar[aid]
        stitch_res = stitch_window_tracks(
            wtracks, continuation_mode=caps.continuation_mode, stitch_selector=stitch_selector,
        )
        stitched_tracks[aid] = stitch_res.track
        cached_window_tracks[aid] = tuple(wtracks)
        provenance_by_avatar[aid] = _assemble_avatar_provenance(
            avatar_id=aid,
            windows=episode.avatars[aid].windows,
            requests=requests_by_avatar[aid],
            window_tracks=wtracks,
            seam_root_gaps=stitch_res.seam_root_gaps_m,
            seam_joint_gaps=stitch_res.seam_max_joint_gaps_m,
            seam_warnings=stitch_res.seam_warnings,
            caps=caps,
        )

    return AnimatedCrowd(
        episode_fingerprint=episode.fingerprint,
        scene_fingerprint=episode.scene_fingerprint,
        trace_fingerprint=episode.trace_fingerprint,
        seed=base_seed,
        output_fps=caps.output_fps,
        capabilities=caps,
        tracks=stitched_tracks,
        provenance=provenance_by_avatar,
        window_tracks=cached_window_tracks,
    )


def _retake_originals(
    crowd: AnimatedCrowd,
    episode: CrowdEpisode,
    generator: MotionGenerator,
    avatar_id: str,
    caps: MotionBackendCapabilities,
) -> list[SkeletonTrack]:
    """Preflight originals before requesting any replacement, including seeded successors."""
    if crowd.episode_fingerprint != episode.fingerprint:
        raise ValueError("Retake requires the original episode")
    supplier = getattr(generator, "original_window_tracks", None)
    tracks = list(
        supplier(crowd, episode, avatar_id)
        if supplier is not None else crowd.window_tracks.get(avatar_id, ())
    )
    provenance = crowd.provenance[avatar_id]
    if len(tracks) != len(provenance):
        raise ValueError("A selected stitch requires all original window tracks before retake")
    for index, (track, row) in enumerate(zip(tracks, provenance, strict=True)):
        request = prepare_motion_window(
            episode, avatar_id, index, caps, seed=row.seed, retake_index=row.retake_index,
            tightness_override=row.tightness_override,
            initial_pose=_extract_tail_pose(tracks[index - 1])
            if caps.continuation_mode == "seed_keyframe" and index else None,
        )
        _validate_generated_window(request, track)
        if (
            row.window_index != index or row.avatar_id != avatar_id
            or row.num_frames != track.num_frames or row.artifact_refs != track.artifact_refs
            or row.continuation_mode != caps.continuation_mode
            or not np.allclose(request.timestamps_s, track.timestamps_s, atol=1e-7, rtol=0)
        ):
            raise ValueError(f"Original window {index} does not match the recorded provenance")
    return tracks


def synthesize_window_retake(
    crowd: AnimatedCrowd,
    episode: CrowdEpisode,
    generator: MotionGenerator,
    *,
    avatar_id: str,
    window_index: int,
    retake_seed: int | None = None,
    tightness_override: TightnessTier | None = None,
    stitch_selector: StitchSelector | None = None,
    _last_attempt: Mapping[tuple[str, int], int] | None = None,
) -> AnimatedCrowd:
    """Regenerate only the targeted avatar/window (and dependent trailing windows under seed_keyframe)."""
    if not isinstance(crowd, AnimatedCrowd):
        raise TypeError("crowd must be an AnimatedCrowd instance")
    if not isinstance(generator, MotionGenerator):
        raise TypeError("generator must implement the MotionGenerator protocol")
    if avatar_id not in crowd.tracks or avatar_id not in episode.avatars:
        raise KeyError(f"Unknown avatar_id {avatar_id!r}")
    av_ep = episode.avatars[avatar_id]
    if isinstance(window_index, bool) or not isinstance(window_index, int):
        raise ValueError(f"window_index must be an int, got {window_index!r}")
    if window_index < 0 or window_index >= len(av_ep.windows):
        raise IndexError(
            f"window_index {window_index} out of range for avatar {avatar_id!r} "
            f"with {len(av_ep.windows)} window(s)"
        )
    if tightness_override is not None and tightness_override not in VALID_TIGHTNESS_TIERS:
        raise ValueError(
            f"Unsupported tightness_override {tightness_override!r}; "
            f"expected one of {sorted(VALID_TIGHTNESS_TIERS)}"
        )
    if retake_seed is not None and (isinstance(retake_seed, bool) or not isinstance(retake_seed, int)):
        raise ValueError(f"retake_seed must be an int or None, got {retake_seed!r}")

    caps = generator.capabilities()
    windows = av_ep.windows

    prev_prov_list = list(crowd.provenance[avatar_id])
    if len(prev_prov_list) != len(windows):
        raise ValueError(
            f"Provenance window count ({len(prev_prov_list)}) mismatches episode windows ({len(windows)})"
        )

    selector = _selector(generator, stitch_selector)
    if selector is not None:
        av_window_tracks = _retake_originals(crowd, episode, generator, avatar_id, caps)
    elif "stitch_decisions" in crowd.tracks[avatar_id].backend_metadata:
        raise ValueError("Retaking a selected stitch requires a stitch_selector")
    elif avatar_id in crowd.window_tracks and len(crowd.window_tracks[avatar_id]) == len(windows):
        av_window_tracks = list(crowd.window_tracks[avatar_id])
    else:
        # Historical unselected recordings allow reconstruction from a stitched track.
        av_window_tracks = [
            _slice_stitched_track_for_window(crowd.tracks[avatar_id], w, crowd.output_fps)
            for w in windows
        ]

    # Rejected attempts consume seeds but never change the identity of the
    # original supplied above. Only replacements advance to the next attempt.
    attempts = _last_attempt or {}
    updated_meta: dict[int, tuple[int, int, TightnessTier | None]] = {
        p.window_index: (p.retake_index, p.seed, p.tightness_override) for p in prev_prov_list
    }

    if caps.continuation_mode == "seed_keyframe":
        # Regenerate window_index and cascade sequentially to trailing windows of avatar_id only.
        prev_pose = _extract_tail_pose(av_window_tracks[window_index - 1]) if window_index > 0 else None
        for idx in range(window_index, len(windows)):
            win = windows[idx]
            old_retake, _old_seed, old_override = updated_meta[win.window_index]
            new_retake = attempts.get((avatar_id, win.window_index), old_retake) + 1
            eff_override = tightness_override if idx == window_index else old_override
            if idx == window_index and retake_seed is not None:
                win_seed = int(retake_seed)
            else:
                win_seed = derive_window_seed(crowd.seed, avatar_id, win.window_index, new_retake)
            req = _build_window_request(
                episode,
                avatar_id,
                win,
                caps,
                seed=win_seed,
                retake_index=new_retake,
                initial_pose=prev_pose,
                tightness_override=eff_override,
            )
            wtrack = _validate_generated_window(req, generator.generate_window(req))
            av_window_tracks[idx] = wtrack
            updated_meta[win.window_index] = (new_retake, win_seed, eff_override)
            prev_pose = _extract_tail_pose(wtrack)
    else:
        win = windows[window_index]
        old_retake, _old_seed, _old_override = updated_meta[win.window_index]
        new_retake = attempts.get((avatar_id, win.window_index), old_retake) + 1
        win_seed = (
            int(retake_seed)
            if retake_seed is not None
            else derive_window_seed(crowd.seed, avatar_id, win.window_index, new_retake)
        )
        req = _build_window_request(
            episode,
            avatar_id,
            win,
            caps,
            seed=win_seed,
            retake_index=new_retake,
            initial_pose=None,
            tightness_override=tightness_override,
        )
        wtrack = _validate_generated_window(req, generator.generate_window(req))
        av_window_tracks[window_index] = wtrack
        updated_meta[win.window_index] = (new_retake, win_seed, tightness_override)

    stitch_res = stitch_window_tracks(
        av_window_tracks, continuation_mode=caps.continuation_mode, stitch_selector=selector,
    )

    new_av_prov: list[WindowProvenance] = []
    for idx, (win, wtrack) in enumerate(zip(windows, av_window_tracks)):
        r_idx, w_seed, w_override = updated_meta[win.window_index]
        new_av_prov.append(
            WindowProvenance(
                avatar_id=avatar_id,
                window_index=win.window_index,
                retake_index=r_idx,
                seed=w_seed,
                t_start_s=float(wtrack.timestamps_s[0]),
                t_end_s=float(wtrack.timestamps_s[-1]),
                num_frames=wtrack.num_frames,
                backend_name=caps.backend_name,
                continuation_mode=caps.continuation_mode,
                tightness_override=w_override,
                seam_in_kind=win.entry_seam.kind if win.entry_seam is not None else None,
                seam_overlap_s=win.entry_seam.overlap_s if win.entry_seam is not None else 0.0,
                seam_root_gap_m=stitch_res.seam_root_gaps_m[idx],
                seam_max_joint_gap_m=stitch_res.seam_max_joint_gaps_m[idx],
                warnings=stitch_res.seam_warnings[idx],
                artifact_refs=wtrack.artifact_refs,
            )
        )

    new_tracks = dict(crowd.tracks)
    new_tracks[avatar_id] = stitch_res.track

    new_prov = dict(crowd.provenance)
    new_prov[avatar_id] = tuple(new_av_prov)

    new_win_tracks = dict(crowd.window_tracks)
    new_win_tracks[avatar_id] = tuple(av_window_tracks)

    return AnimatedCrowd(
        episode_fingerprint=crowd.episode_fingerprint,
        scene_fingerprint=crowd.scene_fingerprint,
        trace_fingerprint=crowd.trace_fingerprint,
        seed=crowd.seed,
        output_fps=crowd.output_fps,
        capabilities=crowd.capabilities,
        tracks=new_tracks,
        provenance=new_prov,
        window_tracks=new_win_tracks,
    )
