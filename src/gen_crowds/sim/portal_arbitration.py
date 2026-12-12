"""Portal and bottleneck right-of-way arbitration interface and implementations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from typing import Protocol, runtime_checkable

from gen_crowds.scene import Bottleneck, NavScene, Portal

from .observation import Observation
from .types import MindDecision


@runtime_checkable
class PortalArbiter(Protocol):
    """Hook for resolving multi-agent priority and yielding at narrow portals."""

    def arbitrate(
        self,
        observations: Mapping[str, Observation],
        decisions: Mapping[str, MindDecision],
    ) -> Mapping[str, MindDecision]: ...


class PassthroughPortalArbiter:
    """Baseline stub arbiter that returns mind decisions unchanged."""

    def arbitrate(
        self,
        observations: Mapping[str, Observation],
        decisions: Mapping[str, MindDecision],
    ) -> Mapping[str, MindDecision]:
        del observations
        return dict(decisions)


def _point_segment_dist_2d(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx = bx - ax
    dy = by - ay
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len_sq))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy)


@dataclass
class _HolderRecord:
    avatar_id: str
    entry_side: int
    granted_at_s: float


@dataclass
class _PassageState:
    passage_id: str
    is_portal: bool
    lane_capacity: int
    holders: dict[str, _HolderRecord] = field(default_factory=dict)
    wait_since_s: dict[str, float] = field(default_factory=dict)
    last_released_avatar: str | None = None
    last_released_side: int | None = None
    consecutive_same_side: int = 0
    cooldown_until_s: dict[str, float] = field(default_factory=dict)
    last_waiting_count: int = 0


class DeterministicPortalArbiter:
    """Deterministic right-of-way arbiter over NavScene Portals and same-surface Bottlenecks.

    - Enforces direction-exclusive single-avatar passage for ``lane_capacity == 1``.
    - Enforces bidirectional concurrency caps (``<= lane_capacity``) for ``lane_capacity >= 2``.
    - Supports sequential same-side companion follow-through behind a paired leader.
    - Prevents indefinite starvation across opposing sides and surfaces watchdog timeouts.
    """

    def __init__(
        self,
        scene: NavScene,
        *,
        approach_radius_m: float = 2.2,
        exit_clear_margin_m: float = 0.65,
        reservation_timeout_s: float = 8.0,
        max_consecutive_same_side: int = 2,
        stagger_spacing_m: float = 0.85,
    ) -> None:
        if not isinstance(scene, NavScene):
            raise TypeError("DeterministicPortalArbiter requires a compiled NavScene")
        self._scene = scene
        self._fixed_states = {}
        self._approach_radius_m = float(approach_radius_m)
        self._exit_clear_margin_m = float(exit_clear_margin_m)
        self._reservation_timeout_s = float(reservation_timeout_s)
        self._max_consecutive_same_side = max(1, int(max_consecutive_same_side))
        self._stagger_spacing_m = float(stagger_spacing_m)

        self._portal_states: dict[str, _PassageState] = {
            pid: _PassageState(passage_id=pid, is_portal=True, lane_capacity=p.lane_capacity)
            for pid, p in scene.portals.items()
            if p.allowed and p.lane_capacity >= 1
        }
        self._bottleneck_states: dict[str, _PassageState] = {
            bid: _PassageState(passage_id=bid, is_portal=False, lane_capacity=b.lane_capacity)
            for bid, b in scene.bottlenecks.items()
            if b.allowed and b.lane_capacity >= 1
        }

        self._route_portals: dict[str, tuple[str, ...]] = {}
        self._route_bottlenecks: dict[str, tuple[str, ...]] = {}
        self._has_route_context: bool = False
        self._companion_leaders: dict[str, str] = {}
        self._watchdog_warnings: list[str] = []
        self._watchdog_warn_keys: set[tuple[str, str, int]] = set()

    @property
    def watchdog_warnings(self) -> tuple[str, ...]:
        """Return any safety watchdog timeout warnings recorded during arbitration."""
        return tuple(self._watchdog_warnings)

    def set_route_context(
        self,
        route_portals: Mapping[str, tuple[str, ...]],
        route_bottlenecks: Mapping[str, tuple[str, ...]],
        companion_leaders: Mapping[str, str] | None = None,
    ) -> None:
        """Supply planned per-avatar portal/bottleneck IDs and leader links before arbitrate()."""
        self._route_portals = {aid: tuple(v) for aid, v in route_portals.items()}
        self._route_bottlenecks = {aid: tuple(v) for aid, v in route_bottlenecks.items()}
        self._has_route_context = True
        if companion_leaders is not None:
            self._companion_leaders = dict(companion_leaders)

    def set_fixed_occupancy(self, states):
        """Supply current recorded occupants without creating live reservations."""
        self._fixed_states = dict(states)

    def _fixed_count(self, state):
        if state.is_portal:
            return sum(s.active_portal_id == state.passage_id for s in self._fixed_states.values())
        bn = self._scene.bottlenecks[state.passage_id]
        return sum(s.surface_id == bn.surface_id and self._bottleneck_signed_dist(bn, tuple(s.position))[1] <= self._exit_clear_margin_m
                   for s in self._fixed_states.values())

    def get_passage_counts(
        self,
    ) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
        """Return (portal_counts, bottleneck_counts) mapping id -> (active_count, waiting_count)."""
        p_out = {
            pid: (len(st.holders) + self._fixed_count(st), st.last_waiting_count)
            for pid, st in self._portal_states.items()
        }
        b_out = {
            bid: (len(st.holders) + self._fixed_count(st), st.last_waiting_count)
            for bid, st in self._bottleneck_states.items()
        }
        return p_out, b_out

    def _bottleneck_frame(
        self, bn: Bottleneck
    ) -> tuple[tuple[float, float, float], tuple[float, float]]:
        a, b = bn.cross_section_xyz
        mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]))
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        length = math.hypot(dx, dy)
        if length <= 1e-9:
            return mid, (1.0, 0.0)
        return mid, (-dy / length, dx / length)

    def _bottleneck_signed_dist(
        self, bn: Bottleneck, pt: tuple[float, float, float]
    ) -> tuple[float, float]:
        mid, nrm = self._bottleneck_frame(bn)
        a, b = bn.cross_section_xyz
        signed = (pt[0] - mid[0]) * nrm[0] + (pt[1] - mid[1]) * nrm[1]
        d_seg = _point_segment_dist_2d(pt[0], pt[1], a[0], a[1], b[0], b[1])
        return signed, d_seg

    def _bottleneck_side(self, bn: Bottleneck, pt: tuple[float, float, float]) -> int:
        signed, _ = self._bottleneck_signed_dist(bn, pt)
        return 0 if signed >= 0.0 else 1

    def _portal_side(self, portal: Portal, surface_id: str) -> int | None:
        if surface_id == portal.from_surface_id:
            return 0
        if surface_id == portal.to_surface_id:
            return 1
        return None

    def _validate_staging_point(
        self,
        cand_xy: tuple[float, float],
        surface_id: str,
        z_hint: float,
        *,
        min_clearance: float = 0.20,
    ) -> tuple[float, float, float] | None:
        loc = self._scene.locate_surface((cand_xy[0], cand_xy[1], z_hint), preferred_surface_id=surface_id)
        if not (loc.on_surface and loc.surface_id == surface_id):
            return None
        pt = (float(cand_xy[0]), float(cand_xy[1]), float(loc.elevation_z))
        clr = self._scene.query_clearance(pt, surface_id=surface_id).signed_clearance_m
        if clr < min_clearance:
            return None
        return pt

    def _staging_point_for_bottleneck(
        self, bn: Bottleneck, obs: Observation, side: int, rank: int
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        mid, nrm = self._bottleneck_frame(bn)
        # Unit vector pointing outward from bottleneck into the avatar's side.
        out_x, out_y = (nrm[0], nrm[1]) if side == 0 else (-nrm[0], -nrm[1])
        # Right-hand offset when facing the bottleneck (-out_x, -out_y).
        right_x, right_y = (-out_y, out_x)

        base_pt: tuple[float, float, float] | None = None
        if bn.staging_points_xyz is not None:
            sp0, sp1 = bn.staging_points_xyz
            s0 = self._bottleneck_side(bn, sp0)
            s1 = self._bottleneck_side(bn, sp1)
            if s0 == side and s1 != side:
                base_pt = sp0
            elif s1 == side and s0 != side:
                base_pt = sp1
            else:
                d0 = math.hypot(sp0[0] - obs.position_xyz[0], sp0[1] - obs.position_xyz[1])
                d1 = math.hypot(sp1[0] - obs.position_xyz[0], sp1[1] - obs.position_xyz[1])
                base_pt = sp0 if d0 <= d1 else sp1

        if base_pt is None:
            for back, lat, min_clr in (
                (1.55, 0.45, 0.28),
                (1.55, -0.45, 0.28),
                (1.45, 0.30, 0.22),
                (1.25, 0.0, 0.20),
                (0.95, 0.0, 0.12),
                (0.75, 0.0, 0.02),
            ):
                cx = mid[0] + out_x * back + right_x * lat
                cy = mid[1] + out_y * back + right_y * lat
                valid = self._validate_staging_point(
                    (cx, cy), bn.surface_id, mid[2], min_clearance=min_clr
                )
                if valid is not None:
                    base_pt = valid
                    break

        if base_pt is None:
            base_pt = obs.position_xyz

        if rank <= 0:
            return base_pt, mid

        # Stagger waiting rank k >= 1 backward along the approach vector.
        chosen = base_pt
        for step in range(1, rank + 1):
            cx = base_pt[0] + out_x * (step * self._stagger_spacing_m)
            cy = base_pt[1] + out_y * (step * self._stagger_spacing_m)
            valid = self._validate_staging_point(
                (cx, cy), bn.surface_id, base_pt[2], min_clearance=0.10
            )
            if valid is not None:
                chosen = valid
            else:
                break
        return chosen, mid

    def _staging_point_for_portal(
        self, portal: Portal, obs: Observation, side: int, rank: int
    ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        entry_pt = portal.from_point_xyz if side == 0 else portal.to_point_xyz
        exit_pt = portal.to_point_xyz if side == 0 else portal.from_point_xyz
        surf_id = portal.from_surface_id if side == 0 else portal.to_surface_id

        dx = entry_pt[0] - exit_pt[0]
        dy = entry_pt[1] - exit_pt[1]
        d_len = math.hypot(dx, dy)
        if d_len > 1e-6:
            out_x, out_y = dx / d_len, dy / d_len
        else:
            vx = obs.position_xyz[0] - entry_pt[0]
            vy = obs.position_xyz[1] - entry_pt[1]
            v_len = math.hypot(vx, vy)
            out_x, out_y = (vx / v_len, vy / v_len) if v_len > 1e-6 else (-1.0, 0.0)
        right_x, right_y = (-out_y, out_x)

        base_pt: tuple[float, float, float] | None = None
        if portal.staging_points_xyz is not None:
            cand = portal.staging_points_xyz[0] if side == 0 else portal.staging_points_xyz[1]
            loc = self._scene.locate_surface(cand, preferred_surface_id=surf_id)
            if loc.on_surface and loc.surface_id == surf_id:
                base_pt = (cand[0], cand[1], float(loc.elevation_z))

        if base_pt is None:
            for back, lat, min_clr in (
                (1.30, 0.30, 0.24),
                (1.20, 0.0, 0.20),
                (0.90, 0.0, 0.10),
                (0.65, 0.0, 0.02),
            ):
                cx = entry_pt[0] + out_x * back + right_x * lat
                cy = entry_pt[1] + out_y * back + right_y * lat
                valid = self._validate_staging_point(
                    (cx, cy), surf_id, entry_pt[2], min_clearance=min_clr
                )
                if valid is not None:
                    base_pt = valid
                    break

        if base_pt is None:
            base_pt = obs.position_xyz

        if rank <= 0:
            return base_pt, entry_pt

        chosen = base_pt
        for step in range(1, rank + 1):
            cx = base_pt[0] + out_x * (step * self._stagger_spacing_m)
            cy = base_pt[1] + out_y * (step * self._stagger_spacing_m)
            valid = self._validate_staging_point(
                (cx, cy), surf_id, base_pt[2], min_clearance=0.10
            )
            if valid is not None:
                chosen = valid
            else:
                break
        return chosen, entry_pt

    def _leader_for(self, aid: str, dec: MindDecision) -> str | None:
        if aid in self._companion_leaders:
            return self._companion_leaders[aid]
        return dec.interaction_peer_id

    def _record_watchdog_warning(self, passage_id: str, aid: str, now_s: float) -> None:
        bucket = int(now_s // max(1.0, self._reservation_timeout_s))
        key = (passage_id, aid, bucket)
        if key not in self._watchdog_warn_keys:
            self._watchdog_warn_keys.add(key)
            self._watchdog_warnings.append(
                f"Passage {passage_id!r} watchdog expired for avatar {aid!r} "
                f"after {self._reservation_timeout_s:.1f}s at t={now_s:.2f}s"
            )

    def _update_passage(
        self,
        state: _PassageState,
        candidates: list[tuple[str, int, float]],
        observations: Mapping[str, Observation],
        decisions: Mapping[str, MindDecision],
        now_s: float,
    ) -> dict[str, tuple[int, int]]:
        """Update reservations for one passage and return yielding map aid -> (side, side_rank)."""
        cand_map = {aid: (side, dist) for aid, side, dist in candidates}

        # 1. Release completed, departed, or watchdog-expired holders.
        just_cleared: set[str] = set()
        for aid in list(state.holders.keys()):
            holder = state.holders[aid]
            obs = observations.get(aid)
            dec = decisions.get(aid)
            if obs is None or dec is None:
                del state.holders[aid]
                continue

            expired = (now_s - holder.granted_at_s) >= self._reservation_timeout_s
            cleared = False
            abandoned = dec.mode != "move"

            if state.is_portal:
                portal = self._scene.portals[state.passage_id]
                dest_surf = portal.to_surface_id if holder.entry_side == 0 else portal.from_surface_id
                exit_pt = portal.to_point_xyz if holder.entry_side == 0 else portal.from_point_xyz
                if obs.active_portal_id == state.passage_id:
                    abandoned = False
                    cleared = False
                elif obs.surface_id == dest_surf:
                    d_exit = math.hypot(
                        obs.position_xyz[0] - exit_pt[0], obs.position_xyz[1] - exit_pt[1]
                    )
                    if d_exit >= self._exit_clear_margin_m:
                        cleared = True
                elif aid not in cand_map:
                    abandoned = True
            else:
                bn = self._scene.bottlenecks[state.passage_id]
                signed, d_seg = self._bottleneck_signed_dist(bn, obs.position_xyz)
                cur_side = 0 if signed >= 0.0 else 1
                if cur_side != holder.entry_side and abs(signed) >= self._exit_clear_margin_m:
                    cleared = True
                elif d_seg > self._approach_radius_m + self._exit_clear_margin_m:
                    abandoned = True
                elif aid not in cand_map and cur_side == holder.entry_side:
                    abandoned = True

            if cleared or abandoned or expired:
                if expired and not cleared:
                    self._record_watchdog_warning(state.passage_id, aid, now_s)
                    state.cooldown_until_s[aid] = now_s + 1.5
                if cleared:
                    just_cleared.add(aid)
                    if state.last_released_side == holder.entry_side:
                        state.consecutive_same_side += 1
                    else:
                        state.last_released_side = holder.entry_side
                        state.consecutive_same_side = 1
                    state.last_released_avatar = aid
                del state.holders[aid]

        # Clean wait timestamps for avatars no longer approaching.
        for aid in list(state.wait_since_s.keys()):
            if aid not in cand_map or aid in state.holders or aid in just_cleared:
                del state.wait_since_s[aid]

        # Record arrival timestamp for waiting candidates.
        waiting: list[tuple[str, int, float]] = []
        for aid, side, dist in candidates:
            if aid in state.holders or aid in just_cleared:
                continue
            if now_s < state.cooldown_until_s.get(aid, -1.0):
                # Keep yielding briefly right after a watchdog expiry so others can pass.
                state.wait_since_s.setdefault(aid, now_s)
                waiting.append((aid, side, dist))
                continue
            state.wait_since_s.setdefault(aid, now_s)
            waiting.append((aid, side, dist))

        # 2. Grant open capacity slots deterministically.
        eligible_waiting = [
            (aid, side, dist)
            for aid, side, dist in waiting
            if now_s >= state.cooldown_until_s.get(aid, -1.0)
        ]
        while len(state.holders) + self._fixed_count(state) < state.lane_capacity and eligible_waiting:
            # For lane_capacity == 1, strict direction exclusivity: wait until empty.
            if state.lane_capacity == 1 and state.holders:
                break

            sides_waiting = {side for _, side, _ in eligible_waiting}
            forced_flip_side: int | None = None
            if (
                state.lane_capacity == 1
                and state.last_released_side is not None
                and state.consecutive_same_side >= self._max_consecutive_same_side
                and (1 - state.last_released_side) in sides_waiting
            ):
                forced_flip_side = 1 - state.last_released_side

            def rank_key(item: tuple[str, int, float]) -> tuple[object, ...]:
                aid, side, dist = item
                dec = decisions[aid]
                leader = self._leader_for(aid, dec)
                # Cohesive same-side companion follow-through behind just-cleared leader
                # (unless anti-starvation cap forces a direction flip).
                is_companion_followup = (
                    forced_flip_side is None
                    and leader is not None
                    and state.last_released_avatar == leader
                    and state.last_released_side == side
                )
                flip_penalty = 0 if (forced_flip_side is None or side == forced_flip_side) else 1
                companion_rank = 0 if is_companion_followup else 1
                return (
                    flip_penalty,
                    companion_rank,
                    -float(dec.priority),
                    state.wait_since_s.get(aid, now_s),
                    round(dist, 4),
                    aid,
                )

            eligible_waiting.sort(key=rank_key)
            chosen_aid, chosen_side, _ = eligible_waiting.pop(0)
            state.holders[chosen_aid] = _HolderRecord(
                avatar_id=chosen_aid,
                entry_side=chosen_side,
                granted_at_s=now_s,
            )
            state.wait_since_s.pop(chosen_aid, None)

        # 3. Remaining non-holder candidates yield on their current side, ordered by arrival.
        yielding_by_side: dict[int, list[tuple[str, float]]] = {0: [], 1: []}
        for aid, side, dist in waiting:
            if aid not in state.holders:
                yielding_by_side[side].append((aid, dist))

        yielding: dict[str, tuple[int, int]] = {}
        for side, items in yielding_by_side.items():
            items.sort(key=lambda it: (state.wait_since_s.get(it[0], now_s), round(it[1], 4), it[0]))
            for rank, (aid, _dist) in enumerate(items):
                yielding[aid] = (side, rank)

        state.last_waiting_count = len(yielding)
        return yielding

    def arbitrate(
        self,
        observations: Mapping[str, Observation],
        decisions: Mapping[str, MindDecision],
    ) -> Mapping[str, MindDecision]:
        out: dict[str, MindDecision] = dict(decisions)
        if not observations:
            return out

        now_s = next(iter(observations.values())).time_s
        yield_overrides: dict[str, tuple[float, MindDecision]] = {}

        # A. Arbitrate cross-surface Portals.
        for pid, pstate in self._portal_states.items():
            portal = self._scene.portals[pid]
            candidates: list[tuple[str, int, float]] = []
            for aid in sorted(observations.keys()):
                obs = observations[aid]
                dec = decisions.get(aid)
                if dec is None:
                    continue
                if obs.active_portal_id == pid:
                    side = pstate.holders[aid].entry_side if aid in pstate.holders else (
                        self._portal_side(portal, obs.surface_id) or 0
                    )
                    candidates.append((aid, side, 0.0))
                    continue
                if dec.mode != "move":
                    continue
                side = self._portal_side(portal, obs.surface_id)
                if side is None:
                    continue
                wants_portal = (
                    pid in self._route_portals.get(aid, ())
                    or dec.portal_id == pid
                    or (
                        not self._has_route_context
                        and dec.target_surface_id is not None
                        and dec.target_surface_id != obs.surface_id
                        and dec.target_surface_id in (portal.from_surface_id, portal.to_surface_id)
                    )
                )
                if not wants_portal:
                    continue
                entry_pt = portal.from_point_xyz if side == 0 else portal.to_point_xyz
                d_entry = math.hypot(
                    obs.position_xyz[0] - entry_pt[0], obs.position_xyz[1] - entry_pt[1]
                )
                if d_entry <= self._approach_radius_m or aid in pstate.holders:
                    candidates.append((aid, side, d_entry))

            yielding = self._update_passage(pstate, candidates, observations, decisions, now_s)
            for aid, (side, rank) in yielding.items():
                obs = observations[aid]
                dec = decisions[aid]
                stage_pt, gaze_pt = self._staging_point_for_portal(portal, obs, side, rank)
                d_stage = math.hypot(
                    stage_pt[0] - obs.position_xyz[0], stage_pt[1] - obs.position_xyz[1]
                )
                entry_pt = portal.from_point_xyz if side == 0 else portal.to_point_xyz
                d_entry = math.hypot(
                    entry_pt[0] - obs.position_xyz[0], entry_pt[1] - obs.position_xyz[1]
                )
                y_dec = MindDecision(
                    mode="yield",
                    target_xyz=stage_pt,
                    target_place_id=dec.target_place_id,
                    target_surface_id=obs.surface_id,
                    preferred_speed_mps=min(max(obs.preferred_speed_mps, 0.5), 0.95),
                    gait="walk" if d_stage > 0.35 else "stand",
                    action_tag="yield_portal",
                    goal_id=dec.goal_id,
                    gaze_target_xyz=gaze_pt,
                    interaction_peer_id=dec.interaction_peer_id,
                    portal_id=pid,
                    bottleneck_id=None,
                    priority=dec.priority,
                )
                prev = yield_overrides.get(aid)
                if prev is None or d_entry < prev[0]:
                    yield_overrides[aid] = (d_entry, y_dec)

        # B. Arbitrate same-surface Bottlenecks.
        for bid, bstate in self._bottleneck_states.items():
            bn = self._scene.bottlenecks[bid]
            candidates = []
            for aid in sorted(observations.keys()):
                obs = observations[aid]
                dec = decisions.get(aid)
                if dec is None or dec.mode != "move":
                    continue
                if obs.surface_id != bn.surface_id:
                    continue
                signed_pos, d_seg = self._bottleneck_signed_dist(bn, obs.position_xyz)
                cur_side = 0 if signed_pos >= 0.0 else 1

                if aid in bstate.holders:
                    candidates.append((aid, bstate.holders[aid].entry_side, d_seg))
                    continue

                if d_seg > self._approach_radius_m:
                    continue

                in_route = bid in self._route_bottlenecks.get(aid, ())
                crosses_direct = False
                if dec.target_xyz is not None:
                    signed_tgt, _ = self._bottleneck_signed_dist(bn, dec.target_xyz)
                    if signed_pos * signed_tgt < -1e-4:
                        crosses_direct = True
                if not in_route and (self._has_route_context or not crosses_direct):
                    continue
                # If target is already on the far side of an avatar that has crossed, don't re-enter.
                if in_route and dec.target_xyz is not None:
                    signed_tgt, _ = self._bottleneck_signed_dist(bn, dec.target_xyz)
                    if (
                        signed_pos * signed_tgt > 0.0
                        and abs(signed_pos) >= self._exit_clear_margin_m
                        and abs(signed_tgt) >= abs(signed_pos)
                    ):
                        continue

                candidates.append((aid, cur_side, d_seg))

            yielding = self._update_passage(bstate, candidates, observations, decisions, now_s)
            for aid, (side, rank) in yielding.items():
                obs = observations[aid]
                dec = decisions[aid]
                stage_pt, gaze_pt = self._staging_point_for_bottleneck(bn, obs, side, rank)
                d_stage = math.hypot(
                    stage_pt[0] - obs.position_xyz[0], stage_pt[1] - obs.position_xyz[1]
                )
                _, d_seg = self._bottleneck_signed_dist(bn, obs.position_xyz)
                y_dec = MindDecision(
                    mode="yield",
                    target_xyz=stage_pt,
                    target_place_id=dec.target_place_id,
                    target_surface_id=obs.surface_id,
                    preferred_speed_mps=min(max(obs.preferred_speed_mps, 0.5), 0.95),
                    gait="walk" if d_stage > 0.35 else "stand",
                    action_tag="yield_bottleneck",
                    goal_id=dec.goal_id,
                    gaze_target_xyz=gaze_pt,
                    interaction_peer_id=dec.interaction_peer_id,
                    portal_id=None,
                    bottleneck_id=bid,
                    priority=dec.priority,
                )
                prev = yield_overrides.get(aid)
                if prev is None or d_seg < prev[0]:
                    yield_overrides[aid] = (d_seg, y_dec)

        for aid, (_dist, y_dec) in yield_overrides.items():
            out[aid] = y_dec
        return out
