"""Deterministic semantic Place slot allocation and FIFO queue management."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math

from gen_crowds import _core
from gen_crowds.scene import NavScene, Place

from .types import MindDecision


@dataclass
class _PlaceRuntime:
    place: Place
    slot_positions: tuple[tuple[float, float, float], ...]
    # slot_index -> avatar_id
    slot_holders: dict[int, str] = field(default_factory=dict)
    # FIFO ordered list of waiting avatar_ids
    queue: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PlaceAssignment:
    """Resolved per-avatar assignment view for one semantic Place."""

    slot_holder_count: int
    queue_count: int
    assigned_slot_xyz: tuple[float, float, float] | None
    assigned_queue_rank: int | None
    assigned_queue_xyz: tuple[float, float, float] | None


class PlaceSlotAllocator:
    """Deterministically allocates non-overlapping walkable slots and FIFO queues for NavScene Places."""

    def __init__(
        self,
        scene: NavScene,
        *,
        queue_spacing_m: float = 0.90,
        claim_radius_extra_m: float = 2.5,
    ) -> None:
        self._scene = scene
        self._queue_spacing_m = float(queue_spacing_m)
        self._claim_radius_extra_m = float(claim_radius_extra_m)
        self._places: dict[str, _PlaceRuntime] = {
            pid: _PlaceRuntime(place=pl, slot_positions=self._compute_standing_slots(pl))
            for pid, pl in scene.places.items()
        }

    def _validate_on_surface(
        self,
        cand_xy: tuple[float, float],
        surface_id: str,
        z_hint: float,
        *,
        min_clearance: float = 0.14,
    ) -> tuple[float, float, float] | None:
        loc = self._scene.locate_surface(
            (cand_xy[0], cand_xy[1], z_hint), preferred_surface_id=surface_id
        )
        if not (loc.on_surface and loc.surface_id == surface_id):
            return None
        pt = (float(cand_xy[0]), float(cand_xy[1]), float(loc.elevation_z))
        clr = self._scene.query_clearance(pt, surface_id=surface_id).signed_clearance_m
        if clr < min_clearance:
            return None
        return pt

    def _compute_standing_slots(self, place: Place) -> tuple[tuple[float, float, float], ...]:
        cap = max(1, int(place.capacity))
        if cap == 1:
            return (place.position_xyz,)

        px, py, pz = place.position_xyz
        if place.gaze_target_xyz is not None:
            gx, gy, _ = place.gaze_target_xyz
            bearing = math.atan2(gy - py, gx - px)
            base_angle = bearing + (math.pi / 2.0)
        else:
            base_angle = 0.0

        max_r = max(0.0, min(place.radius_m * 0.85, place.radius_m - 0.10))
        desired_r = min(max(0.38, 0.65 * place.radius_m), max_r) if max_r > 0.15 else max_r
        slots: list[tuple[float, float, float]] = []
        for k in range(cap):
            ang = base_angle + (2.0 * math.pi * k) / cap
            chosen: tuple[float, float, float] | None = None
            for scale, min_clr in ((1.0, 0.18), (0.7, 0.12), (0.4, 0.05)):
                r = desired_r * scale
                cand_xy = (px + math.cos(ang) * r, py + math.sin(ang) * r)
                valid = self._validate_on_surface(
                    cand_xy, place.surface_id, pz, min_clearance=min_clr
                )
                if valid is not None:
                    chosen = valid
                    break
            slots.append(chosen if chosen is not None else place.position_xyz)
        return tuple(slots)

    def _queue_position(
        self,
        place: Place,
        rank: int,
        approach_pos: tuple[float, float, float] | None = None,
    ) -> tuple[float, float, float]:
        px, py, pz = place.position_xyz
        if place.queue_anchor_xyz is not None:
            anchor = place.queue_anchor_xyz
            if place.queue_direction_xy is not None:
                dx, dy = place.queue_direction_xy
            else:
                vx = anchor[0] - px
                vy = anchor[1] - py
                vlen = math.hypot(vx, vy)
                dx, dy = (vx / vlen, vy / vlen) if vlen > 1e-6 else (1.0, 0.0)
            chosen = anchor
            for step in range(1, rank + 1):
                dist = step * self._queue_spacing_m
                step_pt: tuple[float, float, float] | None = None
                for angle_off in (0.0, 0.45, -0.45, 0.9, -0.9):
                    ca, sa = math.cos(angle_off), math.sin(angle_off)
                    rx = dx * ca - dy * sa
                    ry = dx * sa + dy * ca
                    cand = (anchor[0] + rx * dist, anchor[1] + ry * dist)
                    valid = self._validate_on_surface(
                        cand, place.surface_id, anchor[2], min_clearance=0.12
                    )
                    if valid is not None:
                        step_pt = valid
                        break
                if step_pt is not None:
                    chosen = step_pt
                else:
                    break
            return chosen

        # Perimeter fallback when no explicit queue_anchor_xyz is authored.
        if place.gaze_target_xyz is not None:
            vx = px - place.gaze_target_xyz[0]
            vy = py - place.gaze_target_xyz[1]
            vlen = math.hypot(vx, vy)
            dx, dy = (vx / vlen, vy / vlen) if vlen > 1e-6 else (-1.0, 0.0)
        elif approach_pos is not None:
            vx = approach_pos[0] - px
            vy = approach_pos[1] - py
            vlen = math.hypot(vx, vy)
            dx, dy = (vx / vlen, vy / vlen) if vlen > 1e-6 else (-1.0, 0.0)
        else:
            dx, dy = (-1.0, 0.0)

        base_dist = place.radius_m + self._queue_spacing_m
        chosen = place.position_xyz
        for step in range(rank + 1):
            dist = base_dist + step * self._queue_spacing_m
            step_pt = None
            for angle_off in (0.0, 0.5, -0.5, 1.0, -1.0, math.pi):
                ca, sa = math.cos(angle_off), math.sin(angle_off)
                rx = dx * ca - dy * sa
                ry = dx * sa + dy * ca
                cand = (px + rx * dist, py + ry * dist)
                valid = self._validate_on_surface(cand, place.surface_id, pz, min_clearance=0.12)
                if valid is not None:
                    step_pt = valid
                    break
            if step_pt is not None:
                chosen = step_pt
            else:
                break
        return chosen

    def _avatar_slot_index(self, rt: _PlaceRuntime, avatar_id: str) -> int | None:
        for slot_idx, holder in rt.slot_holders.items():
            if holder == avatar_id:
                return slot_idx
        return None

    def update(
        self,
        avatar_ids: Sequence[str],
        states: Sequence[_core.AgentState],
        mind_decisions: Sequence[MindDecision],
        *,
        companion_ids: set[str] | frozenset[str] = frozenset(),
        fixed_actor_ids: set[str] | frozenset[str] = frozenset(),
    ) -> None:
        """Release departed occupants, promote queued avatars, and assign new claims deterministically."""
        idx_by_id = {aid: i for i, aid in enumerate(avatar_ids)}
        # Recorded occupants claim physical capacity without joining the queue.
        for rt in self._places.values():
            rt.slot_holders = {slot: aid for slot, aid in rt.slot_holders.items() if aid not in fixed_actor_ids}
            rt.queue = [aid for aid in rt.queue if aid not in fixed_actor_ids]
            occupants = []
            for aid in sorted(fixed_actor_ids):
                state = states[idx_by_id[aid]]
                if state.surface_id == rt.place.surface_id and math.dist(state.position[:2], rt.place.position_xyz[:2]) <= rt.place.radius_m:
                    occupants.append((aid, state))
            claimed = set()
            for aid, state in occupants[:rt.place.capacity]:
                slot = min((i for i in range(rt.place.capacity) if i not in claimed),
                           key=lambda i: (math.dist(state.position, rt.slot_positions[i]), i))
                claimed.add(slot)
                displaced = rt.slot_holders.get(slot)
                if displaced is not None and displaced not in rt.queue:
                    rt.queue.insert(0, displaced)
                rt.slot_holders[slot] = aid

        # 1. Release any holder or queued avatar whose active intent no longer targets that place
        #    (including when GoalQueueMind finishes and transitions to queue_complete with target_place_id=None).
        for pid, rt in self._places.items():
            for slot_idx in list(rt.slot_holders.keys()):
                aid = rt.slot_holders[slot_idx]
                i = idx_by_id.get(aid)
                if (
                    i is None
                    or aid in companion_ids
                    or (aid not in fixed_actor_ids and mind_decisions[i].target_place_id != pid)
                ):
                    del rt.slot_holders[slot_idx]
            rt.queue = [
                aid
                for aid in rt.queue
                if aid in idx_by_id
                and aid not in companion_ids
                and mind_decisions[idx_by_id[aid]].target_place_id == pid
            ]

            # 2. Promote FIFO queue head into freed standing slots.
            while len(rt.slot_holders) < rt.place.capacity and rt.queue:
                next_aid = rt.queue.pop(0)
                for slot_idx in range(rt.place.capacity):
                    if slot_idx not in rt.slot_holders:
                        rt.slot_holders[slot_idx] = next_aid
                        break

        # 3. Admit new claimants targeting each place within claim radius (sorted deterministically).
        new_claimants: dict[str, list[tuple[float, str]]] = {}
        for i, aid in enumerate(avatar_ids):
            if aid in companion_ids or aid in fixed_actor_ids:
                continue
            dec = mind_decisions[i]
            pid = dec.target_place_id
            if not pid or pid not in self._places:
                continue
            rt = self._places[pid]
            if self._avatar_slot_index(rt, aid) is not None or aid in rt.queue:
                continue
            st = states[i]
            if st.surface_id != rt.place.surface_id:
                continue
            d_xy = math.hypot(
                st.position[0] - rt.place.position_xyz[0],
                st.position[1] - rt.place.position_xyz[1],
            )
            if (
                d_xy <= rt.place.radius_m + self._claim_radius_extra_m
                or dec.mode in ("interact", "queue")
            ):
                new_claimants.setdefault(pid, []).append((round(d_xy, 4), aid))

        for pid, items in new_claimants.items():
            rt = self._places[pid]
            items.sort()
            for _dist, aid in items:
                if len(rt.slot_holders) < rt.place.capacity:
                    for slot_idx in range(rt.place.capacity):
                        if slot_idx not in rt.slot_holders:
                            rt.slot_holders[slot_idx] = aid
                            break
                else:
                    rt.queue.append(aid)

    def assignment_for(
        self,
        place_id: str,
        avatar_id: str,
        avatar_pos: tuple[float, float, float],
    ) -> PlaceAssignment:
        """Return the current slot/queue status of place_id relative to avatar_id."""
        rt = self._places[place_id]
        slot_idx = self._avatar_slot_index(rt, avatar_id)
        if slot_idx is not None:
            return PlaceAssignment(
                slot_holder_count=len(rt.slot_holders),
                queue_count=len(rt.queue),
                assigned_slot_xyz=rt.slot_positions[slot_idx],
                assigned_queue_rank=None,
                assigned_queue_xyz=None,
            )
        if avatar_id in rt.queue:
            rank = rt.queue.index(avatar_id)
            q_xyz = self._queue_position(rt.place, rank, approach_pos=avatar_pos)
            return PlaceAssignment(
                slot_holder_count=len(rt.slot_holders),
                queue_count=len(rt.queue),
                assigned_slot_xyz=None,
                assigned_queue_rank=rank,
                assigned_queue_xyz=q_xyz,
            )
        return PlaceAssignment(
            slot_holder_count=len(rt.slot_holders),
            queue_count=len(rt.queue),
            assigned_slot_xyz=None,
            assigned_queue_rank=None,
            assigned_queue_xyz=None,
        )

    def slot_positions(self, place_id: str) -> tuple[tuple[float, float, float], ...]:
        """Return the precomputed walkable standing slot coordinates for place_id."""
        return self._places[place_id].slot_positions

    def slot_holders(self, place_id: str) -> Mapping[int, str]:
        """Return current slot_index -> avatar_id mapping for place_id."""
        return dict(self._places[place_id].slot_holders)

    def queue_order(self, place_id: str) -> tuple[str, ...]:
        """Return FIFO ordered avatar_ids currently waiting in place_id's queue."""
        return tuple(self._places[place_id].queue)
