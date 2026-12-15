"""Exercise optional overlap choices through the installed Stage 3 assembly paths."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

import gen_crowds as gc
from gen_crowds.motion.stitch import cosine_weights

from .test_crowd_verify import _DriftingGenerator
from .test_motion_synthesis import (
    _InstrumentedMockGenerator,
    _make_multi_avatar_episode,
    _make_simple_window_track,
)


def _pair(fmt: str | None = "axis_angle") -> tuple[gc.SkeletonTrack, gc.SkeletonTrack]:
    return (
        _make_simple_window_track(
            "test",
            np.arange(10) / 30,
            heading_rad=3.1,
            rotation_format=fmt,
            rot_angle_z=0.2,
        ),
        _make_simple_window_track(
            "test",
            np.arange(4, 14) / 30,
            heading_rad=-3.1,
            rotation_format=fmt,
            rot_angle_z=0.9,
            root_offset_xyz=(0.0, 0.1, 0.3),
            negate_quat=True,
        ),
    )


def _select(join: gc.StitchJoin) -> gc.StitchDecision:
    count = join.count
    if join.continuation_mode != "overlap_blend" or count == 0:
        return gc.StitchDecision(count, count, count)
    begin = count // 4
    end = count - count // 4
    return gc.StitchDecision(begin, end, (begin + end) // 2, {"actor": join.incoming.avatar_id})


class StitchSelectionTests(unittest.TestCase):
    def test_unchanged_default_fingerprints_and_explicit_full_width(self) -> None:
        # Captured from the installed predecessor at 8c989486 before adding the selector.
        baseline = {
            "axis_angle": "aa1efa37676d95a6c4a3daaf24a4fb2bfe613461465c6291941a1214db8b91db",
            "quat_wxyz": "c1367019871004c8bf643ab258267860436b71ddf7f9d51fe9453e5d16dbc6ea",
            "rotmat": "b372ab838ec155ea036c4ae5fff90c0d794f80eabd078da0d9e7cfa011df9a4f",
            None: "fe56cafbf3fcb307856d2788dc7a6b4fe892d3013e54f2bd621b4eeb8aad825c",
        }
        for fmt, digest in baseline.items():
            with self.subTest(fmt=fmt):
                pair = _pair(fmt)
                result = gc.stitch_window_tracks(pair)
                self.assertEqual(result.decisions, ())
                self.assertNotIn("stitch_decisions", result.track.backend_metadata)
                self.assertEqual(
                    gc.compute_skeleton_track_fingerprint(result.track), "sha256:" + digest
                )
                full = gc.stitch_window_tracks(
                    pair, stitch_selector=lambda j: gc.StitchDecision(0, j.count, j.count // 2)
                )
                for attr in (
                    "timestamps_s",
                    "joint_world_positions_xyz",
                    "root_positions_xyz",
                    "root_headings_rad",
                    "local_joint_rotations",
                ):
                    np.testing.assert_array_equal(
                        getattr(full.track, attr), getattr(result.track, attr)
                    )
                self.assertEqual(full.seam_warnings, result.seam_warnings)

    def test_preview_matches_narrowed_cosine_and_preserves_raw_edge_rotations(self) -> None:
        for fmt in ("axis_angle", "quat_wxyz", "rotmat"):
            pair = _pair(fmt)
            previews = []

            def select(join: gc.StitchJoin) -> gc.StitchDecision:
                self.assertEqual((join.start, join.count, join.window), (4, 6, 1))
                self.assertIs(join.windows[0], pair[0])
                self.assertIs(join.incoming, pair[1])
                self.assertEqual(join.decisions, ())
                previews.append(join.preview(2, 5))
                np.testing.assert_allclose(
                    join.weights(2, 5), [0, 0, (2 - np.sqrt(3)) / 4, 0.5, (2 + np.sqrt(3)) / 4, 1]
                )
                return gc.StitchDecision(2, 5, 4, {"policy": "fixture"})

            result = gc.stitch_window_tracks(pair, stitch_selector=select)
            (row,) = result.decisions
            self.assertEqual(result.track.backend_metadata["stitch_decisions"], result.decisions)
            self.assertEqual((row["begin"], row["end"], row["handoff"]), (2, 5, 4))
            self.assertEqual(row["evidence"]["policy"], "fixture")
            self.assertEqual(result.track.num_frames, 14)
            self.assertAlmostEqual(abs(result.track.root_headings_rad[7]), np.pi)
            for attr in (
                "timestamps_s",
                "joint_world_positions_xyz",
                "root_positions_xyz",
                "root_headings_rad",
                "local_joint_rotations",
            ):
                data = getattr(result.track, attr)
                np.testing.assert_array_equal(data[4:10], getattr(previews[0], attr))
                np.testing.assert_array_equal(data[:6], getattr(pair[0], attr)[:6])
                np.testing.assert_array_equal(data[9:], getattr(pair[1], attr)[5:])

    def test_three_contributors_use_accumulated_channels_and_previous_decisions(self) -> None:
        a, b = _pair()
        c = _make_simple_window_track("test", np.arange(7, 19) / 30, rotation_format="axis_angle")
        first = gc.stitch_window_tracks((a, b), stitch_selector=_select)
        seen = []

        def choose(join: gc.StitchJoin) -> gc.StitchDecision:
            seen.append(join.window)
            if join.window == 2:
                self.assertEqual((join.start, join.count), (7, 7))
                self.assertEqual(join.decisions, first.decisions)
                self.assertIs(join.windows[1], b)
                np.testing.assert_array_equal(
                    join.accumulated.joint_world_positions_xyz,
                    first.track.joint_world_positions_xyz,
                )
            return _select(join)

        result = gc.stitch_window_tracks((a, b, c), stitch_selector=choose)
        self.assertEqual(seen, [1, 2])
        self.assertEqual(len(result.decisions), 2)
        np.testing.assert_array_equal(result.track.timestamps_s, np.arange(19) / 30)

    def test_disjoint_and_single_endpoint_preserve_boundary_ownership(self) -> None:
        a = _make_simple_window_track("test", np.arange(5) / 30)
        for first, mode, weights in (
            (5, "overlap_blend", ()),
            (4, "overlap_blend", (0.5,)),
            (4, "seed_keyframe", (0.0,)),
            (4, "none", (0.0,)),
        ):
            b = _make_simple_window_track(
                "test", np.arange(first, 9) / 30, root_offset_xyz=(0, 2, 0)
            )
            result = gc.stitch_window_tracks(
                (a, b), continuation_mode=mode, stitch_selector=_select
            )
            (row,) = result.decisions
            self.assertEqual((row["start"], row["count"]), (first, len(weights)))
            self.assertAlmostEqual(
                result.track.root_positions_xyz[4, 1], 1 if weights == (0.5,) else 0
            )
            np.testing.assert_allclose(row["weights"], weights)
            np.testing.assert_array_equal(
                cosine_weights(row["count"], row["begin"], row["end"]), row["weights"]
            )
            np.testing.assert_array_equal(result.track.timestamps_s, np.arange(9) / 30)

    def test_reject_unknown_grid_decisions_and_unavailable_handoffs(self) -> None:
        pair = _pair()
        for choice in (
            gc.StitchDecision(0, 0, 0),
            gc.StitchDecision(2, 5, 1),
            gc.StitchDecision(-1, 5, 0),
            gc.StitchDecision(0, 7, 3),
            gc.StitchDecision(0, 6, True),
        ):
            with self.assertRaises(ValueError):
                gc.stitch_window_tracks(pair, stitch_selector=lambda join: choice)
        with self.assertRaisesRegex(ValueError, "predecessor"):
            gc.stitch_window_tracks(
                pair,
                continuation_mode="seed_keyframe",
                stitch_selector=lambda join: gc.StitchDecision(1, 3, 2),
            )
        shifted = replace(pair[1], timestamps_s=pair[1].timestamps_s + 0.001)
        with self.assertRaisesRegex(ValueError, "sample grid"):
            gc.stitch_window_tracks((pair[0], shifted), stitch_selector=_select)

        def reject(join: gc.StitchJoin) -> gc.StitchDecision:
            raise ValueError("unresolved overlap")

        with self.assertRaisesRegex(ValueError, "unresolved overlap"):
            gc.stitch_window_tracks(pair, stitch_selector=reject)


class SelectedSynthesisTests(unittest.TestCase):
    def test_rejected_retake_advances_seed_without_relabelling_original_windows(self) -> None:
        observed = []

        class Generator(_DriftingGenerator):
            stitch_selector = staticmethod(_select)

            def original_window_tracks(self, crowd, episode, avatar_id):
                observed.append(crowd.provenance[avatar_id][1])
                return crowd.window_tracks[avatar_id]

        generator = Generator([-1.9, -2.2, 0.0])
        scene, episode = _make_multi_avatar_episode(2, 7.0, generator.capabilities())
        source = gc.synthesize_crowd_motion(episode, generator, seed=42)
        original = source.provenance["guest-02"][1]
        generator.calls.clear()
        result = gc.verify_and_recover_crowd(scene, episode, source, generator)
        self.assertTrue(result.passed)
        self.assertEqual([r.accepted for r in result.retake_history], [False, True])
        self.assertEqual([r.retake_index for r in generator.calls], [1, 2])
        self.assertNotEqual(generator.calls[0].seed, generator.calls[1].seed)
        self.assertEqual(observed, [original, original])
        self.assertEqual(result.crowd.provenance["guest-02"][1].retake_index, 2)

    def test_selected_streams_whole_crowd_and_retake_are_identical_across_workers(self) -> None:
        for mode in ("overlap_blend", "seed_keyframe"):
            with self.subTest(mode=mode):

                class Generator(_InstrumentedMockGenerator):
                    stitch_selector = staticmethod(_select)

                    def capabilities(self) -> gc.MotionBackendCapabilities:
                        return replace(super().capabilities(), output_fps=20.0)

                gen = Generator(
                    continuation_mode=mode,
                    max_window_duration_s=2.75,
                    overlap_duration_s=0.65 if mode == "overlap_blend" else 0,
                )
                _, episode = _make_multi_avatar_episode(3, 7.13, gen.capabilities())
                full = gc.synthesize_crowd_motion(episode, gen, max_workers=1)
                again = gc.synthesize_crowd_motion(
                    episode, gen, max_workers=3, stitch_selector=_select
                )
                self.assertEqual(full.fingerprint, again.fingerprint)
                actors = list(
                    gc.iter_avatar_motion(
                        episode,
                        gen,
                        avatar_ids=("guest-03", "guest-01"),
                        max_workers=3,
                        stitch_selector=_select,
                    )
                )
                for actor in actors:
                    (aid,) = actor.avatar_ids
                    self.assertEqual(actor.provenance[aid], full.provenance[aid])
                    self.assertEqual(
                        gc.compute_skeleton_track_fingerprint(actor.tracks[aid]),
                        gc.compute_skeleton_track_fingerprint(full.tracks[aid]),
                    )
                    mappings = actor.tracks[aid].backend_metadata["stitch_decisions"]
                    self.assertEqual(
                        [x["window"] for x in mappings], list(range(1, len(actor.provenance[aid])))
                    )

                aid = "guest-01"
                gen.calls.clear()
                retaken = gc.synthesize_window_retake(
                    full, episode, gen, avatar_id=aid, window_index=1
                )
                expected = (
                    [1] if mode == "overlap_blend" else list(range(1, len(full.provenance[aid])))
                )
                self.assertEqual([req.window_index for req in gen.calls], expected)
                if mode == "seed_keyframe":
                    for req in gen.calls:
                        original = retaken.window_tracks[aid][req.window_index - 1]
                        np.testing.assert_array_equal(
                            req.initial_pose.joint_world_positions_xyz,
                            original.joint_world_positions_xyz[-1],
                        )
                self.assertIs(retaken.tracks["guest-02"], full.tracks["guest-02"])
                rebuilt = gc.stitch_window_tracks(
                    retaken.window_tracks[aid], continuation_mode=mode, stitch_selector=_select
                )
                self.assertEqual(
                    gc.compute_skeleton_track_fingerprint(retaken.tracks[aid]),
                    gc.compute_skeleton_track_fingerprint(rebuilt.track),
                )

    def test_reloaded_retake_requires_originals_before_generating(self) -> None:
        gen = _InstrumentedMockGenerator(max_window_duration_s=2.5)
        _, episode = _make_multi_avatar_episode(1, 5.5, gen.capabilities())
        full = gc.synthesize_crowd_motion(episode, gen, stitch_selector=_select)
        (aid,) = full.avatar_ids
        with tempfile.TemporaryDirectory() as folder:
            reloaded = gc.load_animated_crowd(
                gc.save_animated_crowd(full, Path(folder) / "crowd.json")
            )
        gen.calls.clear()
        with self.assertRaisesRegex(ValueError, "original window"):
            gc.synthesize_window_retake(
                reloaded, episode, gen, avatar_id=aid, window_index=1, stitch_selector=_select
            )
        with self.assertRaisesRegex(ValueError, "stitch_selector"):
            gc.synthesize_window_retake(reloaded, episode, gen, avatar_id=aid, window_index=1)
        self.assertEqual(gen.calls, [])
        gen.original_window_tracks = lambda crowd, ep, actor: full.window_tracks[actor]
        restored = gc.synthesize_window_retake(
            reloaded, episode, gen, avatar_id=aid, window_index=1, stitch_selector=_select
        )
        self.assertEqual(len(gen.calls), 1)
        self.assertIs(restored.window_tracks[aid][0], full.window_tracks[aid][0])
