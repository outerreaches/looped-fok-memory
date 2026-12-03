"""Regression tests for `CalibratedRefGate` generic-verb, inflection, and long-prompt handling."""

from __future__ import annotations

import unittest

from looped_fok.ref_gate import (
    BACKGROUND_NEGATIVES,
    GATE_FEATURE_VERSION,
    CalibratedRefGate,
    _light_stem,
    extract_gate_features,
)

FORGE_CARDS = [
    {"key": "forge_pipeline", "value": "Forge a capability cartridge: collect cards, train the h=1024 SwiGLU adapter, calibrate the router gate, then pack a .fokpkg v2 bundle with sha256 manifest.", "tags": ["forge", "cartridge", "fokpkg", "pipeline"]},
    {"key": "fokpkg_manifest", "value": "Every .fokpkg v2 cartridge ships manifest.json with per-entry sha256 and fails closed on mismatch during mount.", "tags": ["fokpkg", "manifest", "sha256", "cartridge"]},
    {"key": "slot_scale", "value": "Mount a cartridge into a GPU slot with --slot and --scale; scale 0.8 is a safe default for new FOK cartridges.", "tags": ["slot", "scale", "mount", "cartridge"]},
    {"key": "router_gate", "value": "The Pass-0 router gate probe is trained on 4-regime envelopes and calibrated so cross-slot margins stay positive.", "tags": ["router", "gate", "probe", "fok"]},
    {"key": "ref_cards", "value": "Reference cards live in memories.db with FTS5 and are retrieved only when the calibrated ref gate fires.", "tags": ["fts5", "reference", "cards", "gate"]},
    {"key": "tok_gate", "value": "The v0.7 per-token gate learns where in the response a cartridge adapter should be active.", "tags": ["tok_gate", "adapter", "cartridge", "fok"]},
]


class TestRefGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.gate = CalibratedRefGate.train_from_cards(
            FORGE_CARDS,
            name="test-forge",
            scope="ref:test_forge",
            description="Forging new FOK capability cartridges (.fokpkg v2, slots, router gates).",
        )

    def test_light_stem_inflections(self) -> None:
        self.assertEqual(_light_stem("forging"), _light_stem("forge"))
        self.assertEqual(_light_stem("forged"), _light_stem("forge"))
        self.assertEqual(_light_stem("cartridges"), _light_stem("cartridge"))
        self.assertEqual(_light_stem("class"), "class")

    def test_generic_task_verbs_are_not_features(self) -> None:
        toks = {t for t, _ in extract_gate_features("Write and explain a new script to create something")}
        for verb in ("write", "explain", "create", "script", "new"):
            self.assertNotIn(f"w:{verb}", toks)

    def test_long_prompt_with_target_domain_still_triggers(self) -> None:
        q = (
            "Hey, let's work on forging a new capability cartridge to write clean, idiomatic Rust code "
            "with good error handling, async tokio networking, serde JSON parsing, and clap-based CLIs "
            "so the model stops producing unwrap-heavy examples."
        )
        self.assertGreater(self.gate.score(q), 0.0)
        self.assertGreater(self.gate.score("Let's forge a new capability cartridge"), 0.0)

    def test_background_negatives_stay_quiet(self) -> None:
        fps = [n for n in BACKGROUND_NEGATIVES if self.gate.score(n) > 0.0]
        self.assertLessEqual(len(fps), 2, fps)
        self.assertLess(self.gate.score("Write a Rust CLI that parses args with clap"), 0.0)
        self.assertLess(self.gate.score("Write a short blog post about our release"), 0.0)

    def test_feature_version_stamp_and_stale_detection(self) -> None:
        self.assertEqual(self.gate.meta.get("feat_version"), GATE_FEATURE_VERSION)
        self.assertFalse(self.gate.is_stale)
        rt = CalibratedRefGate.from_bytes(self.gate.to_bytes())
        self.assertFalse(rt.is_stale)
        legacy = CalibratedRefGate(
            name="legacy", vocab=rt.vocab, idf=rt.idf, w=rt.w, b=rt.b, oov_idf=rt.oov_idf,
            meta={k: v for k, v in rt.meta.items() if k != "feat_version"},
        )
        self.assertTrue(legacy.is_stale)


if __name__ == "__main__":
    unittest.main()
