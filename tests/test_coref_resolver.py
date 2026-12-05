"""Unit tests for M2 coref_resolver: multi-turn coreference & controlled beam search (TRAP-49)."""

from __future__ import annotations

import math
import unittest

from sop_rag_sentinel.coref_resolver import (
    BeamConfig,
    CorefResolverService,
    DialogueTurn,
)


class TestCorefResolver(unittest.TestCase):
    def test_pronoun_substitution_resolves_reactor_and_valve(self) -> None:
        service = CorefResolverService()
        history = [
            DialogueTurn("operator", "班组正在巡检氯化反应釜 R-201，进料阀 FV-201 流量正常。"),
            DialogueTurn("assistant", "请同步检查紧急切断阀 XV-201 与循环冷却泵 P-204A。"),
        ]
        res = service.resolve("这台釜超温时那个切断阀怎么联锁？", history)
        self.assertIn("R-201", res.rewritten_query)
        self.assertIn("XV-201", res.rewritten_query)
        self.assertGreaterEqual(len(res.substitutions), 2)

    def test_omitted_subject_inferred_from_recent_turn(self) -> None:
        service = CorefResolverService()
        history = [
            DialogueTurn("operator", "刚巡检完氨气吸收塔 T-402。"),
            DialogueTurn("operator", "现在切换到硝化釜 R-305 滴加 H₂SO₄/HNO₃ 混酸。"),
        ]
        res = service.resolve("超温联锁阈值是多少，搅拌停转后怎么处置？", history)
        self.assertTrue(res.subject_inferred)
        self.assertIn("R-305", res.rewritten_query)

    def test_trap49_ngram_repeat_blocking_prevents_beam_loops(self) -> None:
        """TRAP-49: controlled beam blocks repeated n-grams while unconstrained beam loops."""
        service = CorefResolverService()
        seed = ["R-201", "超温"]
        # High-probability looping transition vs finite grounded transitions.
        transitions = [
            (("R-201", "联锁"), math.log(0.94)),
            (("XV-201",), math.log(0.75)),
            (("<EOS>",), math.log(0.55)),
        ]
        controlled_cfg = BeamConfig(
            beam_width=4,
            max_steps=5,
            length_penalty_alpha=0.75,
            no_repeat_ngram_size=2,
        )
        cands, blocked = service.run_controlled_beam(seed, transitions, config_override=controlled_cfg)
        self.assertGreater(blocked, 0)
        self.assertTrue(cands)
        for cand in cands:
            self.assertFalse(service.contains_repeated_ngram(cand.tokens, 2))

        unconstrained_cfg = BeamConfig(
            beam_width=4,
            max_steps=5,
            length_penalty_alpha=0.0,
            no_repeat_ngram_size=0,
        )
        naive_cands, naive_blocked = service.run_controlled_beam(
            seed, transitions, config_override=unconstrained_cfg
        )
        self.assertEqual(naive_blocked, 0)
        self.assertTrue(any(c.has_repeated_ngram for c in naive_cands))

    def test_trap49_length_normalization_balances_longer_grounded_hypotheses(self) -> None:
        """TRAP-49: Wu length penalty prevents raw logprob sum from unfairly crushing longer rewrites."""
        short_lp = -0.90  # 2 tokens
        long_lp = -1.25   # 6 tokens
        raw_short = CorefResolverService.score_with_length_norm(short_lp, 2, alpha=0.0)
        raw_long = CorefResolverService.score_with_length_norm(long_lp, 6, alpha=0.0)
        self.assertGreater(raw_short, raw_long)

        norm_short = CorefResolverService.score_with_length_norm(short_lp, 2, alpha=1.2)
        norm_long = CorefResolverService.score_with_length_norm(long_lp, 6, alpha=1.2)
        self.assertGreater(norm_long, norm_short)

    def test_multi_turn_degraded_loop_query_stays_clean(self) -> None:
        """TRAP-49: multi-turn pronoun-heavy shift query yields loop-free rewritten query."""
        service = CorefResolverService()
        history = [
            DialogueTurn("operator", "刚才看 R-201 的 XV-201 和 P-204A。"),
            DialogueTurn("operator", "这台釜的切断阀 XV-201 联锁后冷却泵 P-204A 怎么配合？"),
        ]
        res = service.resolve("这台釜它的那个切断阀和那台泵怎么联锁？", history)
        self.assertIn("R-201", res.rewritten_query)
        self.assertIn("XV-201", res.rewritten_query)
        self.assertIn("P-204A", res.rewritten_query)
        self.assertTrue(all(not c.has_repeated_ngram for c in res.beam_candidates))


if __name__ == "__main__":
    unittest.main()
