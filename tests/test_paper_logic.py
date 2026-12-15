import math
from pathlib import Path
import random
from types import SimpleNamespace
import unittest

import torch
import torch.nn.functional as F

from onevision.cli import config_arguments, make_parser
from onevision.gr import GenerativeRetrieval, SIDVocabulary, prune_tokens, tiny_tokenizer
from onevision.io import catalog_codebook
from onevision.stages import dpo, sft
from onevision.train_gr import make_batch
from onevision.trie import SIDTrie, ranked_items
from onevision.vision import Vision
from onevision.vrq import VisionAlignedRQ


class PaperLogicTests(unittest.TestCase):
    def test_cls_is_preserved_and_gradients_reach_gathered_patches(self):
        tokens = torch.tensor([[[1000.0], [0.0], [1.0], [2.0], [3.0]]], requires_grad=True)
        self.assertTrue(torch.equal(prune_tokens(tokens, 1), tokens[:, :1]))
        retained = prune_tokens(tokens, 3)
        self.assertEqual(retained.shape[1], 3)
        self.assertEqual(retained[0, 0].item(), 1000)
        retained.sum().backward()
        self.assertEqual(tokens.grad.sum().item(), 3)

    def test_short_history_uses_five_clicks_and_long_history_is_pooled(self):
        history = [[index] for index in range(7)]
        model, vocabulary = GenerativeRetrieval.initialize(Vision.from_public("tiny"), "tiny", [7])
        tokens, long_ids = vocabulary.context("sid", short=history, long=history)
        self.assertEqual(tokens.count(vocabulary.marker("end_view")), 5)
        self.assertEqual(long_ids, [vocabulary.sid(code)[0] for code in history])
        self.assertEqual(tokens[0], vocabulary.marker("long"))
        pixels = torch.zeros(2, 3, 32, 32)
        model.eval()
        with torch.no_grad():
            hidden, _ = model.encode(
                pixels, torch.tensor([tokens, tokens]),
                long_history=torch.tensor([long_ids, long_ids[::-1]]),
            )
        torch.testing.assert_close(hidden[0], hidden[1])

    def test_vrq_contrastive_and_margin_equations(self):
        model = VisionAlignedRQ(2, 2, 2, [1]).eval()
        visual = torch.tensor([[0.5, 0.0], [0.0, 2.0], [-2.0, 0.0], [0.0, -3.0]])
        fused = torch.tensor([[0.2, 0.0], [0.0, 1.0], [0.7, 0.4], [0.5, 0.3]])
        model.fuse = lambda *_: (visual, fused)
        pair = (torch.zeros(2, 2), torch.zeros(2, 2))
        f1, f2 = fused.chunk(2)
        ff, vf = f1 @ f2.T, visual[:2] @ f2.T
        targets = torch.arange(2)
        expected = F.cross_entropy(ff / 0.5, targets) + F.cross_entropy(vf / 0.5, targets)
        expected += F.relu(0.2 + vf.diag() - ff.diag()).mean()
        actual = model.objective(pair, pair, 0.5, 0.2, [1, 1, 0, 0])
        torch.testing.assert_close(actual, expected)

    def test_multiview_loss_sums_targets_per_query(self):
        logits = torch.zeros(3, 2, 4)
        labels = torch.zeros(3, 2, dtype=torch.long)
        self.assertAlmostEqual(sft.loss(logits, labels, 2).item(), 3 * math.log(4), places=6)

    def test_dpo_compares_fixed_length_sids_for_both_list_sizes(self):
        vocabulary = SIDVocabulary(tiny_tokenizer(), [3, 2], add_tokens=True)
        catalog = {str(i): {"sid": [i, 0]} for i in range(3)}
        rows = [
            {"query_image": "query.jpg", "chosen": "0", "rejected": ["1"]},
            {"query_image": "query.jpg", "chosen": "0", "rejected": ["1", "2"]},
        ]
        class ImageReader:
            def image(self, path):
                return torch.zeros(3, 32, 32)

        _, _, _, labels, _, groups = make_batch(
            rows, "dpo", catalog, ImageReader(), vocabulary, random.Random(0), 8, "cpu",
        )
        self.assertEqual(labels.shape, (5, 2))
        self.assertEqual(groups, [2, 3])
        logits = torch.zeros(5, 2, len(vocabulary.tokenizer))
        expected = (math.log(2) + math.log(3)) / 2
        self.assertAlmostEqual(dpo.loss(logits, logits, labels, groups, 0.05).item(), expected)

    def test_reject_mixed_codebooks(self):
        with self.assertRaisesRegex(ValueError, "different codebooks"):
            catalog_codebook({"a": {"codebook_id": "a"}, "b": {"codebook_id": "b"}})

    def test_trie_preserves_full_vocabulary_scores_and_best_duplicate(self):
        vocabulary = SIDVocabulary(tiny_tokenizer(), [2, 2], add_tokens=True)
        first, second = vocabulary.levels
        class Decoder:
            bart = SimpleNamespace(config=SimpleNamespace(decoder_start_token_id=0))

            def decode(self, hidden, mask, ids):
                logits = torch.full((len(ids), 1, len(vocabulary.tokenizer)), -20.0)
                if ids.shape[1] == 1:
                    logits[:, 0, first[0]] = 1
                    logits[:, 0, first[1]] = 0
                else:
                    logits[:, 0, second[0]] = 0
                    logits[ids[:, 1] == first[0], 0, second[1]] = 10
                return logits

        trie = SIDTrie([
            {"item_id": "shared", "sid": [0, 0]},
            {"item_id": "shared", "sid": [1, 0]},
            {"item_id": "first", "sid": [1, 0], "rank_score": 1},
        ], vocabulary)
        hidden, mask = torch.zeros(1, 1, 1), torch.ones(1, 1, dtype=torch.bool)
        beams = trie.search(Decoder(), hidden, mask, 2)
        result = ranked_items(beams, vocabulary, 3)
        self.assertEqual([(item["item_id"], item["sid"]) for item in result], [
            ("first", [1, 0]), ("shared", [1, 0]),
        ])

    def test_all_configs_parse_and_cli_overrides(self):
        parser = make_parser()
        directory = Path(__file__).resolve().parents[1] / "configs"
        for path in sorted(directory.glob("*.json")):
            with self.subTest(path=path.name):
                args = parser.parse_args(config_arguments(parser, [
                    path.stem, "--config", str(path), "--device", "cpu",
                ]))
                self.assertEqual(args.device, "cpu")
        dpo_config = directory / "dpo.json"
        args = parser.parse_args(config_arguments(parser, [
            "dpo", "--config", str(dpo_config), "--beta", "0.1",
        ]))
        self.assertEqual(args.beta, 0.1)


if __name__ == "__main__":
    unittest.main()
