from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image
import torch
from transformers import ViTConfig

from onevision.cli import config_arguments, main, make_parser
from onevision.gr import DEFAULT_HISTORY_LIMIT, GenerativeRetrieval, SIDVocabulary, tiny_tokenizer
from onevision.io import load_checkpoint, read_jsonl, save_checkpoint, write_jsonl
from onevision.train_gr import load_gr, resolve_history, save_gr
from onevision.trie import SIDTrie
from onevision.vision import AlignedVision, ImageAlignment, Vision


class EdgeCaseTests(unittest.TestCase):
    def test_saved_history_limit_and_tokenizer_travel_with_weights(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, vocabulary = GenerativeRetrieval.initialize(Vision.from_public("tiny"), "tiny", [2])
            model.history_limit = 0
            save_gr(root / "original", model, vocabulary, inference_keep=5)
            moved = root / "moved"
            moved.mkdir()
            (root / "original" / "model.pt").replace(moved / "model.pt")
            restored, restored_vocabulary, keep = load_gr(moved)
            self.assertEqual(keep, 5)
            self.assertEqual(restored.history_limit, 0)
            self.assertEqual(restored_vocabulary.sid([1]), vocabulary.sid([1]))
            torch.testing.assert_close(restored.bart.model.shared.weight, model.bart.model.shared.weight)

            Image.new("RGB", (32, 32)).save(root / "query.png")
            write_jsonl(root / "catalog.jsonl", [{"view_id": "a", "item_id": "a", "sid": [1]}])
            write_jsonl(root / "queries.jsonl", [{
                "query_id": "q", "image": "query.png", "short": ["expired"], "long": ["expired"],
            }])
            command = [
                "retrieve", "--catalog", str(root / "catalog.jsonl"), "--queries", str(root / "queries.jsonl"),
                "--checkpoint", str(moved), "--image-root", str(root),
                "--output", str(root / "results.jsonl"), "--device", "cpu",
            ]
            main(command)
            result, = read_jsonl(root / "results.jsonl")
            self.assertEqual(result["results"][0]["item_id"], "a")
            with self.assertRaisesRegex(ValueError, "unknown catalog view"):
                main([*command, "--history-limit", "1"])

    def test_legacy_gr_checkpoint_still_loads(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, vocabulary = GenerativeRetrieval.initialize(Vision.from_public("tiny"), "tiny", [2])
            vocabulary.tokenizer.save_pretrained(root / "tokenizer")
            save_checkpoint(
                root / "model.pt", "gr", model, sizes=[2],
                vision=model.vision.config.to_dict(), normalization=model.vision.normalization,
                bart=model.bart.config.to_dict(), inference_keep=None,
            )
            restored, restored_vocabulary, keep = load_gr(root)
            self.assertIsNone(keep)
            self.assertEqual(restored.history_limit, DEFAULT_HISTORY_LIMIT)
            self.assertEqual(restored_vocabulary.sid([1]), vocabulary.sid([1]))

    def test_out_of_window_history_is_not_resolved(self):
        catalog = {str(i): {"sid": [i]} for i in range(5)}
        history = resolve_history({"short": ["expired", *catalog], "long": ["expired", "1"]}, catalog, 1)
        self.assertEqual(history, {"short": [[4]], "long": [[1]]})
        history = resolve_history({"short": ["expired", *catalog]}, catalog, 10)
        self.assertEqual(history["short"], [[0], [1], [2], [3], [4]])

    def test_vrq_fit_ignores_rows_outside_training_pairs(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            training = [{
                "view_id": str(i), "item_id": str(i // 2),
                "visual_features": [float(i), i / 2],
                "category_features": [i / 3, 1.0],
                "statistics": [float(i), float(i * i)],
            } for i in range(4)]
            outside = {"view_id": "heldout", "item_id": "heldout"}
            write_jsonl(root / "catalog.jsonl", [outside, *training])
            write_jsonl(root / "pairs.jsonl", [{"views": ["0", "1"]}, {"views": ["2", "3"]}])
            main([
                "train-vrq", "--catalog", str(root / "catalog.jsonl"), "--pairs", str(root / "pairs.jsonl"),
                "--output", str(root / "vrq.pt"), "--device", "cpu", "--epochs", "1",
                "--dimension", "2", "--rq-sizes", "2", "--opq-sizes", "2", "2", "--opq-iterations", "1",
            ])
            checkpoint = load_checkpoint(root / "vrq.pt", "vrq")
            torch.testing.assert_close(checkpoint["weights"]["opq.stat_mean"], torch.tensor([1.5, 3.5]))

    def test_rectangular_vit_uses_its_patch_count_and_input_dimensions(self):
        config = ViTConfig(
            image_size=(16, 32), patch_size=(8, 8), hidden_size=32, num_hidden_layers=1,
            num_attention_heads=4, intermediate_size=64,
        )
        vision = Vision(config.to_dict(), {"mean": [0.5] * 3, "std": [0.5] * 3})
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            Image.new("RGB", (20, 20)).save(path)
            pixels = vision.image(path)
            model, _ = GenerativeRetrieval.initialize(vision, "tiny", [2])
            self.assertEqual(pixels.shape, (3, 16, 32))
            self.assertEqual(model.visual_tokens, vision(pixels.unsqueeze(0)).shape[1])
            self.assertEqual(model.visual_tokens, 9)

    def test_alignment_evaluation_preserves_momentum_encoder_and_queue(self):
        model = ImageAlignment(AlignedVision(Vision.from_public("tiny"), dimension=4), queue_size=4)
        model.train()
        self.assertTrue(model.query.training)
        self.assertFalse(model.key.training)
        weights_before = model.key.project[0].weight.detach().clone()
        images = torch.zeros(1, 3, 32, 32)
        ids = torch.tensor([0])
        model.eval()
        with torch.no_grad():
            model.query.project[0].weight.add_(1)
            model(images, images, ids, ids)
        torch.testing.assert_close(model.key.project[0].weight, weights_before)
        self.assertEqual(model.position, 0)
        self.assertTrue(model.queue_items.eq(-1).all())

    def test_cli_rejects_non_finite_values_and_flags_inside_config_lists(self):
        parser = make_parser()
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
            parser.parse_args(["dpo", "--beta", "NaN"])
        self.assertIn("expected a finite number", stderr.getvalue())
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "config.json"
            path.write_text('{"opq_sizes": [2, "--help"]}', encoding="utf-8")
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                config_arguments(parser, ["train-vrq", "--config", str(path)])
            self.assertIn("must contain a list of finite numbers", stderr.getvalue())

    def test_trie_omits_zero_probability_leaves(self):
        vocabulary = SIDVocabulary(tiny_tokenizer(), [2], add_tokens=True)
        second = vocabulary.sid([1])[0]

        class Decoder:
            bart = SimpleNamespace(config=SimpleNamespace(decoder_start_token_id=0))

            def decode(self, hidden, mask, ids):
                logits = torch.full((len(ids), 1, len(vocabulary.tokenizer)), -torch.inf)
                logits[:, 0, second] = 0.0
                return logits

        trie = SIDTrie([{"item_id": "a", "sid": [0]}, {"item_id": "b", "sid": [1]}], vocabulary)
        beams = trie.search(Decoder(), torch.zeros(1, 1, 1), torch.ones(1, 1, dtype=torch.bool), 2)
        self.assertEqual(len(beams), 1)
        self.assertEqual(beams[0][0], (second,))


if __name__ == "__main__":
    unittest.main()
