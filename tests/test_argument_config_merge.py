import sys
import tempfile
import unittest
from argparse import ArgumentParser, Namespace
from pathlib import Path
from unittest.mock import patch

from arguments import ModelParams, NeTxParams, PipelineParams, get_combined_args


class ArgumentConfigMergeTest(unittest.TestCase):
    def build_parser(self) -> ArgumentParser:
        parser = ArgumentParser()
        ModelParams(parser, sentinel=True)
        PipelineParams(parser)
        NeTxParams(parser)
        parser.add_argument("--render_mode", default=None)
        parser.add_argument("--render_tag", default="")
        return parser

    def test_saved_config_wins_over_omitted_cli_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory)
            saved = Namespace(
                model_path=str(model_path),
                source_path="/saved/source",
                render_scale=2,
                texture_query_mode="centroid",
                render_mode="combined",
                render_tag="saved",
            )
            (model_path / "cfg_args").write_text(str(saved), encoding="utf-8")

            argv = [
                "render.py",
                "-m",
                str(model_path),
                "--render_tag",
                "fresh",
            ]
            with patch.object(sys, "argv", argv):
                args = get_combined_args(self.build_parser())

        self.assertEqual(args.source_path, "/saved/source")
        self.assertEqual(args.render_scale, 2)
        self.assertEqual(args.texture_query_mode, "centroid")
        self.assertEqual(args.render_mode, "combined")
        self.assertEqual(args.render_tag, "fresh")

    def test_explicit_cli_value_overrides_saved_config(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory)
            saved = Namespace(
                model_path=str(model_path),
                source_path="/saved/source",
                render_scale=2,
            )
            (model_path / "cfg_args").write_text(str(saved), encoding="utf-8")

            argv = [
                "render.py",
                "-m",
                str(model_path),
                "--render_scale",
                "4",
            ]
            with patch.object(sys, "argv", argv):
                args = get_combined_args(self.build_parser())

        self.assertEqual(args.render_scale, 4)
        self.assertEqual(args.texture_query_mode, "dense")


if __name__ == "__main__":
    unittest.main()
