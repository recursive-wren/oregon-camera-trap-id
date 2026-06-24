"""Shared argparse helpers, so the scripts' common flags and help text cannot drift.

add_prediction_io is the predictions / metadata / images-root trio the SpeciesNet scripts
read; add_by_stem is the site-disjoint test-set switch the regional evals share;
add_split_params is the --test-fraction / --seed pair the split-driven scripts share; and
add_head_io is the saved-head and cached-embeddings paths the regional-head scripts share (it
also pulls in add_split_params). Defining each once keeps the flag names, defaults, and help
text identical everywhere they appear.
"""

from __future__ import annotations

import argparse


def add_prediction_io(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--predictions", required=True, help="SpeciesNet predictions JSON")
    parser.add_argument("--metadata", required=True, help="COCO Camera Traps JSON")
    parser.add_argument("--images-root", default=None, help="prefix to strip from prediction paths")


def add_by_stem(parser: argparse.ArgumentParser) -> None:
    """Add the --by-stem flag the regional-head evals share, with one canonical help text.

    Selecting it scores the site-disjoint test set: the held-out physical sites, with each
    site's co-located -G/-T cameras kept on one side. It pairs with a head saved from
    train_head --by-stem, so head and eval land on the same split.
    """
    parser.add_argument(
        "--by-stem",
        action="store_true",
        help="score the site-disjoint test set: the held-out physical sites, each site's "
        "paired -G/-T cameras kept together",
    )


def add_split_params(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)


def add_merge_cell(parser: argparse.ArgumentParser) -> None:
    """Add the --merge-cell flag the cell-level (headline) evals share.

    With --by-stem, also collapse the Coast Range points (COA_10121-1) to their sampling
    cell (COA_10121), so head and eval land on the cell-level headline split. Pair it with a
    head saved from train_head --by-stem --merge-cell at the same seed: the head's train side
    and the eval's test side are then the same partition, so they stay disjoint (no leak).
    """
    parser.add_argument(
        "--merge-cell",
        action="store_true",
        help="with --by-stem, collapse Coast Range points to their cell (the headline split)",
    )


def add_head_io(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--head", default="outputs/regional_head.pkl")
    parser.add_argument("--embeddings-dir", default="outputs/embeddings/dinov2_vitl14")
    parser.add_argument("--crops-dir", default="outputs/crops")
    add_split_params(parser)
