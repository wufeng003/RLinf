# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate Bar with an operator-requested Quest takeover."""

import argparse
import logging
import sys

from eval_isaaclab_bar_rtc_quest import _evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("eval",))
    parser.parse_args(sys.argv[1:2])
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    _evaluate(sys.argv[2:], manual_takeover=True)


if __name__ == "__main__":
    main()
