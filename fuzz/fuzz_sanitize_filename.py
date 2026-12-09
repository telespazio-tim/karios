# -*- coding: utf-8 -*-
# Copyright (c) 2026 Telespazio France.
#
# This file is part of KARIOS.
# See https://github.com/telespazio-tim/karios for further info.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fuzz the input file name sanitizing (karios.core.utils).

Whatever the input path, the name KARIOS derives from it must be safe to use in an output
path: not empty, no separator, not "." or "..", only letters, digits, `_`, `.` and `-`.

Run: python fuzz/fuzz_sanitize_filename.py -max_total_time=60
"""

import os
import re
import sys

import atheris

sys.path.insert(0, os.path.dirname(__file__))
import _karios_light  # noqa: E402

utils = _karios_light.load("karios.core.utils")
atheris.instrument_func(utils.sanitize_filename)
atheris.instrument_func(utils.get_filename)

SAFE = re.compile(r"[\w.\-]+")


def _require(condition: bool, message: str) -> None:
    """Fail the fuzz target (explicit: `assert` is removed under `python -O`)."""
    if not condition:
        raise AssertionError(message)


def check(name: str, source: str) -> None:
    _require(name, f"empty name for {source!r}")
    _require(SAFE.fullmatch(name), f"unsafe characters in {name!r} for {source!r}")
    _require(name not in (".", ".."), f"directory name {name!r} for {source!r}")
    _require("/" not in name and "\\" not in name, f"separator in {name!r} for {source!r}")


def test_one_input(data: bytes) -> None:
    text = atheris.FuzzedDataProvider(data).ConsumeUnicodeNoSurrogates(256)
    if "\x00" in text:  # not a valid path on any platform
        return
    check(utils.sanitize_filename(text), text)
    check(utils.get_filename(text), text)


def main() -> None:
    atheris.Setup(sys.argv, test_one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
