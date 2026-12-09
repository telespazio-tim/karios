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

"""Fuzz the mapping of KARIOS 3.0.0 plot configuration keys (karios.core.configuration).

For any plot section read from a configuration file, the migration must not raise, must not
modify its input, must remove every 3.0.0 key, and must keep a new key that is already set.

Run: python fuzz/fuzz_configuration.py -max_total_time=60
"""

import copy
import logging
import os
import sys

import atheris

sys.path.insert(0, os.path.dirname(__file__))
import _karios_light  # noqa: E402

configuration = _karios_light.load("karios.core.configuration")
atheris.instrument_func(configuration._migrate_v3_overview_keys)
atheris.instrument_func(configuration._migrate_v3_ce_keys)
atheris.instrument_func(configuration._replace_v3_key)
logging.disable(logging.CRITICAL)  # deprecation warnings on every input

OVERVIEW_V3 = ("shift_axes_min_limit", "theta_min_limit", "theta_max_limit")
CE_V3 = ("ce_auto_limit", "ce_axes_limit")
NEW = ("shift_vmin", "theta_vmin", "theta_vmax", "ce_scatter_limit")
OTHER = ("shift_auto_axes_limit", "shift_axes_limit", "fig_size", "unknown")
KEYS = list(OVERVIEW_V3 + CE_V3 + NEW + OTHER)


def _require(condition: bool, message: str) -> None:
    """Fail the fuzz target (explicit: `assert` is removed under `python -O`)."""
    if not condition:
        raise AssertionError(message)


def json_value(fdp: atheris.FuzzedDataProvider):
    """A value as json.load can return it."""
    kind = fdp.ConsumeIntInRange(0, 5)
    if kind == 0:
        return None
    if kind == 1:
        return fdp.ConsumeBool()
    if kind == 2:
        return fdp.ConsumeInt(4)
    if kind == 3:
        return fdp.ConsumeRegularFloat()
    if kind == 4:
        return fdp.ConsumeUnicodeNoSurrogates(8)
    return [fdp.ConsumeInt(2)]


def section(fdp: atheris.FuzzedDataProvider) -> dict:
    return {fdp.PickValueInList(KEYS): json_value(fdp) for _ in range(fdp.ConsumeIntInRange(0, 8))}


def check(migrate, old_keys, data: dict) -> None:
    before = copy.deepcopy(data)
    result = migrate(data)
    _require(data == before, "input section was modified")
    for key in old_keys:
        _require(key not in result, f"3.0.0 key {key} left in {result!r}")
    for key in NEW:
        if key in before:
            _require(result[key] == before[key], f"{key} overwritten in {result!r}")


def test_one_input(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    check(configuration._migrate_v3_overview_keys, OVERVIEW_V3, section(fdp))
    check(configuration._migrate_v3_ce_keys, CE_V3, section(fdp))


def main() -> None:
    atheris.Setup(sys.argv, test_one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
