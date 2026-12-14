# SPDX-FileCopyrightText: 2025 GFZ Helmholtz Centre for Geosciences
# SPDX-FileContributor: Simon Mischel
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

import lazy_loader as lazy

from swvo.io.base import BaseIO as BaseIO

# Subpackages are imported on first attribute access so that ``import swvo``
# does not pull in every reader and its heavy dependencies.
__getattr__, __dir__, __all__ = lazy.attach(
    __name__,
    submodules=[
        "dst",
        "f10_7",
        "hp",
        "kp",
        "omni",
        "plasmasphere",
        "RBMDataSet",
        "solar_wind",
        "sme",
        "substorms",
        "symh",
    ],
)
__all__ = [*__all__, "BaseIO"]

if TYPE_CHECKING:
    from swvo.io import (
        dst as dst,
        f10_7 as f10_7,
        hp as hp,
        kp as kp,
        omni as omni,
        plasmasphere as plasmasphere,
        RBMDataSet as RBMDataSet,
        sme as sme,
        solar_wind as solar_wind,
        substorms as substorms,
        symh as symh,
    )
