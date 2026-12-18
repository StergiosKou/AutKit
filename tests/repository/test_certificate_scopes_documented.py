"""Every `group_scope` a result can carry is named in the guide, and `certified` marks exactly the whole groups."""

from __future__ import annotations

from _test_paths import ROOT

from autkit.api import _CERTIFIED_SCOPES
from autkit.automorphism.result import COMPLETE_RESTRICTED_GROUP_SCOPES

# `_set_group_scope` labels a block full-code-group, a complete restricted-action group or uncertified; a group
# preserving only supplied rows (not proved to preserve the code) is supplied-rows-stabilizer.
WHOLE_GROUP_SCOPES = {"full-code-group", *COMPLETE_RESTRICTED_GROUP_SCOPES}
GROUP_SCOPES = {*WHOLE_GROUP_SCOPES, "uncertified", "supplied-rows-stabilizer"}


def test_certified_marks_exactly_the_whole_group_scopes() -> None:
    assert set(_CERTIFIED_SCOPES) == WHOLE_GROUP_SCOPES


def test_the_guide_names_every_group_scope() -> None:
    guide = (ROOT / "docs" / "guide.md").read_text(encoding="utf-8")
    missing = sorted(scope for scope in GROUP_SCOPES if f"`{scope}`" not in guide)
    assert missing == []
