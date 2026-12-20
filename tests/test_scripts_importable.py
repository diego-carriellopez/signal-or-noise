"""Every script must import cleanly and expose a main().

This file exists because of a specific failure. signal_or_noise/claims.py -- the
original study's registry of Elliott Wave and Fibonacci assertions, and the
module scripts/run_claims.py depends on -- was overwritten by a new module of
the same name. The whole suite passed, because nothing under tests/ imported
it, and run_claims.py was broken for two commits before a stray `git log`
revealed it.

The suite covered signal_or_noise/ thoroughly and scripts/ not at all, so every entry
point in the project could break without a single test turning red.

Importing is enough to catch that class of bug: a missing module, a renamed
function, a changed signature at module scope, a syntax error. Every script
guards its work behind `if __name__ == "__main__"`, so importing one runs its
declarations and nothing else. It does not test that a script WORKS -- the
claim scripts each take minutes and reach the network -- but it does test that
it still exists in a runnable shape, which is what was actually lost.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted(p for p in (ROOT / "scripts").glob("*.py") if not p.name.startswith("_"))

# Scripts that intentionally do not expose main(); none today, but keep the
# exemption explicit rather than weakening the assertion for everyone.
NO_MAIN: set[str] = set()


def _load(path: Path):
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(f"_script_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_there_are_scripts_to_check():
    """A glob that silently matches nothing would make every test below pass."""
    assert len(SCRIPTS) >= 10, f"only found {len(SCRIPTS)} scripts; glob may be wrong"


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_script_imports(path: Path):
    """Catches a deleted or renamed module, a changed signature, a syntax error."""
    _load(path)


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda p: p.name)
def test_script_exposes_main(path: Path):
    if path.name in NO_MAIN:
        pytest.skip("exempt by design")
    mod = _load(path)
    assert hasattr(mod, "main"), f"{path.name} has no main()"
    assert callable(mod.main)


def test_both_claim_modules_coexist():
    """The specific regression: two different things called 'claims'.

    signal_or_noise.claims is the original PDF-assertion registry; signal_or_noise.audit is
    the published-claim harness. They have different Claim dataclasses and must
    not be confused again.
    """
    from signal_or_noise import audit, claims
    assert "doc_value" in claims.Claim.__dataclass_fields__, \
        "signal_or_noise.claims should be the original PDF-assertion registry"
    assert "direction" in audit.Claim.__dataclass_fields__, \
        "signal_or_noise.audit should be the published-claim harness"
    assert set(claims.Claim.__dataclass_fields__) != set(audit.Claim.__dataclass_fields__)


def test_every_signal_or_noise_module_imports():
    """The same gap, one level down: a module nothing imports can still rot."""
    import importlib
    mods = sorted(p.stem for p in (ROOT / "signal_or_noise").glob("*.py")
                  if p.stem != "__init__")
    assert len(mods) >= 15, f"only found {len(mods)} modules"
    for m in mods:
        importlib.import_module(f"signal_or_noise.{m}")
