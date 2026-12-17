"""
Scenario runner for sara_impeachment_bbn.py

Each scenario overrides any of:
  p_strong  : prior P(CaseStrength = Strong)
  profiles  : {profile_name: (P(convict|Strong), P(convict|Weak))}
  senators  : {senator_name: profile_name}   (move a senator to another profile)
  absent    : {senator_name: (P(votes), P(convict|votes))}

Anything not overridden falls back to the base model.
Add, remove or edit scenarios in the SCENARIOS dict below.

Usage:
  python scenarios.py                 # run all scenarios
  python scenarios.py "Admin firm"    # run one (or several) by name
"""

import sys
from math import ceil
import sara_impeachment_bbn as m

SCENARIOS = {
    "Baseline": {},

    # --- Leaning towards conviction -------------------------------------
    "Admin firm": {
        "note": "Majority bloc holds together on the verdict",
        "profiles": {"majority_lean": (0.97, 0.85)},
    },
    "Admin firm + strong case": {
        "note": "Majority holds and the evidence landed",
        "p_strong": 0.8,
        "profiles": {"majority_lean": (0.97, 0.85)},
    },
    "Swing to convict": {
        "note": "Above, plus Mark Villar and Escudero lean convict",
        "p_strong": 0.8,
        "profiles": {"majority_lean": (0.97, 0.85),
                     "swing": (0.85, 0.60),
                     "presiding": (0.70, 0.40)},
    },
    "Full admin pressure": {
        "note": "Above, plus minority senators each ~25% persuadable",
        "p_strong": 0.8,
        "profiles": {"majority_lean": (0.97, 0.85),
                     "swing": (0.85, 0.60),
                     "presiding": (0.70, 0.40),
                     "minority": (0.25, 0.10)},
    },

    # --- Leaning towards acquittal --------------------------------------
    "Weak case": {
        "note": "Defense was persuasive",
        "p_strong": 0.2,
    },
    "Majority cracks": {
        "note": "Several majority senators treat it as a conscience vote",
        "profiles": {"majority_lean": (0.75, 0.35)},
    },
    "Villar returns to minority": {
        "note": "Mark Villar votes with his bloc on the verdict",
        "senators": {"Villar, Mark": "minority"},
    },

    # --- Turnout --------------------------------------------------------
    "Absent senators show up": {
        "note": "dela Rosa surfaces; Legarda returns (base rises to 21-22)",
        "absent": {"dela Rosa, Bato": (0.6, 0.01),
                   "Legarda, Loren": (0.6, 0.40)},
    },
}


def run_scenario(spec):
    """Run one scenario without touching the base model's globals."""
    saved = dict(m.PROFILES)
    try:
        m.PROFILES.update(spec.get("profiles", {}))
        present = dict(m.PRESENT)
        for sen, prof in spec.get("senators", {}).items():
            if sen not in present:
                raise KeyError(f"Unknown present senator: {sen!r}")
            if prof not in m.PROFILES:
                raise KeyError(f"Unknown profile: {prof!r}")
            present[sen] = prof
        absent = dict(m.ABSENT)
        for sen, val in spec.get("absent", {}).items():
            if sen not in absent:
                raise KeyError(f"Unknown absent senator: {sen!r}")
            absent[sen] = val
        p = spec.get("p_strong", m.P_STRONG)

        total, by_s = m.p_conviction(p, present=present, absent=absent)

        # expected number of convict votes
        exp = 0.0
        for s, ps in (("Strong", p), ("Weak", 1 - p)):
            for (n, c), w in m.joint_distribution(s, p, present, absent).items():
                exp += ps * w * c
        return {"p_strong": p, "p_convict": total, "expected_convict_votes": exp,
                "p_convict_strong": by_s["Strong"], "p_convict_weak": by_s["Weak"]}
    finally:
        m.PROFILES.clear()
        m.PROFILES.update(saved)


def main(names):
    chosen = names or list(SCENARIOS)
    print(f"{'Scenario':28s} {'P(Strong)':>9s} {'E[convict]':>10s} {'P(Convict)':>10s}")
    print("-" * 62)
    for name in chosen:
        if name not in SCENARIOS:
            sys.exit(f"Unknown scenario {name!r}. Options: {list(SCENARIOS)}")
        r = run_scenario(SCENARIOS[name])
        bar = "#" * round(r["p_convict"] * 40)
        print(f"{name:28s} {r['p_strong']:9.2f} {r['expected_convict_votes']:10.1f} "
              f"{r['p_convict']:10.3f}  {bar}")
    print(f"\nThreshold with 20 voters: {ceil(2 * 20 / 3)} convict votes")


if __name__ == "__main__":
    main(sys.argv[1:])
