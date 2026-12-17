"""
Scenario runner for bbn.py

Each scenario overrides any of:
  p_strong  : prior P(CaseStrength = Strong)
  profiles  : {profile_name: (P(convict|Strong), P(convict|Weak))}
  senators  : {senator_name: profile_name}   (move a senator to another profile)
  absent    : {senator_name: (P(votes), P(convict|votes))}

Anything not overridden falls back to the base model.
Add, remove or edit scenarios in the SCENARIOS dict below.

Usage:
  python scenarios.py                   # summary table of all scenarios
  python scenarios.py "Admin firm"      # summary for chosen scenarios
  python scenarios.py --full            # full report (inputs + outputs) for all
  python scenarios.py --full "Weak case"
"""

import sys
from math import ceil
import bbn as m

SCENARIOS = {
    "Baseline": {
        "note": "Original model assumptions",
    },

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

# Snapshot of the base model, taken once at import
BASE_PROFILES = {k: v for k, v in m.PROFILES.items() if not k.startswith("_")}
BASE_PRESENT = dict(m.PRESENT)
BASE_ABSENT = dict(m.ABSENT)
PROFILE_ORDER = ["core_prosecution", "majority_lean", "swing",
                 "presiding", "minority", "duterte_ally"]


def resolve(spec):
    """Turn a scenario spec into the full set of inputs it uses."""
    profiles = dict(BASE_PROFILES)
    for k, v in spec.get("profiles", {}).items():
        if not (0 <= v[0] <= 1 and 0 <= v[1] <= 1):
            raise ValueError(f"Profile {k!r} probabilities must be in [0, 1]")
        profiles[k] = tuple(v)
    present = dict(BASE_PRESENT)
    for sen, prof in spec.get("senators", {}).items():
        if sen not in present:
            raise KeyError(f"Unknown present senator: {sen!r}")
        if prof not in profiles:
            raise KeyError(f"Unknown profile: {prof!r}")
        present[sen] = prof
    absent = dict(BASE_ABSENT)
    for sen, val in spec.get("absent", {}).items():
        if sen not in absent:
            raise KeyError(f"Unknown absent senator: {sen!r}")
        absent[sen] = tuple(val)
    p = spec.get("p_strong", m.P_STRONG)
    if not 0 <= p <= 1:
        raise ValueError("p_strong must be in [0, 1]")
    return {"p_strong": p, "profiles": profiles, "present": present, "absent": absent}


def run_scenario(spec):
    """Run one scenario without leaving changes in the base model."""
    inp = resolve(spec)
    saved = dict(m.PROFILES)
    try:
        m.PROFILES.update(inp["profiles"])
        p = inp["p_strong"]
        total, by_s = m.p_conviction(p, present=inp["present"], absent=inp["absent"])

        dist, base_dist, exp = {}, {}, 0.0
        for s, ps in (("Strong", p), ("Weak", 1 - p)):
            for (n, c), w in m.joint_distribution(s, p, inp["present"], inp["absent"]).items():
                dist[c] = dist.get(c, 0) + ps * w
                base_dist[n] = base_dist.get(n, 0) + ps * w
                exp += ps * w * c
        return {
            "inputs": inp,
            "p_strong": p,
            "p_convict": total,
            "p_convict_strong": by_s["Strong"],
            "p_convict_weak": by_s["Weak"],
            "expected_convict_votes": exp,
            "vote_distribution": dict(sorted(dist.items())),
            "base_distribution": dict(sorted(base_dist.items())),
        }
    finally:
        m.PROFILES.clear()
        m.PROFILES.update(saved)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def _members(present, prof):
    return [s for s, p in present.items() if p == prof]


def report_markdown(name, spec):
    r = run_scenario(spec)
    inp = r["inputs"]
    p = inp["p_strong"]
    chg = "✏️"
    out = [f"### {name}", ""]
    if spec.get("note"):
        out += [f"_{spec['note']}_", ""]

    # Inputs
    out += ["**Inputs**", "",
            f"- P(CaseStrength = Strong): **{p:.2f}**"
            + (f" {chg} (base {m.P_STRONG:.2f})" if p != m.P_STRONG else ""), "",
            "| Profile | P(convict\\|Strong) | P(convict\\|Weak) | Overall | Senators |",
            "|---|---|---|---|---|"]
    order = PROFILE_ORDER + [k for k in inp["profiles"] if k not in PROFILE_ORDER]
    for prof in order:
        mem = _members(inp["present"], prof)
        if not mem:
            continue
        s, w = inp["profiles"][prof]
        flag = f" {chg}" if BASE_PROFILES.get(prof) != (s, w) else ""
        moved = [x for x in mem if BASE_PRESENT[x] != prof]
        names = ", ".join(f"{x} {chg}" if x in moved else x for x in mem)
        out.append(f"| {prof}{flag} | {s:.2f} | {w:.2f} | {p*s + (1-p)*w:.2f} | {names} |")
    out += ["", "| Absent senator | P(votes) | P(convict \\| votes) |", "|---|---|---|"]
    for sen, (pv, pc) in inp["absent"].items():
        flag = f" {chg}" if BASE_ABSENT[sen] != (pv, pc) else ""
        out.append(f"| {sen}{flag} | {pv:.2f} | {pc:.2f} |")

    # Outputs
    out += ["", "**Outputs**", "",
            "| Quantity | Value |", "|---|---|",
            f"| P(Convict \\| Strong) | {r['p_convict_strong']:.3f} |",
            f"| P(Convict \\| Weak) | {r['p_convict_weak']:.3f} |",
            f"| **P(Convict)** | **{r['p_convict']:.3f}** ({r['p_convict']:.1%}) |",
            f"| **P(Acquit)** | **{1 - r['p_convict']:.3f}** ({1 - r['p_convict']:.1%}) |",
            f"| Expected convict votes | {r['expected_convict_votes']:.1f} |"]
    bases = ", ".join(f"{n} voters → need {ceil(2*n/3)} ({w:.1%})"
                      for n, w in r["base_distribution"].items() if w > 0.001)
    out += [f"| Voting base | {bases} |", "",
            "| Convict votes | Probability | |", "|---|---|---|"]
    for c, w in r["vote_distribution"].items():
        if w > 0.005:
            out.append(f"| {c} | {w:.3f} | {'█' * round(w * 60)} |")
    out.append("")
    return "\n".join(out), r


def report_text(name, spec):
    r = run_scenario(spec)
    inp = r["inputs"]
    p = inp["p_strong"]
    lines = ["=" * 64, f"{name}" + (f"  —  {spec['note']}" if spec.get("note") else ""),
             "=" * 64, f"P(Strong) = {p:.2f}", "",
             f"{'Profile':18s} {'|Strong':>8s} {'|Weak':>7s} {'Overall':>8s}  Senators"]
    for prof in PROFILE_ORDER + [k for k in inp["profiles"] if k not in PROFILE_ORDER]:
        mem = _members(inp["present"], prof)
        if mem:
            s, w = inp["profiles"][prof]
            mark = "*" if BASE_PROFILES.get(prof) != (s, w) else " "
            lines.append(f"{prof + mark:18s} {s:8.2f} {w:7.2f} {p*s+(1-p)*w:8.2f}  {', '.join(mem)}")
    lines.append("Absent: " + "; ".join(f"{k} votes {v[0]:.2f}, convict {v[1]:.2f}"
                                       for k, v in inp["absent"].items()))
    lines += ["", f"P(Convict | Strong) = {r['p_convict_strong']:.3f}",
              f"P(Convict | Weak)   = {r['p_convict_weak']:.3f}",
              f"P(Convict)          = {r['p_convict']:.3f}",
              f"P(Acquit)           = {1 - r['p_convict']:.3f}",
              f"E[convict votes]    = {r['expected_convict_votes']:.1f}", "",
              "Convict-vote distribution:"]
    for c, w in r["vote_distribution"].items():
        if w > 0.005:
            lines.append(f"  {c:2d}  {w:.3f}  {'#' * round(w * 60)}")
    lines.append("(* = changed from baseline)\n")
    return "\n".join(lines)


def summary_rows(names):
    rows = []
    for n in names:
        r = run_scenario(SCENARIOS[n])
        rows.append((n, SCENARIOS[n].get("note", ""), r))
    return rows


def main(args):
    full = "--full" in args
    names = [a for a in args if a != "--full"] or list(SCENARIOS)
    for n in names:
        if n not in SCENARIOS:
            sys.exit(f"Unknown scenario {n!r}. Options: {list(SCENARIOS)}")

    print(f"{'Scenario':28s} {'P(Strong)':>9s} {'E[convict]':>10s} {'P(Convict)':>10s}")
    print("-" * 62)
    for n, _, r in summary_rows(names):
        print(f"{n:28s} {r['p_strong']:9.2f} {r['expected_convict_votes']:10.1f} "
              f"{r['p_convict']:10.3f}  {'#' * round(r['p_convict'] * 40)}")
    print(f"\nThreshold with 20 voters: {ceil(2 * 20 / 3)} convict votes\n")
    if full:
        for n in names:
            print(report_text(n, SCENARIOS[n]))


if __name__ == "__main__":
    main(sys.argv[1:])
