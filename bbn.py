r"""
Simple Bayesian Belief Network (BBN) for the Senate verdict on
VP Sara Duterte's impeachment (Article II, unexplained wealth), vote of 17 Dec 2026.

Structure
---------
            [CaseStrength]            [AbsentReturn_k]  (one per sidelined senator)
             /    |     \                     |
      [Vote_1] [Vote_2] ... [Vote_20]   [AbsentVote_k]
             \    |     /                     /
              \   |    /                     /
               [ConvictCount, VotingBase] --
                          |
                      [Verdict]   Convict if ConvictCount >= ceil(2/3 * VotingBase)

- CaseStrength: latent shared node = how persuasive the senators collectively
  find the prosecution's evidence (Strong / Weak). It is what correlates votes.
- Vote_i: each present senator's vote, P(Convict | CaseStrength, profile).
- AbsentReturn_k: whether a sidelined senator actually appears and votes
  (the presiding officer said they could, subject to a Senate decision).
- Verdict: deterministic two-thirds rule on whoever actually votes.

ALL probabilities below are the modeller's assumptions, derived from public
record (2025 archive vote, Sept 2026 threshold vote, bloc membership).
No senator had publicly declared a vote before the verdict. Edit freely.
"""

from math import ceil

# ---------------------------------------------------------------------------
# 1. Root node
# ---------------------------------------------------------------------------
P_STRONG = 0.5  # prior that the senators collectively see the case as strong

# ---------------------------------------------------------------------------
# 2. Profiles -> P(Convict | Strong), P(Convict | Weak)
# ---------------------------------------------------------------------------
PROFILES = {
    # Voted NO on archiving (2025) and YES on lowering threshold (2026)
    "core_prosecution": (0.97, 0.90),
    # Majority bloc; voted YES on lowering threshold but YES/abstain on archiving
    "majority_lean":    (0.88, 0.50),
    # Broke ranks with minority on threshold vote
    "swing":            (0.65, 0.30),
    # Presiding officer; lone NO on lowering threshold
    "presiding":        (0.50, 0.20),
    # Minority bloc that boycotted the threshold vote
    "minority":         (0.06, 0.02),
    # Openly Duterte-allied / petitioned SC against the threshold
    "duterte_ally":     (0.02, 0.01),
}

# The 20 senator-judges counted in the voting base
PRESENT = {
    "Aquino, Bam":            "core_prosecution",
    "Hontiveros, Risa":       "core_prosecution",
    "Pangilinan, Kiko":       "core_prosecution",
    "Sotto, Tito":            "core_prosecution",
    "Gatchalian, Win":        "majority_lean",
    "Zubiri, Migz":           "majority_lean",
    "Ejercito, JV":           "majority_lean",
    "Lapid, Lito":            "majority_lean",
    "Lacson, Panfilo":        "majority_lean",
    "Tulfo, Erwin":           "majority_lean",
    "Tulfo, Raffy":           "majority_lean",
    "Villanueva, Joel":       "majority_lean",
    "Villar, Mark":           "swing",
    "Escudero, Chiz":         "presiding",
    "Cayetano, Alan Peter":   "minority",
    "Cayetano, Pia":          "minority",
    "Marcos, Imee":           "minority",
    "Villar, Camille":        "minority",
    "Go, Bong":               "duterte_ally",
    "Padilla, Robin":         "duterte_ally",
}

# Sidelined senators: (P(actually votes), P(Convict | votes))
ABSENT = {
    "dela Rosa, Bato":     (0.05, 0.01),  # ICC warrant, in hiding
    "Estrada, Jinggoy":    (0.05, 0.20),  # detained; SC denied temporary release
    "Marcoleta, Rodante":  (0.05, 0.02),  # detained
    "Legarda, Loren":      (0.10, 0.40),  # medical leave abroad
}


# ---------------------------------------------------------------------------
# 3. Exact inference (enumerate CaseStrength, DP over votes)
# ---------------------------------------------------------------------------
def joint_distribution(strength, p_strong=P_STRONG, present=PRESENT, absent=ABSENT):
    """Return dict {(base, convicts): prob} conditional on CaseStrength."""
    idx = 0 if strength == "Strong" else 1
    dist = {(0, 0): 1.0}
    for name, prof in present.items():
        p = PROFILES[prof][idx]
        new = {}
        for (n, c), w in dist.items():
            new[(n + 1, c + 1)] = new.get((n + 1, c + 1), 0) + w * p
            new[(n + 1, c)] = new.get((n + 1, c), 0) + w * (1 - p)
        dist = new
    for name, (p_vote, p_conv) in absent.items():
        new = {}
        for (n, c), w in dist.items():
            new[(n, c)] = new.get((n, c), 0) + w * (1 - p_vote)
            new[(n + 1, c + 1)] = new.get((n + 1, c + 1), 0) + w * p_vote * p_conv
            new[(n + 1, c)] = new.get((n + 1, c), 0) + w * p_vote * (1 - p_conv)
        dist = new
    return dist


def p_conviction(p_strong=P_STRONG, present=PRESENT, absent=ABSENT):
    total = 0.0
    by_strength = {}
    for s, ps in (("Strong", p_strong), ("Weak", 1 - p_strong)):
        dist = joint_distribution(s, p_strong, present, absent)
        pc = sum(w for (n, c), w in dist.items() if c >= ceil(2 * n / 3))
        by_strength[s] = pc
        total += ps * pc
    return total, by_strength


def convict_count_distribution(p_strong=P_STRONG):
    out = {}
    for s, ps in (("Strong", p_strong), ("Weak", 1 - p_strong)):
        for (n, c), w in joint_distribution(s).items():
            out[c] = out.get(c, 0) + ps * w
    return dict(sorted(out.items()))


def posterior_strength_given_vote(senator, vote="Convict", p_strong=P_STRONG):
    """Diagnostic reasoning: update CaseStrength after one senator's vote."""
    ps, pw = PROFILES[PRESENT[senator]]
    like_s = ps if vote == "Convict" else 1 - ps
    like_w = pw if vote == "Convict" else 1 - pw
    return p_strong * like_s / (p_strong * like_s + (1 - p_strong) * like_w)


def condition_on(senator, vote):
    """Return a PRESENT dict with one senator's vote fixed (hard evidence)."""
    global PROFILES
    fixed = dict(PRESENT)
    key = f"_fixed_{vote}"
    PROFILES[key] = (1.0, 1.0) if vote == "Convict" else (0.0, 0.0)
    fixed[senator] = key
    return fixed


# ---------------------------------------------------------------------------
# 4. Report
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    total, by_s = p_conviction()
    print("=" * 60)
    print("BBN: Senate verdict on VP Sara Duterte (Article II)")
    print("=" * 60)
    print(f"Voting base if no sidelined senator returns: {len(PRESENT)}  "
          f"-> threshold {ceil(2 * len(PRESENT) / 3)}")
    print(f"\nP(CaseStrength = Strong) prior       : {P_STRONG:.2f}")
    print(f"P(Convict | Strong)                  : {by_s['Strong']:.3f}")
    print(f"P(Convict | Weak)                    : {by_s['Weak']:.3f}")
    print(f"P(Convict)  (marginal)               : {total:.3f}")
    print(f"P(Acquit)   (marginal)               : {1 - total:.3f}")

    print("\nDistribution of 'convict' votes:")
    for c, w in convict_count_distribution().items():
        if w > 0.005:
            print(f"  {c:2d} votes  {w:6.3f}  {'#' * int(w * 100)}")

    print("\nSensitivity to the CaseStrength prior:")
    for p in (0.1, 0.3, 0.5, 0.7, 0.9):
        print(f"  P(Strong)={p:.1f}  ->  P(Convict)={p_conviction(p)[0]:.3f}")

    print("\nWhat-if: one swing vote is known (hard evidence)")
    for sen in ("Villar, Mark", "Escudero, Chiz", "Ejercito, JV"):
        for v in ("Convict", "Acquit"):
            post = posterior_strength_given_vote(sen, v)
            pc, _ = p_conviction(post, present=condition_on(sen, v))
            print(f"  {sen:18s} votes {v:7s} -> P(Strong)={post:.2f}, "
                  f"P(Convict)={pc:.3f}")


# ---------------------------------------------------------------------------
# 5. Live updating: feed in any number of known votes
# ---------------------------------------------------------------------------
def update_with_votes(known, p_strong=P_STRONG):
    """known = {"Senator name": "Convict" | "Acquit", ...}
    Returns (P(Strong | votes), P(Convict | votes))."""
    # Step 1: diagnostic inference -> posterior on CaseStrength
    like_s, like_w = p_strong, 1 - p_strong
    for sen, v in known.items():
        ps, pw = PROFILES[PRESENT[sen]]
        like_s *= ps if v == "Convict" else 1 - ps
        like_w *= pw if v == "Convict" else 1 - pw
    post = like_s / (like_s + like_w)
    # Step 2: clamp known votes, predict the rest with the new belief
    fixed = dict(PRESENT)
    PROFILES["_C"], PROFILES["_A"] = (1.0, 1.0), (0.0, 0.0)
    for sen, v in known.items():
        fixed[sen] = "_C" if v == "Convict" else "_A"
    pc, _ = p_conviction(post, present=fixed)
    return post, pc