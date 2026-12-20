"""Conservative English property parsing. Missing/contradictory answers earn no credit."""
import re

PHRASES = {
    'hardness': {0: ['highly deformable', 'soft'], 1: ['moderately deformable', 'moderately hard', 'medium hardness'], 2: ['extremely hard', 'hard', 'rigid']},
    'protrusion': {0: ['no protrusion', 'without protrusion', 'smooth'], 1: ['moderate protrusion', 'moderately protruding'], 2: ['strong protrusion', 'high protrusion']},
    'elasticity': {0: ['no elasticity', 'inelastic'], 1: ['moderate elasticity', 'moderately elastic'], 2: ['strong elasticity', 'high elasticity', 'highly elastic']},
    'friction': {0: ['slight friction', 'low friction'], 1: ['moderate friction', 'medium friction'], 2: ['strong friction', 'high friction']},
}


def score_tfa(generation, reference_ranks):
    if set(reference_ranks) != set(PHRASES) or any(v not in (0, 1, 2) for v in reference_ranks.values()):
        raise ValueError('Reference must contain the four 0/1/2 property ranks')
    text = generation.lower()
    parsed = {}
    for prop, ranks in PHRASES.items():
        matches = []
        # Prefer longer phrases, so "moderately hard" does not also imply level2.
        phrases = sorted([(s, rank) for rank, words in ranks.items() for s in words], key=lambda x: -len(x[0]))
        covered = []
        for phrase, rank in phrases:
            for m in re.finditer(r'\b' + re.escape(phrase) + r'\b', text):
                if any(a <= m.start() and m.end() <= b for a, b in covered): continue
                covered.append(m.span())
                prefix = text[max(0, m.start()-100):m.start()]
                # Look before the complete canonical phrase: "no protrusion"
                # itself means rank0, but "no strong protrusion" negates rank2.
                if re.search(r"\b(?:not|no|never|without|isn't|aren't|wasn't|weren't)\s+"
                             r"(?:(?:at\s+all|very|particularly|really|any|longer|necessarily|especially|so|that|too)\s+)*$", prefix):
                    matches.append(None)
                else: matches.append(rank)
        unique = set(matches)
        parsed[prop] = next(iter(unique)) if len(unique) == 1 and None not in unique else None
    correct = {k: parsed[k] == reference_ranks[k] for k in PHRASES}
    return dict(parsed=parsed, correct_by_property=correct,
                mean_accuracy=sum(correct.values())/4, parse_failed=any(v is None for v in parsed.values()))


def score_selection(generation, expected, choices):
    if not 1 <= expected <= choices: raise ValueError('Invalid reference choice')
    text = generation.lower()
    ordinal = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4}
    found = {v for k, v in ordinal.items() if re.search(r'\b'+k+r'\b', text)}
    # Treat every integer as a candidate, including bare alternatives in
    # "option 2 or 3". Extra numeric explanations are conservatively rejected.
    found |= {int(x) for x in re.findall(r'(?<!\w)[+-]?\d+(?!\w)', text)}
    return found == {expected} and all(1 <= v <= choices for v in found)
