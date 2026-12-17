"""Pure CSAR coverage and one coherent ordered-chain scorer.

The first ranking component is exact distinct-token coverage over the whole
transcript. All other components break ties only. This is the gap=40 ablation
from evaluation/ablate_csar.py, factored here for production reuse.
"""


def exact_phrase(tokens, positions):
    if not tokens or any(not positions.get(term) for term in tokens):
        return False
    following = [set(positions[term]) for term in tokens[1:]]
    return any(all(start + offset in seen for offset, seen in enumerate(following, 1))
               for start in positions[tokens[0]])


def coherent_order(tokens, positions, max_gaps=40):
    """Return (matched length, adjacent steps, total intervening words)."""
    events = sorted((position, index) for index, term in enumerate(tokens)
                    for position in positions.get(term, ()))
    best = (0, 0, 0)
    for start_index, (first_position, first_query) in enumerate(events):
        states = {(first_query, first_position, 1, 0)}
        if best[0] == 0:
            best = (1, 0, 0)
        for next_index in range(start_index + 1, len(events)):
            position, query_index = events[next_index]
            if position - first_position >= max_gaps + len(tokens):
                break
            following = set()
            for prev_query, prev_position, length, adjacent in states:
                if query_index <= prev_query or position <= prev_position:
                    continue
                new_length = length + 1
                gaps = position - first_position + 1 - new_length
                if gaps > max_gaps:
                    continue
                new_adjacent = adjacent + int(
                    query_index == prev_query + 1 and position == prev_position + 1)
                following.add((query_index, position, new_length, new_adjacent))
                if (new_length, new_adjacent, -gaps) > (best[0], best[1], -best[2]):
                    best = (new_length, new_adjacent, gaps)
            states.update(following)
    return best


def rank_key(query_tokens, positions):
    """Ascending tuple: coverage, exact phrase, coherent order, compactness."""
    unique = list(dict.fromkeys(query_tokens))
    coverage = sum(bool(positions.get(term)) for term in unique)
    phrase = int(exact_phrase(query_tokens, positions))
    length, adjacent, gaps = coherent_order(unique, positions, 40)
    return (-coverage, -phrase, -length, -adjacent, gaps)


def score_number(query_tokens, positions):
    """Exactly encode the tuple in a small integer for scored-search clients."""
    coverage, phrase, length, adjacent, gaps = rank_key(query_tokens, positions)
    coverage, phrase, length, adjacent = -coverage, -phrase, -length, -adjacent
    base = len(set(query_tokens)) + 1
    return (((coverage * 2 + phrase) * base + length) * base + adjacent) * 41 + (40 - gaps)
