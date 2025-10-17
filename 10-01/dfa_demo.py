# dfa_demo.py
from typing import Dict, Tuple, Set

Transition = Dict[Tuple[str, str], str]

def dfa_accepts(trans: Transition, start: str, accepts: Set[str], s: str) -> bool:
    state = start
    for ch in s:
        state = trans[(state, ch)]
    return state in accepts

# Even-1s DFA
trans = {
    ("even","0"): "even", ("even","1"): "odd",
    ("odd","0"):  "odd",  ("odd","1"):  "even",
}

accepts = {"even"}
print({w: dfa_accepts(trans, "even", accepts, w) for w in ["", "0", "1", "110", "1011", "1110"]})
