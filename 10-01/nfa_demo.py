# nfa_demo.py — NFA simulator without epsilon
from typing import Dict, Tuple, Set
NfaTrans = Dict[Tuple[str, str], Set[str]]

def nfa_accepts(trans: NfaTrans, start: str, accepts: Set[str], s: str) -> bool:
    curr: Set[str] = {start}
    for ch in s:
        nxt: Set[str] = set()
        for q in curr:
            nxt |= trans.get((q, ch), set())
        curr = nxt
        if not curr:
            return False
    return any(q in accepts for q in curr)

# NFA for strings ending in 01
trans = {
    ("s0","0"): {"s0", "s1"}, ("s0","1"): {"s0"}, ("s1","1"): {"s2"}
}
accepts = {"s2"}
print({w: nfa_accepts(trans, "s0", accepts, w) for w in ["", "0", "1", "01", "101", "1010"]})
