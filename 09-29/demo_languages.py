import re
from typing import List

def matches_binary_ending_01(s: str) -> bool:
    """Return True iff s is a binary string that ends with '01'."""
    return re.fullmatch(r'[01]*01', s) is not None

# def enumerate_a_star_b_star(max_total_len: int = 5) -> List[str]:
    # """Enumerate strings in a* b* whose total length <= max_total_len.
    # a* b* = {a^n b^m | n, m >= 0}
    # """
    # out = []
    # for n in range(max_total_len + 1):
        # for m in range(max_total_len - n + 1):
            # out.append('a' * n + 'b' * m)
    # # Sort by length then lexicographically for readability
    # out = sorted(set(out), key=lambda s: (len(s), s))
    # return out

def enumerate_a_n_b_n(max_n: int = 5) -> List[str]:
    """Enumerate strings in {a^n b^n | n >= 0} up to n = max_n."""
    return [('a' * n) + ('b' * n) for n in range(max_n + 1)]

if __name__ == "__main__":
    # tests = ["abc01", "1", "01", "101", "010", "1101", "111"]
    # print("Regex ^[01]*01$ demo:")
    # for t in tests:
        # print(f"{t!r} -> {matches_binary_ending_01(t)}")

    # print("\na* b* up to total length 5:")
    # print(enumerate_a_star_b_star(5))

    print("\na^n b^n up to n=5:")
    print(enumerate_a_n_b_n(5))
