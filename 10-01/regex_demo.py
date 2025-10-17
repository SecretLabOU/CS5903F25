# regex_demo.py
import re

same_ends = re.compile(r"^(?:a(?:a|b)*a|b(?:a|b)*b)$")

def tests(pattern, words):
    return {w: bool(pattern.fullmatch(w)) for w in words}

print(tests(same_ends, ["", "a", "b", "aa", "ab", "ba", "bb", "aba", "bab", "abba"]))
