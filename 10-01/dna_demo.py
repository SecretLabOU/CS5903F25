# dna_demo.py

import re

# Motif: promoter-like "TATA[AT]A[AT]"
promoter = re.compile(r".*TATA[AT]A[AT].*")

samples = [
    "ACGTATATAAACTG",   # has promoter-like motif
    "GGCTATAGTTC",      # no match
    "TATATAACG",        # match
]

print({s: bool(promoter.fullmatch(s)) for s in samples})
