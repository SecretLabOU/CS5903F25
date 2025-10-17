# stream_even_ones.py — O(1) memory stream check
state = "even"
for ch in (c for c in input("binary> ") if c in "01"):
    state = {("even","1"):"odd", ("odd","1"):"even"}.get((state,ch), state)
print("OK" if state=="even" else "NOT OK")
