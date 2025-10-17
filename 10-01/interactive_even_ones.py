# interactive_even_ones.py
# DFA: accept binary strings with an even number of 1s

state = "even"
print("DFA demo: Accepts binary strings with an EVEN number of 1s.")
print("Type bits (0/1) one at a time. Press Enter with no input to stop.\n")

while True:
    ch = input("Next bit (0/1, or Enter to stop): ").strip()
    if ch == "":
        break
    if ch not in {"0", "1"}:
        print("Please enter 0 or 1 only.")
        continue
    
    # DFA transition
    if (state, ch) in {("even", "1"), ("odd", "1")}:
        state = "odd" if state == "even" else "even"
    
    print(f"Current state: {state}")

print("\nFinal result:", "ACCEPT ✅" if state == "even" else "REJECT ❌")
