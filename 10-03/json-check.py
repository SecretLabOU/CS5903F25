import json

def is_valid_json(s):
    try:
        json.loads(s)
        return True
    except:
        return False

print(is_valid_json('{"name": "Alice", "age": 30}'))  # True
print(is_valid_json('{"name": "Alice", "age": }'))    # False
