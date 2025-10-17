def looks_suspicious(sql):
    return sql.count("'") % 2 != 0 or sql.count("(") != sql.count(")")

tests = [
    "SELECT * FROM users WHERE id=1",
    "SELECT * FROM users WHERE name='Alice'",
    "SELECT * FROM users WHERE name='Alice' OR '1'='1"
]

for t in tests:
    print(t, "=>", "Suspicious" if looks_suspicious(t) else "OK")
