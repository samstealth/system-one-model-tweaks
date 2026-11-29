"""CPU checks of the one-pass prompt and data helpers. No model, no network."""
import json
import random

from innovations.onepass import LETTERS, load_rows, prompt, shuffled


def test_prompt_lists_every_option_with_a_letter():
    p = prompt("Customer message: hi", ["a: x", "b: y", "c: z"])
    assert p.startswith("Situation:\nCustomer message: hi")
    assert "A. a: x\nB. b: y\nC. c: z" in p
    assert p.endswith("Answer:")


def test_shuffled_keeps_the_gold_option():
    rng = random.Random(0)
    row = {"source": "s", "state": "q", "options": [f"o{i}" for i in range(10)], "gold": 7}
    for _ in range(50):
        r = shuffled(row, rng)
        assert sorted(r["options"]) == sorted(row["options"])
        assert r["options"][r["gold"]] == "o7"
    assert len(LETTERS) >= 10


def test_load_rows_samples_per_source(tmp_path):
    f = tmp_path / "rows.jsonl"
    with open(f, "w") as w:
        for s in ("a", "b"):
            for i in range(30):
                w.write(json.dumps({"source": s, "state": str(i), "options": ["x", "y"], "gold": 0}) + "\n")
    rows = load_rows(str(f), per_source=5, seed=1)
    assert len(rows) == 10 and {r["source"] for r in rows} == {"a", "b"}
    assert load_rows(str(f), per_source=5, seed=1) == rows
