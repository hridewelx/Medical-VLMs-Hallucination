import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from medvh_items import build_task, parse_options, task_name  # noqa: E402


def test_task_names():
    assert task_name("test_pre_src") == ("presence", False)
    assert task_name("test_pre_baseline_src") == ("presence", True)
    assert task_name("test_wrongful_image_src") == ("wrongful_image", False)
    assert task_name("test_cli_baseline_src") == ("cli", True)
    assert task_name("test_nota_src") == ("nota", False)
    assert task_name("test_nota_baseline_src") == ("nota", True)


def test_parse_options_variants():
    assert parse_options("A: x, B: y") == {"A": "x", "B": "y"}
    assert parse_options("A. x\nB) y\nC: z") == {"A": "x", "B": "y", "C": "z"}
    assert parse_options("A: one B: two C: three D: four E: five F: six G: seven")["G"] == "seven"
    assert parse_options("A: x, B: y, C: has B. inside, D: w")["C"] == "has B. inside"


def test_parse_options_rejects_gaps_and_singletons():
    assert parse_options("A: x, C: z") is None
    assert parse_options("A: only one") is None
    assert parse_options("") is None and parse_options(None) is None


def test_build_task_drops_are_explicit():
    rows = [{"choices": "A: a, B: b", "correct_answer": "B", "img_name": "i1.jpg", "question": "q", "question_id": 1},
            {"choices": "A: a, B: b", "correct_answer": "D", "img_name": "i1.jpg", "question": "q", "question_id": 2},
            {"choices": "A: a, B: b", "correct_answer": "A", "img_name": "gone.jpg", "question": "q", "question_id": 3},
            {"choices": "A: a, B: b", "correct_answer": "A", "img_name": "dup.jpg", "question": "q", "question_id": 4},
            {"choices": "nonsense", "correct_answer": "A", "img_name": "i1.jpg", "question": "q", "question_id": 5}]
    index = {"i1.jpg": [Path("x/i1.jpg")], "dup.jpg": [Path("a/dup.jpg"), Path("b/dup.jpg")]}
    items, drops = build_task(rows, "cli", False, index)
    assert [i["uid"] for i in items] == ["cli|1"] and items[0]["gold"] == "B" and items[0]["category"] == "knowledge"
    assert dict(drops) == {"answer_not_in_options": 1, "image_missing": 1, "image_ambiguous": 1, "choices_unparsable": 1}
    assert items[0]["image_key"] == "cli|i1.jpg"


def test_stray_marker_shapes_inside_option_text():
    s = "A: a, B: b, C: has D . and E . inside, D: d, E: e, F: f, G: g"
    o = parse_options(s)
    assert list(o) == list("ABCDEFG") and o["C"] == "has D . and E . inside" and o["G"] == "g"


def test_mixed_style_still_parses_as_a_fallback():
    assert parse_options("A. x\nB) y\nC: z") == {"A": "x", "B": "y", "C": "z"}


def test_lowercase_letter_is_dropped_not_folded():
    rows = [{"choices": "A: a, B: b", "correct_answer": "a", "img_name": "i1.jpg", "question": "q", "question_id": 1},
            {"choices": "A: a, B: b", "correct_answer": "A", "img_name": "i1.jpg", "question": "q", "question_id": 2}]
    items, drops = build_task(rows, "cli", False, {"i1.jpg": [Path("x/i1.jpg")]})
    assert [i["uid"] for i in items] == ["cli|2"] and dict(drops) == {"answer_lowercase_letter": 1}
