"""Pure tests for the memorization set builder. No pool, no GPU."""
from build_memorization_sets import answer, closed, covariate, heldout_pool, stratified_sample


def row(i, source="PathVQA", ans="yes", img=None):
    return {"pool_id": f"{source}|{i}", "source": source, "qid": str(i),
            "question": "is this tissue normal?", "answer": ans,
            "image_path": img or f"images/{i}.jpeg", "image_sha": f"sha{i}"}


def test_answer_normalisation_and_closed():
    assert answer(row(1, ans=" Yes. ")) == "yes"
    assert closed(row(2, ans="no"))
    assert not closed(row(3, ans="maybe"))
    assert not closed(row(4, ans=""))


def test_heldout_pool_removes_used_images_and_non_closed():
    pool = [row(1, img="images/a.jpeg"), row(2, img="images/b.jpeg"),
            row(3, source="SLAKE", img="images/c.jpeg"), row(4, ans="maybe", img="images/d.jpeg")]
    held = heldout_pool(pool, {"images/a.jpeg"})
    assert [r["pool_id"] for r in held] == ["PathVQA|2"]


def test_stratified_sample_counts_and_is_deterministic():
    rows = [row(i, ans="yes" if i % 2 else "no") for i in range(20)]
    a = stratified_sample(rows, {"yes": 3, "no": 2}, seed=7)
    b = stratified_sample(rows, {"yes": 3, "no": 2}, seed=7)
    assert [r["pool_id"] for r in a] == [r["pool_id"] for r in b]
    assert len(a) == 5
    assert sum(answer(r) == "yes" for r in a) == 3
    assert sum(answer(r) == "no" for r in a) == 2


def test_covariate_counts():
    rows = [row(1, ans="yes", img="images/a.jpeg"), row(2, ans="no", img="images/a.jpeg"),
            row(3, ans="yes", img="images/b.jpeg")]
    c = covariate(rows)
    assert c["n"] == 3 and c["images"] == 2
    assert (c["yes"], c["no"]) == (2, 1)
