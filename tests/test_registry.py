"""How a run's score may be used."""
from igt_dict_mt.registry import evidence, write_results


def test_oracle_and_silver_are_marked():
    assert evidence({"condition": "r4_minority_gloss"}) == "oracle"
    assert evidence({"condition": "c3_full_igt", "gloss_sources": {"test": {"gemma": 3}}}) == "silver at test (gemma: 3)"
    assert evidence({"condition": "c7_dict_stems", "gloss_sources": {"train": {"human": 1, "gemma": 2}, "test": {"gold": 3}}}) \
        == "silver in training"
    assert evidence({"condition": "c0_text", "gloss_sources": {"train": {"gold": 1}}}) == ""


def test_links_lead_from_the_table_to_the_runs(tmp_path):
    run = tmp_path / "experiments/runs/g/a_c0_text_s1"
    run.mkdir(parents=True)
    (run / "manifest.yaml").write_text("id: a_c0_text_s1\nstatus: complete\n", encoding="utf-8")
    table = write_results(tmp_path / "experiments/runs", tmp_path / "experiments/RESULTS.md")
    link = table.read_text(encoding="utf-8").split("](")[1].split(")")[0]
    assert (table.parent / link).exists()
