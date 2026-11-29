from boundary_check.config import load_config, save_broadcaster_boxes

CONFIG = """\
default:
  upscale: 3          # keep this comment

broadcasters:
  example_broadcaster:             # rename me
    reference_resolution: [1920, 1080]
    score_box: null                # a comment
    overs_box: null
    score_format: runs_first
    score_separators: "-/"

  sky:
    reference_resolution: [1280, 720]
    score_box: [1, 2, 3, 4]
    overs_box: null
    score_format: wickets_first
    score_separators: "/"
"""


def write(tmp_path, text=CONFIG):
    path = tmp_path / "broadcasters.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_new_broadcaster_is_added_and_comments_survive(tmp_path):
    path = write(tmp_path)
    save_broadcaster_boxes(path, "icc_wt20", (640, 360), (10, 300, 60, 20), (80, 300, 30, 20))

    config = load_config(path)
    b = config.broadcaster("icc_wt20")
    assert b.reference_resolution == (640, 360)
    assert b.score_box == (10, 300, 60, 20)
    assert b.overs_box == (80, 300, 30, 20)
    assert b.score_format == "runs_first"
    assert config.broadcaster("sky").score_box == (1, 2, 3, 4)

    text = path.read_text(encoding="utf-8")
    assert "# keep this comment" in text and "# rename me" in text


def test_existing_broadcaster_is_replaced_and_keeps_its_format(tmp_path):
    path = write(tmp_path)
    save_broadcaster_boxes(path, "sky", (1920, 1080), (100, 200, 50, 20), None)

    config = load_config(path)
    sky = config.broadcaster("sky")
    assert sky.score_box == (100, 200, 50, 20)
    assert sky.reference_resolution == (1920, 1080)
    assert sky.score_format == "wickets_first"   # kept from the old entry
    assert sky.score_separators == "/"
    assert config.broadcaster("example_broadcaster").score_box is None
    assert path.read_text(encoding="utf-8").count("  sky:") == 1


def test_replacing_a_middle_entry_leaves_the_next_one_alone(tmp_path):
    path = write(tmp_path)
    save_broadcaster_boxes(path, "example_broadcaster", (640, 360), (5, 5, 20, 10), None)

    config = load_config(path)
    assert config.broadcaster("example_broadcaster").score_box == (5, 5, 20, 10)
    assert config.broadcaster("sky").score_format == "wickets_first"


def test_file_without_broadcasters_section_gets_one(tmp_path):
    path = write(tmp_path, "default:\n  upscale: 3\n")
    save_broadcaster_boxes(path, "b", (640, 360), (1, 1, 10, 10), None)
    assert load_config(path).broadcaster("b").score_box == (1, 1, 10, 10)


def test_no_temp_file_left_behind(tmp_path):
    path = write(tmp_path)
    save_broadcaster_boxes(path, "x", (640, 360), (1, 1, 10, 10), None)
    assert [p.name for p in tmp_path.iterdir()] == ["broadcasters.yaml"]
