# Codebase guide

A feature-by-feature map of the boundary check module: what each part does, how
it works, and which files it lives in. A section is added after every finished
milestone. The full design is in `boundary_check_implementation_spec.md`.

## How the pieces fit

```
video ─▶ sample 1 fps ─▶ crop score/overs boxes ─▶ preprocess ─▶ OCR ─▶ parse
      ─▶ stabiliser (score)  ─▶ score changes ─▶ classify ─▶ ScoreEvents ─┐
      ─▶ stabiliser (overs)  ─▶ overs changes ─▶ BallTicks ───────────────┴▶ align ─▶ balls.csv / .json
```

Status: ✅ built and checked · ⏳ waiting on input

| Stage | File | Status |
| --- | --- | --- |
| Config + CLI | `config.py`, `__main__.py` | ✅ milestone 1 |
| Parse / stabilise / classify / align | `parse.py`, `stabilizer.py`, `classify.py`, `align.py` | ✅ milestone 2 |
| Video sampling, crop boxes, calibration | `video.py`, `roi.py`, `tools/calibrate_roi.py` | ✅ milestone 3 |
| Preprocess + OCR + `--debug` readings | `preprocess.py`, `ocr.py`, `pipeline.py` (reading part), `output.py` (readings.csv) | ✅ milestone 4 (99% parsed where visible) |
| Full pipeline and outputs | `pipeline.py` (`detect()`), `output.py` | ✅ milestone 5 (4/4 sixes on the sample video) |
| Full match run | (no code) | ⏳ milestone 6: needs a full match video |
| Ground truth + evaluation | `tools/commentary_to_truth.py`, `evaluate.py` | ✅ milestone 7 (macro F1 1.000 on the sample video) |
| User guide | `README.md` | ✅ milestone 8 |
| **Automatic scoreboard finding** (no calibration) | `locate.py`, `find.py`, `pipeline.py` (layouts) | ✅ steps 1–2: `run` finds the scoreboard when `--broadcaster` is left out (4/4 sixes on the sample video). ⏳ step 3 needs clips from other tournaments |
| **Python API** for the commentary module | `api.py`, `__init__.py` | ✅ `detect_boundaries(video)` returns one dict per ball; the CLI uses the same code |
| **Ball timing** (when the ball happened) | `stabilizer.py`, `align.py`, `output.py` | ✅ `estimated_ball_sec` + `window_start_sec`; 1–4 s from the real shot on the sample video |
| **Match situation** (start score/overs, target, total overs, innings) | `situation.py`, `find.py`, `api.py`, `output.py` | ✅ `situation.json` + `BoundaryCheckResult.situation`; all values right on the PSL and WT20 chases, nothing invented on PAK/WI |
| **Who faced each ball** (batter names) | `players.py`, `api.py`, `output.py` | ✅ `players.json` + `BoundaryCheckResult.players`; PSL 3/3 right, PAK 3/4 and 4/4 named (all right) |

Results on the sample video are in `README.md` under "Tested on", and the
files are in `outputs/4ball_auto/` (`balls.json`, `balls.csv`, `eval.txt`,
`summary.txt`, `scoreboard_found.png`, `readings.csv`, `crops/`). Output
folders are not in git; a run recreates them.

## Setup

The project uses its own virtual environment on Python 3.13 in `.venv/`.
Installed: `pytest`, `pyyaml`, `opencv-python`, `numpy`, `torch` + `torchvision`
(CPU builds, from the PyTorch CPU index), `easyocr`. EasyOCR's models are in
`~/.EasyOCR/model/`. Installing EasyOCR also adds `opencv-python-headless`,
which breaks the calibration window, so it was removed and `opencv-python`
reinstalled (see README, Setup).
`requirements.txt` no longer lists pandas or scikit-learn: outputs use the
standard `csv`/`json` modules and the metrics are plain Python (see milestones
5 and 7). `pytesseract` and `tqdm` are marked optional there.
Always run commands from `R:\FYP\boundary_check`. The project folder and the
package share the name `boundary_check`, so running from `R:\FYP` makes Python
find the wrong one.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m boundary_check --help
```

---

## Milestone 1: Config loader and CLI

**What:** reads the per-broadcaster settings file and provides the
`python -m boundary_check run | evaluate` commands.

**How:**
- `load_config()` turns the YAML into two typed objects: `Settings` (the
  `default:` block) and one `Broadcaster` per entry. Everything is validated
  once, at load time, so the rest of the code can trust the values.
- Unknown keys raise an error, so a typo like `upscal:` fails loudly instead
  of silently using the default.
- Boxes may be `null` until the calibration tool fills them in. `run` refuses
  to start without a `score_box`.
- The CLI uses `argparse`. `--start`/`--end` accept `HH:MM:SS`, `MM:SS` or
  seconds. `run` and `evaluate` only check their inputs for now.

**Files:**
- `boundary_check/config.py`: `Settings`, `Broadcaster`, `Config`, `load_config()`, `ConfigError`
- `boundary_check/__main__.py`: argument parsing, `cmd_run()`, `cmd_evaluate()`
- `boundary_check/timeutil.py`: `parse_timestamp()` (moved here in milestone 3 so the tools can share it)
- `config/broadcasters.yaml`: the settings themselves
- `requirements.txt`, `.gitignore`, `pytest.ini`

---

## Milestone 2: From readings to labelled balls (no video needed)

### Parsing OCR text (`parse.py`)

**What:** turns raw OCR text such as `"145-3"` and `"16.4"` into values.

**How:**
- `clean_text()` removes whitespace and maps look-alike letters to digits (`O→0`, `l→1`, `S→5`, ...).
- `parse_score()` uses a full-string regex, so `"12-3-0"` and `"1453"` fail.
  It supports `runs_first` (`145-3`) and `wickets_first` (`3/145`), and
  rejects impossible values (more than 10 wickets or 500 runs).
- `parse_overs()` accepts `x.y` with a ball number from 0 to 5. A bare
  `"17"` counts as `17.0` only if the previous value was `16.5`, or was
  already `17.0` (nothing changed), **or if there is no previous value yet**
  (the start of the video). The second case
  was added after the sample video: it starts on a bare `19`, and without the
  rule the first six had no ball to attach to, so the first two sixes were
  merged into one row. Mid-video, a bare number is still rejected, because it
  may be `17.3` with the `.3` lost.
- Anything unclear returns `None`. The parser never guesses.

**Key types:** `Score(runs, wickets)` and `Overs(over, ball)`.
`Overs.balls` is the total legal balls bowled, so "next ball" is simply `+1`.

### Stabiliser (`stabilizer.py`)

**What:** turns noisy per-second readings into a clean list of changes.
One instance tracks the score and another tracks the overs.

**How:**
- A new value is accepted only after `min_consistent_readings` identical
  readings in a row. A one-frame misread never becomes an event.
- A `None` reading (no overlay, a replay, unreadable text) changes nothing,
  and it does not break a run of matching readings either.
- A confirmed value is checked by a **validator**:
  - score: runs and wickets cannot go down, and runs cannot jump by more than `max_run_jump`
  - overs: the counter must move forward by exactly 1 ball
  - a bigger jump is accepted only after a **long gap** and gets the `gap` flag
  - a drop to a low score with 0 wickets in over 0 counts as a **new innings**
    (the counter goes up, no event is emitted)
- The timestamp of a change is when the new value was **first seen**, not when it was confirmed.
- "Long gap" means the stable value hasn't been *seen on screen* for
  `long_gap_seconds`. A score that sits unchanged but visible is not a gap.
- Innings check: each stabiliser is given the other one's latest reading as
  `context`. A score drop counts as a new innings only if the overs read 0.x,
  and an overs drop only if the score is low with 0 wickets. This stops an
  OCR misread such as "14-0" for "145-0" from resetting the innings.

**Key types:** `Stabilizer`, `Change`, `Verdict`, and the factories
`make_score_stabilizer()` / `make_overs_stabilizer()`.

### Classification (`classify.py`)

**What:** labels each score change as `SIX`, `FOUR` or `NO BOUNDARY`.

**How:** `classify_delta(runs_delta, wickets_delta)` applies the table from the spec:

| Change | Label | Flag |
| --- | --- | --- |
| +6, or +7 (six off a no-ball) | SIX | |
| +4 | FOUR | |
| +5 | NO BOUNDARY | `ambiguous_5` |
| any wicket fell | NO BOUNDARY | `wicket` |
| anything else | NO BOUNDARY | |

A change flagged `gap` is always NO BOUNDARY, because it may cover several balls.

**Key types:** `ScoreEvent`, and the constants `SIX`, `FOUR`, `NO_BOUNDARY`, `LABEL_STRENGTH`.

### Alignment (`align.py`)

**What:** builds one row per delivery from score events and over ticks.

**How:**
- Each overs change becomes a `BallTick` (one legal ball). Each one starts as a NO BOUNDARY dot ball.
- Each score event goes to the nearest **free** tick in the same innings within
  `ball_match_tolerance_seconds`.
- If every nearby tick is already taken, the event is merged into the nearest
  one: the stronger label wins, and the row gets the `merged_events` flag and
  a `notes` entry.
- If no tick is nearby, the change came from an extra (wide or no-ball). It
  becomes its own row with `is_extra_delivery=True` and `over` such as `"16.3+"`.
- Without an overs box (`ticks=None`), every score event becomes its own row and dot balls are not listed.
- Rows are sorted by time and numbered with `ball_id = 1..N`.

**Key types:** `BallTick`, `BallRow`, `align()`, `tick_from_change()`.

### Tests

`tests/test_parse.py`, `tests/test_stabilizer.py`, `tests/test_classify.py`
and `tests/test_align.py` (56 tests) cover every case in section 8 of the spec,
plus a few edge cases: no false innings reset, a steady score is not a gap,
and confidence averaging.

---

## Milestone 3: Reading the video and calibrating the boxes

### Frame sampler (`video.py`)

**What:** yields about one frame per second from the full video, as
`(frame_idx, timestamp_sec, frame)`.

**How:**
- It visits every frame with `cap.grab()`, which moves forward without
  decoding the image, and only decodes (`cap.retrieve()`) every `step`-th
  frame, where `step = round(fps × sample_every_seconds)`. Sequential grabbing
  is fast and lands on exactly the right frame. Seeking for every sample would
  be slow and lands inaccurately on many codecs.
- `--start` does one seek (`CAP_PROP_POS_FRAMES`), then reads back where the
  decoder actually landed. `--end` stops the loop.
- Timestamps are `frame_idx / fps`, always counted from the start of the file.
- `read_frame_at()` returns a single frame, for the calibration tool.
- `probe()` returns `VideoInfo` (fps, frame count, size). A video without an
  fps raises `VideoError`, because every timestamp depends on it.

### Crop boxes (`roi.py`)

**What:** cuts the score and overs boxes out of a frame.

**How:**
- `scale_box()` resizes a box drawn at `reference_resolution` to the video's
  real resolution (e.g. boxes drawn on 1080p, used on 720p).
- `crop()` clamps the box to the frame and returns a **copy** of the pixels.
  A box completely outside the frame raises an error that says to recalibrate.
- `video_boxes()` gives both boxes for a broadcaster, already scaled.

### Calibration tool (`tools/calibrate_roi.py`)

**What:** you draw the boxes once per broadcaster, and the tool saves them into
`config/broadcasters.yaml`.

**How:**
- Grabs the frame at `--at`. Small videos are shown enlarged (640 px wide is
  shown ×2) so a tight box is easy to draw. The box is mapped back to real
  pixels, rounding outwards so no digit is cut off (`unzoom_box()`).
- `cv2.selectROI` is used once for the score and once for the overs (C skips the overs).
- With no display, or with `--manual`, the frame is saved as a PNG and you type `x y w h`.
- Saves check images to `outputs/calibration/<broadcaster>/`: `calib_score.png`
  and `calib_overs.png` (the crops), `calib_boxes.png` (the frame with both
  boxes drawn) and `calib_frame.png`.

### Saving boxes without losing comments (`config.py`, `save_broadcaster_boxes()`)

Rewriting the file with PyYAML would delete every comment, so the function edits
the text instead: it replaces only that broadcaster's block, or appends a new
one. It writes a temporary file, reloads it, and replaces the real file only if
the settings and every other broadcaster are unchanged. Re-calibrating keeps
the broadcaster's `score_format` and `score_separators`.

### Tests

- `tests/test_video.py` writes a synthetic clip in which every frame shows its
  own frame number as black and white stripes, then checks that the sampler
  returns exactly the frames it claims to.
- `tests/test_roi.py`, `tests/test_config_save.py` and `tests/test_calibrate.py`
  cover box scaling and clamping, YAML updating and the tool's helpers.
- 78 tests in total (as of the bare-overs change).

---

## Milestone 4: Preprocessing, OCR and debug readings

Status: done. On the sample video, in the 98 seconds where the scorebar is
visible in the calibrated layout, EasyOCR parsed the score in 99.0% and the
overs in 98.0% (target 90%), all values correct. Its one stray misread
(overs `9.2` at 52 s, during a layout change) lasted a single frame, so the
stabiliser ignored it.

### Preprocessing (`preprocess.py`)

**What:** turns a small colour crop into clean black-on-white text for OCR.

**How:** grayscale → enlarge ×`upscale` (cubic) → light blur → threshold
(`otsu`, `adaptive` or `none`) → if the result is mostly black (light text
on a dark bar), invert it → add a 10 px white border. On the sample video this
gives clean digits even when the web player's controls cover the bar (run
with `--debug` to see every preprocessed crop in `crops/`).

### OCR engines and crop cache (`ocr.py`)

**What:** one interface, `read(img) -> (text, confidence)`, with two engines and a cache.

**How:**
- `EasyOcrEngine`: loads the reader once. Uses `readtext` with an allowlist of
  `0123456789-/.`, drops pieces below `ocr_min_confidence`, sorts the pieces
  left to right and joins them.
- `TesseractEngine`: `--psm 7` (one line) with the same allowlist. It needs the
  Tesseract program installed separately. Not tested yet.
- Both are imported only when created (`make_engine()`). If one is missing,
  `OcrError` says exactly how to install it.
- `CachedOcr`: one per box. `read(crop, ts)` converts the crop to grayscale and
  compares it with the crop that was last OCR'd. If no more than
  `crop_change_percent` % (1%) of the pixels changed brightness by more than
  `crop_pixel_change` (40), the cached text is reused. A **safety refresh**
  forces OCR anyway once `ocr_refresh_seconds` (10 s) have passed since the
  last run, so a change the test misses is caught before the next ball.
  Comparing with the last OCR'd crop, not the previous second's, means a slow
  fade still triggers OCR in the end. `refreshes` counts the forced runs, and
  `summary.txt` reports them.

**Why not the spec's test:** the spec reused the text when the *average*
pixel difference was below 2.0. The sample video is a re-encoded screen
recording, so every pixel of an unchanged score wobbles by about 2–3, and OCR
ran 153 of 173 seconds. Noise is "many pixels, small change" and a new digit
is "few pixels, big change". An average mixes the two up; the share test
separates them: in grayscale, noise was about 0.1%, and the smallest real
change 4.6% (overs `19.2` → `19.3`). Result on the sample video: OCR runs
went from about 155 to 68 per box and the run time from 57 s to 30 s, with
an identical `balls.csv`.

### Reading one frame (`pipeline.py`, `ScoreboardReader`) and readings.csv (`output.py`)

**What:** `ScoreboardReader.read()` crops both boxes from one frame, OCRs them
through the cache, and parses each one into a `Reading`.

**How:**
- With `--debug`, it saves the raw and preprocessed crop for every second where
  OCR actually ran (`crops/t00038.00_score.png`, `..._score_raw.png`).
- `write_readings_csv()` writes one row per sampled second: raw text,
  confidence, parsed value, and whether OCR ran or the cache was used.
- (In milestone 4 a function `collect_readings()` drove this loop. Milestone 5
  replaced it with `detect()`.)

### Tests

`tests/test_preprocess.py` and `tests/test_ocr.py` (cache behaviour, the
missing-EasyOCR error). The reading loop is tested in `tests/test_pipeline.py`
(see milestone 5).

---

## Milestone 5: Full pipeline and outputs

Status: done. Real run on the sample video: SIX on 19.1 to 19.4 of innings 2,
evaluated at macro F1 1.000. `EasyOcrEngine` hides two harmless PyTorch
CPU warnings (pinned memory, a deprecated quantisation call) by their exact
message, because in PowerShell they looked like errors.

### `detect()` (`pipeline.py`)

**What:** runs the whole module on one video and returns a `RunResult`
(readings, score events, ball ticks, ball rows, OCR counts, run time).

**How, for every sampled second:**
1. `ScoreboardReader.read()` → a `Reading`. The overs stabiliser's
   `stable_value` (confirmed by several readings) is passed as the previous
   overs value for the bare-number rule.
2. The score goes into the score stabiliser and the overs into the overs
   stabiliser. Each gets the *other* one's latest readable value as `context`,
   so an innings change needs both to agree.
3. An accepted score change → `classify_change()` → `ScoreEvent`. An accepted
   overs change → `tick_from_change()` → `BallTick`.

At the end, `align()` builds the ball rows. `initial_over` (the first stable
overs value) names any extra bowled before the first tick.

- `--first-innings N` starts the innings counter at N. The sample video is
  the chase, so it uses 2. This is threaded through
  `make_score_stabilizer` / `make_overs_stabilizer` (`first_innings`) and
  `align` (`initial_innings`).
- Progress: a `tqdm` bar if tqdm is installed, else a line every 10%
  (`_with_progress()`).

### Outputs (`output.py`)

`write_run_outputs()` writes `balls.json`, `balls.csv` (fields in the spec's
order, `BALL_FIELDS`), `events.csv`, `summary.txt`, and with `--debug`
`readings.csv`. Written with the standard `csv` and `json` modules, so pandas
is not needed. In the CSV, `flags` are joined with `;`.

### CLI

`run` now always writes the outputs and exits with 0. `--debug` adds
`readings.csv` and `crops/`.

### Tests (`tests/test_pipeline.py`)

- A scripted fake engine checks that OCR runs only when a crop changes, plus
  the debug crops and `--start`/`--end`.
- `LevelEngine` reads each box's flat grey level as a known text. A synthetic
  video replays the sample's four-six over, including the hidden-scoreboard
  replays, and the test expects four SIX rows on 19.1 to 19.4 of innings 2,
  with the right scores and timestamps. Also tested: dot balls, no overs box,
  and every output file.

---

## Milestone 6: Full match run

No new code. It needs EasyOCR and a full match video. Run `run` on the whole
match and check that `summary.txt`'s SIX and FOUR counts are close to the
scorecard's 6s and 4s.

---

## Milestone 7: Ground truth and evaluation

### `tools/commentary_to_truth.py`

**What:** turns hand-copied ESPNcricinfo or Cricbuzz commentary (one text file
per innings) into a truth CSV: `innings, over, is_extra, label, text`.

**How:**
- A ball starts at a line beginning with an over number (`16.4`).
- Its result line must read `Bowler to Batter,` (`RESULT_LINE`). The comma
  stops prose such as "2.5 overs to go" from being taken as a ball.
- The upper-case words `SIX` or `FOUR` on the result line give the label.
  Lower-case "four" in the prose is ignored.
- `wide` or `no ball` on the result line marks an extra.
- Newest-first text (ESPNcricinfo) is detected (more steps down than up) and reversed.

### `evaluate.py`

**What:** compares `balls.csv` with a truth CSV and writes a report.

**How:**
- **Matching balls:** the scoreboard shows overs *after* a ball (the 6th ball
  of over 17 is `17.0`), while commentary names the ball (`16.6`). Both become
  "legal balls bowled so far" (102). Extras: scoreboard `16.3+`, and commentary
  lists the same wide as `16.4`, so both become "extra 1 after ball 99".
  This is the key `(innings, balls, extra number)`.
- Only the stretch of each innings that both files cover is scored. A ball
  missing on one side counts as NO BOUNDARY there, so a missed SIX is still a
  false negative.
- Metrics in plain Python, matching scikit-learn's defaults: precision, recall
  and F1 per label, macro average, accuracy, a 3×3 confusion matrix, and
  boundary TP/FP/FN as in Table 3 of the paper. scikit-learn is not needed.
- Without over numbers (no overs box) only the SIX and FOUR totals are compared.
- The report appends the run's `summary.txt` (parse rate, run time) if it
  sits next to `balls.csv`.

### Truth for the sample video

`data/truth/4_ball_six.csv`: four SIXes, 19.1 to 19.4 of the 2nd innings.

### Tests

`tests/test_evaluate.py` (numbering, metrics, extras, shared range, errors,
CLI) and `tests/test_commentary.py` (both commentary layouts, prose traps,
CLI), written with made-up commentary.

---

## Milestone 8: README

`README.md`: setup, calibration, run, outputs, ground truth, evaluation,
settings, and limitations (the spec's list plus what the sample video showed).

---

## Automatic scoreboard finding ("find, then follow")

**Why:** fixed pixel boxes only work for the one scoreboard design they were
drawn on, and every league and tournament has its own. The module should find
the scoreboard by itself. The plan:

| Step | What | Status |
| --- | --- | --- |
| 1 | `locate.py`: from OCR'd text in sampled frames, decide where the score and overs are | ✅ done |
| 2 | OCR the bottom band of ~40 frames, write a check image, use the found boxes in `run` when `--broadcaster` is left out | ✅ done |
| 3 | Test on clips from different tournaments | ⏳ needs 2–3 clips |
| 4 | (Optional) search again if the design changes mid-match | ⏳ |

"Find" runs once per video, because OCR on a whole band takes about 2 s per
frame (about 7 hours for a T20 match if done every second). "Follow" is the
existing fast per-second pipeline on the found boxes.

### Step 1: `locate.py`

**Input:** `FrameText(ts, pieces)` per sampled frame, where each `TextPiece`
is one piece of OCR'd text with its box and confidence. **Output:**
`LocateResult` with one or more `Layout`s (main first): `score_box`, either
`overs_in_score_box=True` (the overs follow the score in the same text, e.g.
`137-6 19.2`) or a separate `overs_box`, plus `score_format` and how often it
was seen.

**How the real scoreboard is told apart from other text:**
1. **Pattern** (`score_candidates()`): two numbers joined by `-` or `/`
   (`137-6`, `3/145`), not part of a longer chain, so bowler figures
   `2.4-0-31-1` don't match. Overs are taken from straight after the score in
   the same piece, or from a separate piece on the same line that has a decimal
   (`16.4`, `16.4 OV`). A bare `19` on its own is too often something else.
2. **Same place** (`_group_by_position()`): candidates from different frames
   are grouped if they are on the same line and their left edge, right edge or
   centre is within one text height. Text keeps one anchor as its digits
   change. Plain overlap was not enough: the sample's two layouts overlap by
   more than half but are 70 px apart.
3. **Behaves like a score** (`_consistency()`): in time order, runs and
   wickets must not go down (at least 80% of steps), except for a new innings.
   The main layout must be seen in at least 3 frames. A score that changes
   beats a static one (e.g. a first-innings total in a chase panel).
4. **Second layouts** (`_agreement()`): another group is kept only if it shows
   the same score as the main one at about the same time (runs within 12,
   wickets within 1). This rejected a bowler-figures panel (`0-29 2.2`) found
   in the real sample video.
5. **Box** (`_final_box()`): the union of the group's boxes, with glitches
   dropped (a box edge more than 2 text heights from the usual one, e.g.
   when OCR merged `WI` into the score), plus a margin of ¼ text height.
   The box never grows into neighbouring text on the left or right, or above
   or below.

**Tested on real EasyOCR output** (bottom 30% of 40 frames of the sample
video, about 80 s on CPU): it found layout A in 22 frames and layout B in
3, `runs_first`, overs in the same box. The crops show the score and overs
cleanly in both layouts.

**Tests:** `tests/test_locate.py`, made-up detections modelled on the real
output: both layouts, distractors, a separate overs piece, `wickets_first`, a
static total, the bowler panel, misreads, a new innings, glitched pieces,
neighbour clipping.

### Step 2: connecting it to `run`

**`find.py` (pass 1, once per video):**
- `sample_times()`: `find_frames` (40) moments spread over the whole video
  (or `--start`/`--end`), the middle of 40 equal slices.
- `strip_text()`: crops a horizontal strip (`search_bands`, bottom 30% first)
  and enlarges it to 720p size if the video is smaller, because OCR finds
  small text badly. It runs `detect()` and maps the boxes back to full-frame
  pixels.
- `find_scoreboard()`: OCRs the strip of every sampled frame, calls
  `locate()`, and tries the next strip in `search_bands` only if nothing was
  found. The default is the bottom 30% only, since the project's scoreboards
  are always at the bottom (the top strip used to be a backup).
- `save_found()` / `load_found()`: `scoreboard.json` in the output folder,
  with the video's path, size and modification time. A later run on the same,
  unchanged file reuses it (`--find-again` forces a new search). Anything
  unreadable just means searching again.
- `write_check_image()`: `scoreboard_found.png`, a frame with each layout's
  box drawn and numbered.

**`ocr.py`:** `EasyOcrEngine.detect()` finds all text in an image. It uses no
allowlist, so team names stay letters instead of turning into digit strings
that look like scores. `read()` now keeps spaces and brackets
(`ALLOWLIST = "0123456789-/.() "`) and joins pieces with a space: in a shared
box the space is what separates `137-6` from `19.2`.

**`parse.py`:** `parse_scorebar()` reads score and overs from one text:
`"137-6 19.2"`, `"145-3 (16.4)"`, and `"149-619.2"` when the space was lost
(only if exactly one split is valid). If the score part doesn't parse, both
are `None`, so a box that caught only `"6 19.2"` is never half-read.
`clean_text()` now also drops brackets.

**`pipeline.py`:** `BoxLayout` describes one layout in this video's pixels
(score box, overs box or `overs_in_score_box`, format). Hand calibration
(`layouts_from_broadcaster`) and automatic finding (`layouts_from_found`)
both become a list of these. `ScoreboardReader.read()` tries the layouts in
order and stops at the first one where score and overs both parse, so the
second layout is only OCR'd when the main one fails (124 s → 86 s on the
sample). `Reading.layout` records which layout gave the reading. `RunResult`
now has `ocr_runs` and `boxes` (all boxes together) and `corrections`.
`detect()` accepts a `Broadcaster` or a list of `BoxLayout`.

**`stabilizer.py`, self-correction (new):** found on the real run. The
scorebar sliding in at 0–2 s was read as `4-6` by the wider auto box, and was
accepted. The real `137-6` was then rejected as a +133 jump until the 60 s
gap rule, and two sixes were lost. Now, if the same rejected value has been
read for `correction_seconds` (10 s) and the accepted value has not been seen
since, the accepted value is replaced (`_should_correct()`). No event is
emitted, so a correction can never become a boundary, and each one is listed
in `summary.txt`. This covers the score and the overs.

**`__main__.py`:** `--broadcaster` is optional. Without it, `_find_or_reuse()`
finds (or reuses) the scoreboard, prints the layouts and writes the check
image. If nothing is found, it says to calibrate by hand. `--find-again` forces
a new search.

**Result on the sample video (no calibration):** both layouts found, SIX on
19.1–19.4, macro F1 1.000, one correction (`4-6` → `137-6`). About 80 s to
find, then 86 s to read (`outputs/4ball_auto/`).

**Tests:** `tests/test_find.py` (sampling, strip coordinates and
enlargement, the top-strip fallback, nothing found, save/reuse/invalidation,
the check image, and the full `run` with no `--broadcaster`: find, then
reuse, then `--find-again`), `parse_scorebar` cases in `tests/test_parse.py`,
shared-box and two-layout runs in `tests/test_pipeline.py`, and
self-correction in `tests/test_stabilizer.py`.

---

## Python API (`api.py`)

**What:** the commentary module can call the boundary check as a function
instead of running the command line and reading files:

```python
from boundary_check import detect_boundaries
balls = detect_boundaries("match.mp4", first_innings=2)   # list of dicts, one per ball
```

**How:**
- `run_boundary_check()` holds the whole run: check the inputs, load the
  settings, create the OCR engine, find (or reuse) the scoreboard, `detect()`,
  and write the outputs if `out_dir` is given. It returns a
  `BoundaryCheckResult` (`balls`, `run`, `scoreboard_source`, `summary`).
  `detect_boundaries()` returns just `.balls`.
- **The CLI's `cmd_run()` now only calls `run_boundary_check(progress=print)`**
  and turns `BoundaryCheckError` into exit code 1, so the command line and
  Python can't drift apart. Pass 1 (`_find_or_reuse`) moved here from
  `__main__.py`.
- Every problem raises `BoundaryCheckError` with a message that says what to do,
  instead of printing and exiting.
- Without `out_dir`, nothing is written: the scoreboard is found on every call
  and there is no check image. With it, the result is exactly the CLI's.
- `engine=` lets a caller reuse one OCR engine for many videos (EasyOCR takes
  seconds to load). `start`/`end` take seconds or `"HH:MM:SS"`.
- `progress=` takes a function for messages, quiet by default.
- `config.DEFAULT_CONFIG_PATH` is the project's config file, used by both.
- `boundary_check/__init__.py` exports `detect_boundaries`, `run_boundary_check`,
  `BoundaryCheckError` and `BoundaryCheckResult`. Heavy libraries (OpenCV, OCR)
  are only imported once a run starts, so `import boundary_check` stays light.

## Ball timing (when the ball actually happened)

**Why:** `timestamp_sec` is when the scoreboard first *showed* the new score,
which can be well after the ball (12 s on the sample's first six, hidden by a
replay). The commentary module needs to know when the ball happened.

**How:**
- `Stabilizer` already tracks `last_accept_ts`, the last time the current
  value was on screen. When a change is accepted, that time goes into the
  new `Change.before_last_seen`: the last moment the *old* value was shown.
  It is carried into `ScoreEvent.before_last_seen` and `BallTick.before_last_seen`.
- `align._add_timing()` gives each `BallRow`:
  - `window_start_sec`: the previous row's `timestamp_sec` (the start of
    reading for the first ball). The ball happened after this.
  - `estimated_ball_sec`: the latest `before_last_seen` of the score and the
    overs, clamped into the window. Scoreboards update a few seconds after
    the ball, and broadcasts cut to a replay right after a big shot, so the
    ball is just before the old score's last sighting.
- `balls.json`/`balls.csv` have three new fields after `timestamp`:
  `estimated_ball_sec`, `estimated_ball_time` (`HH:MM:SS`), `window_start_sec`.

**Checked against the real frames of the sample video** (when each shot was
actually played):

| Ball | Shot | `timestamp_sec` | `estimated_ball_sec` |
| --- | --- | --- | --- |
| 19.1 | ~26 s | 38 (12 s late) | 25 (1 s early) |
| 19.2 | ~42 s | 47 (5 s late) | 46 (4 s late) |
| 19.3 | ~82 s | 87 (5 s late) | 86 (4 s late) |
| 19.4 | ~158 s | 164 (6 s late) | 161 (3 s late) |

The shot was inside the window every time. While the scoreboard stays on
screen it updates about 4–5 s after the shot, so the estimate tends to be a
few seconds late. No fixed correction is applied: four balls are too few to
tune one, and it would have made 19.1 worse.

**Tests:** `tests/test_api.py` (returns dicts with `BALL_FIELDS`, writes nothing
without `out_dir`, writes and reuses with it, `start`/`end` as text or
seconds, clear errors, scoreboard not found, timing on the synthetic video),
plus timing checks in `tests/test_pipeline.py`.

---

## Match situation (`situation.py`)

**Why:** the commentary module needs to know where the match stands when the
video starts: score, overs already bowled, and in a chase the target and the
match length. Until now a person typed these in.

**What:** a `MatchSituation` with `start_runs`, `start_wickets`, `start_overs`,
`start_balls` (balls into the current over), `target`, `total_overs` and
`innings`, each `None` when it could not be read, plus `notes` saying how each
value was found. Returned as `BoundaryCheckResult.situation`, written to
`situation.json`, and listed at the end of `summary.txt`.

**How, start state (`start_state()`):**
- The first ball row's `score_before`, so corrections are already applied (the
  sample's `4-6` misread at 0–2 s does not become the start score).
- Overs from the first row's `over`: the scoreboard shows the overs *after* a
  legal ball, so `19.1` means 19.0 had been bowled, and `17.0` (6th ball of over
  17) means 16.5. An extra `16.3+` uses no ball: 16.3.
- With no ball rows, the first readable score and overs.

**How, chase graphic (`chase_text()`, one frame at a time):**
- Only frames that contain a chase word (`TO WIN`, `NEED`, `REQUIRE`, `TARGET`,
  `FROM`, `WIN BY`) are used, because a batter card ("RUNS 45 BALLS 30") has
  the same labels.
- The number that belongs to `RUNS` / `BALLS` is in the same piece (`13 RUNS`,
  `19 MORE RUNS`), in a number-only piece just **left** of it on the same line
  (WT20: `19` · `MORE RUNS`, within 3 text heights), or just **below** it,
  overlapping it sideways (PSL: `RUNS` over `9`, within 2.5 text heights).
  `TARGET 202` is read directly. Pieces such as `14 12` or `1313` are not
  number-only and never match.
- These rules come from the real EasyOCR output of all four sample videos (see
  `tests/test_situation.py`, which copies it).

**How, the whole video (`match_situation()`):**
- target = the score read in the same second (within 1 s) + runs needed, or a
  written target. Total overs = (legal balls bowled in that second + balls left)
  / 6, kept only if it is a whole number from 1 to 50. A `/20` at the end of the
  overs text (`2.4 /20`) also counts.
- Every frame gives an answer; the most common one wins, and a tie between
  different answers gives `None` (the frames disagree). On the PSL clip 15 of
  17 frames agreed on 129.
- innings is 2 when a target was found (above the start score). Otherwise it is
  `None`: a first-innings video and a chase without a chase graphic look the same.

**Where the text comes from, without extra OCR:**
- The find pass already OCRs the bottom strip of 40 frames. `FindResult.frames`
  now keeps that text, and `save_found()` stores each frame's `ChaseText` in
  `scoreboard.json` (`"chase"`), so a later run reuses it (`load_chase()`).
- Only when there is no find text (calibrated boxes, or a `scoreboard.json`
  from before this change) does `_read_situation()` OCR `situation_frames`
  (8) extra frames, picked among the seconds where the score was readable so
  each pairs with that second's score.
- `situation_frames: 0` switches the whole feature off (`situation` is `None`).

**Results** (the bottom-strip OCR of the find pass; PAK and WI first 3 minutes):

| Video | Start | Target | Total overs | Innings |
| --- | --- | --- | --- | --- |
| PSL 2025 clip (prototype sample) | 120-5 after 19.0 | 129 (15/17 frames) | 20 | 2 |
| `4_ball_six.mp4` | 137-6 after 19.0 | 156 = 137 + 19 (6/7) | 20 | 2 |
| `pak_vs_eng.mp4` | 0-0 after 0.1 | not found | not found (OCR lost the `/`) | not found |
| `wi_vs_ind.mp4` | 0-0 after 0.0 | not found | not found | not found |

All correct; nothing was invented on the two first-innings videos.

**Tests:** `tests/test_situation.py` (18): PSL numbers below labels, WT20 number
left of `MORE RUNS`, a missing number not replaced by a neighbour, same-piece
and written targets, a batter card ignored, far/misaligned numbers, start state
for 19.1 / 17.0 / an extra / no balls, voting, a misread outvoted, a tie, no
score at that moment, `/20`, nothing shown, and the API (result, `situation.json`,
`"chase"` saved in `scoreboard.json`, switched off).

---

## Faster scoreboard search: batches of 10 (`find.py`)

**Why:** OCR on a whole strip is slow (about 2.5 s per frame at 720p), so 40 frames took 86–113 s, the biggest part of a prototype run. On the test videos the scoreboard is visible in about half of all frames, so far fewer are needed to find it.

**How:**
- `batches(times, 10)` splits the 40 sample times into 4 batches. Each batch is spread over the whole video (batch 1 = times 0, 4, 8, …; batch 2 = 1, 5, 9, …, the gaps between batch 1's).
- `find_scoreboard()` OCRs one batch, then runs `locate()` on **all frames so far** (sorted by time). If the scoreboard is found, it stops; otherwise it OCRs the next batch.
- "Found" is `locate()`'s normal test, unchanged: the score in at least 3 frames, in one place, only going up. One sighting is never enough, because a bowler's figures ("McCOY 1-0") look like a score too.
- At most `find_frames` (40) frames, so a video without a scoreboard costs the same as before.
- Setting `find_batch_frames` (10); 0 = all frames at once.

**Expected:** about 25 s instead of 86–113 s when the first batch finds it.

**What may be lost:** fewer frames means fewer chances to see a **rare second scoreboard style** (PSL showed one in 2 of 40 frames) and **fewer votes for the target** (`situation.py`). Seconds shown only in a missed second style read as "scoreboard hidden".

**Status:** 241 tests pass (6 new in `tests/test_find.py`: batch split, stop after batch 1, next batch when not found, 1–2 sightings not enough, 40-frame limit, batch size 0). **Not yet run on the real videos**; that is planned for the prototype's final test.

---

## Settings for one call: `settings_overrides` (`api.py`, `config.py`)

**Why:** the commentary prototype reads the scoreboard every 2 s to halve the reading time, but this module's own default stays at 1 s (the paper's 1 fps), so the CLI and the evaluation results do not change.

**How:**
- `run_boundary_check(..., settings_overrides={"sample_every_seconds": 2.0})` changes settings for that call only.
- `config.with_settings()` puts the changes on top of the loaded settings and checks them with the same `_parse_settings()` as the file, so a misspelt name or a bad value raises a clear error (as `BoundaryCheckError`).

**What 2 s readings change:** every other rule is in seconds, not in readings, so it works the same: 2 identical readings to accept a value (now 2–4 s), 6 s to join step-by-step runs, 10 s to match a score change to its over. One rule did depend on 1 s readings: `situation.py` paired a chase-graphic frame with a score reading at most 1 s away. That limit now grows with the gap between readings (`_reading_near`).

**Risk:** a score shown for less than about 4 s may now be missed (it needs 2 readings). On the test videos every score stayed on screen 5 s or more.

**Tests:** 3 new (2 s readings give the same balls on the synthetic video with half the readings; wrong names/values are rejected; pairing with a 3 s gap). 244 in total. **Not yet run on the real videos.**

---

## Speed experiments (options kept, switched off)

**Why:** automatic mode reads more slowly than hand-drawn boxes, because the
found box holds score and overs together and every OCR call on it costs more.
Two ideas were built and measured on the sample video, reusing the found
scoreboard so only the reading pass was timed:

| Setting | Reading time | Score / overs read (of 173 s) | Result |
| --- | --- | --- | --- |
| A: default (x3, EasyOCR text search) | 187 s | 114 / 112 | 4/4 sixes |
| B: `ocr_target_height: 75` | 95 s | 108 / 94 | 2/4 sixes (`137-6` read as `137-8`) |
| C: `ocr_skip_detection: true` | 49 s | 53 / 4 | 0 sixes |
| B and C together | 53 s | 21 / 8 | nothing detected |

(The same default setting took 86 s on another day: timings on the laptop
vary a lot between runs, but the accuracy differences are clear.)

**What the options do:**
- `ocr_target_height` (`preprocess.enlarge_factor()`): enlarge a crop only
  until it is that tall, never more than `upscale`. Less enlarging means fewer
  pixels for OCR, but on this video the slightly smaller digits were misread.
- `ocr_skip_detection` (`EasyOcrEngine.read()`): call EasyOCR's `recognize()`
  on the whole box instead of `readtext()`, which first searches for text.
  **Why it fails here:** the found box mixes dark-on-white (the score panel)
  and white-on-blue (the overs) text. `readtext()` finds and reads each piece
  separately; read as one line, the half-inverted image is unreadable. Two
  fixes were tried on 7 known frames: the grey image without black-and-white
  conversion (read nothing), and making text dark by contrast with its local
  background (misread, e.g. `737-8`). Both got 0/7, against 7/7 for the default.

**Decision:** both stay in the code but are off by default (`0` and `false`),
so they can be tried on other footage. A design where score and overs sit on
one background colour might suit them better. Searching only the bottom strip
(`search_bands: [[0.7, 1.0]]`) was kept: it doesn't affect accuracy.

**Tests:** `enlarge_factor` and the smaller output in `tests/test_preprocess.py`;
`recognize()` vs `readtext()` with a fake reader in `tests/test_ocr.py`; the
bottom-only default in `tests/test_find.py`.

---

## Second test: two new scoreboard designs

Videos: `pak_vs_eng.mp4` and `wi_vs_ind.mp4`, about 22 min of continuous play
each. Results are in README, "Tested on". The first run found the problems
below; all were fixed, and the second run found every boundary (PAK 3 FOUR +
2 SIX, WI 4 SIX + 3 wickets), with the 4-six video unchanged.

**Debugging method:** the find pass's OCR text for each video was saved once,
then `locate()` was re-run on it offline after every change (seconds instead
of minutes of OCR).

### Fixes in `locate.py`
- **`_choose_main()`, the team score over a bowler panel:** WI's bowler figures
  `McCOY 1-0 (0.1)` look like a score with overs, change steadily, and were
  seen in 32 frames against 31 for the team score. Now: changing candidates
  first; among those seen at least `MAIN_FRAMES_SHARE` (50%) as often as the
  most-seen, the **largest median text height** wins (team score 28 px against
  20 px in WI, 32 against 26 in PAK). `_describe()` now records `height`.
- **`_OVERS_PIECE` matches overs as OCR really returns them:** `0.2`, `0.`,
  `24` (decimal point lost), `1 /20`, `1.4 /20`, `20`. Only the box's position
  comes from these. To keep other numbers out, `OVERS_MAX_GAP_HEIGHTS` went
  from 8 to 4 text heights (the first video's "NEED 19" is about 7 away).
- **`_nearby_overs_piece()` also links overs stacked above or below the
  score** (`_stacked()`, `_vertical_gap()`), as in WI (`4.1` over `40-2`).
- **`_most_common_place()`:** in PAK, when the overs were missed, the `/20`
  next to them was linked instead. Only the overs pieces in the most common
  place now build the overs box.
- **`_split_overlap()` splits stacked boxes top/bottom.** It used to always
  split left/right, which cut WI's score box in half and gave the overs box a
  negative width.
- `_final_box()`: the score now counts as a neighbour of the overs box, so the
  overs box can't grow into it (the `also_own` exception was removed).

### Fixes in `parse.py` (`parse_overs`)
- **The total is dropped:** `2.4 /20`, `2.4/20`, `1 /20`, `2.4 20` (slash
  lost), `1.4 /` (a sliver of the slash). Without a slash, a total is only
  stripped after a decimal number, so a plain `20` is never cut.
- **Decimal point lost (`_dot_lost`):** `24` is read as 2.4 only if the last
  trusted overs were 2.3 or 2.4 (the same or the next ball). With no previous
  value, only a leading zero is accepted (`02` → 0.2). The bare-number rule
  now skips `0X`, which can never mean whole overs.

### WI's lone-digit completed overs: inferring the end-of-over ball
WI shows a completed over as `1`, `2`, … EasyOCR's text search does not find
a single small digit (0 of 20 such crops). Tried on 20 crops: a gentler search
(`text_threshold`/`low_text`) read 9, but some wrongly (`7`); more white space
read 1; cutting the strip of video above the bar read 2; both together read 8.
None is safe enough. The effect was that the next ball (`x.1`) was a jump of
two balls, rejected as a misread for a while, so balls went missing.

**Fix, without better OCR (`inferred_ball`):**
- `overs_validator()` has a new verdict, `Verdict.ACCEPT_INFERRED`, for
  exactly one jump: `x.5` straight to `(x+1).1`. The end-of-over ball between
  them was certainly bowled. Any other two-ball jump (e.g. `1.2` → `1.4`) is
  still rejected. The change is flagged `inferred_ball` (`_VERDICT_FLAGS`).
- `align.ticks_from_change()` turns that one change into two balls:
  `(x+1).0`, flagged `inferred_ball` and placed one sample after `x.5` was
  last on screen (when its result appeared, so a score change on that ball
  matches it), then `(x+1).1`, the ball that was read. The pipeline now uses
  `ticks_from_change()`; `tick_from_change()` still gives one tick.
- Results: PAK now lists all 27 legal balls (1.0 inferred, where it used to
  be a `gap`). WI lists 21 of about 25 (4.0 inferred). WI's other holes are
  not end-of-over cases: the overs were unreadable for over a minute around
  1.0–1.1 (`gap`), and `1.4` was never read, so `1.3` → `1.5` was rejected,
  then fixed by a correction (which adds no ball). Boundaries and wickets
  are unchanged and correct in all three videos.

### Tests
`tests/test_locate.py`: WI-like frames (bowler panel seen more often, overs
stacked above, the score box not cut), PAK-like frames (overs with `/20`, a
lost dot, a misplaced `/20`), and a far-away number that must not be taken as
overs. `tests/test_parse.py`: overs as OCR really reads them.
`tests/test_stabilizer.py`, `tests/test_align.py`, `tests/test_pipeline.py`:
the inferred end-of-over ball (accepted only for `x.5` → `(x+1).1`, two ticks,
a six on the inferred ball, end to end on a synthetic video).

---

## Ball-by-ball accuracy fixes (checked against the WI scorecard)

The WI vs IND `balls.json` had every boundary and wicket right but wrong
ball-by-ball values. You confirmed the broadcast scorecard shows every ball
from 0.1 to 4.2. The causes, found in `readings.csv`, and the fixes:

| Wrong value | Cause | Fix (where) |
| --- | --- | --- |
| The first-ball wicket was an extra `0.1+` | The first overs value read (`0.1`) only became the starting point | `align._with_start_tick()`: if the score changed within the matching window of the first overs value's first sighting (`Stabilizer.first_seen_ts`), that value is a ball too |
| 1.0, 1.1 missing (`gap`) | Overs unreadable for 100 s; 0.5 → 1.2 accepted with no balls in between | `overs_validator()`: after a long gap, a forward jump of 2 to `MAX_INFERRED_BALLS + 1` (6) balls is `ACCEPT_GAP_INFERRED` (flags `gap`, `inferred_ball`) |
| 1.4, 1.5 missing | `1.4` never read; 1.3 → 1.5 rejected, then silently corrected | `Stabilizer(correction_is_progress=_is_progress)`: an overs correction that moves forward 2–6 balls is reported as a Change flagged `inferred_ball`, first seen when the new value appeared |
| Five `1.3+` extras of +1 | The scoreboard adds runs step by step as they are run (`7-1`, `8-1` three seconds later) | `align._group_steps()`: score changes `SCORE_STEP_SECONDS` (6 s) or less apart are one ball |
| `null` scores on dot balls | Dot balls had no score | `align._fill_scores()`: before = after = the score at the time, following silent score corrections (`score_resets`) too |

`ticks_from_change()` now adds every ball between the old and new overs: the
first one sample after the old value was last seen (so a score change on it
matches), the rest spread evenly up to the ball that was read.

**Result on WI:** 26 legal balls, 0.1 to 4.2, no extras, every row matching
the scoreboard (0.1 wicket, 1.4 = +2, 1.5 = +3, …).

**Two more found on PAK in the same check:**
- **A single on 4.0 was an extra `3.5+`:** 3.5 last seen at 1076 s, the
  single at 1093 s, and `4 /20` first read at 1167 s. Matching only looked
  near the first reading. Now `_distance_to_ball()` counts a score change
  inside the window from the old overs' last sighting to the new overs' first
  reading as distance 0. A real wide (20-0 → 21-0 at 867 s) stays an extra,
  because the old overs `3.0` were still seen after it (886 s).
- **Dot balls after the broadcaster's temporary `2-1` showed `2-1`:** the
  correction to `3-0` was silent. `_fill_scores()` now applies score corrections.

**Not fixed (an edge case):** while reviewing the temporary wicket, the
broadcaster also rolled the overs back to `0.5`, so that `2-1` change still
appears as an extra `0.5+`.

**Tests:** `tests/test_align.py` (several missed balls, runs in steps, the
start-of-video ball and its counter-case, dot-ball scores, matching inside the
unread-overs window, a wide that stays an extra, scores after a correction),
`tests/test_stabilizer.py` (a correction that is missed progress, a big
misread still corrected silently).

---

**Tests: 244 in total**, all passing, and none of them needs EasyOCR.

---

## Data

- `R:\FYP\sample videos\4_ball_six.mp4`: the last over of the WT20 2016 final
  (1328×744, 30 fps, 2.9 min), with four sixes in a row: 137-6 → 143-6 → 149-6 →
  155-6 → 161-6, overs 19 → 19.4. The correct output is SIX on balls 19.1, 19.2,
  19.3 and 19.4. It is a screen recording of a web player (played at about
  1.5×), and the player's controls cover the scorebar at about 21 s and 151–157 s.
  - Found automatically (see `outputs/4ball_auto/scoreboard_found.png`). It
    is also calibrated by hand as broadcaster `icc_wt20_2016` in the config,
    kept as an example of the fallback.
  - The scorebar has **two layouts**: A = `ENG v WI 137-6 19` (most of the
    time) and B = `WI 149-6 19.2` (about 23–25 s, 49–51 s and 164–168 s).
    The boxes fit layout A. In layout B the crops read as no score, so those
    seconds are skipped. All four sixes are visible in layout A.
  - At the start the overs show a bare `19`, not `19.0`. `parse_overs()`
    handles this (see milestone 2). `tests/test_align.py` has a test that
    copies this video's scoreboard text second by second and checks for four
    SIX rows on 19.1 to 19.4.
- `data/videos/`: full match videos (ignored by git).
- `data/truth/`: ground-truth CSVs (milestone 7).

---

## Who faced each ball (`players.py`)

**Why:** the commentary said "the batter" every time. Many scoreboards show both
batters with runs and balls, and some mark the one on strike with `*`.

**Real OCR text** (bottom 30% strip): PSL `KHUsHDIL` + `13 13` (separate pieces,
digits sometimes stuck: `1314`); WI `SHREYAS` + `0(5)` stacked over `SURYAKUMAR` +
`0 (2)`, bowlers `JOSEPH` + `0-0 (0.2)` beside them; PAK `Rizwan 1* ()` in one piece,
star sometimes read as `"` (`5" (8)`, `0"*`), and the names are sometimes replaced
by other text ("Commentators: ...", team news); WT20 shows no names.

**One frame** (`batters_in()`): a name (letters, 3+, no word on `NOT_NAMES`) with
batter numbers in the same piece or the nearest piece to its right on the same
line (within 10 text heights). Batter numbers match `_BATTER_NUMBERS` and have no
`-`, `.` or `/` (so bowler figures and scores are out). A number followed by a
label word (`19 MORE RUNS`) is dropped (`_label_after()`). The frame counts only
with exactly two batters.

**Which frames** (`frame_choices()`): for ball k, the readable seconds after ball
k-1's `timestamp_sec` and at most `estimated_ball_sec - 1`; latest first, up to
`TRIES` (3), `TRY_SPACING_SEC` (4) apart; plus one slot within 12 s after the last
ball. Frame k is "before" ball k and "after" ball k-1. `api._read_players()` OCRs
the moments in order and keeps the first frame with two batters.

**Which batter** (`who_faced()`): exactly one starred -> it; wicket and exactly one
gone -> it; exactly one whose number text changed -> it; one gone and none changed
(wicket not on the scoreboard yet) -> it; else `None`.

**Names** (`_tidy_names()`): spellings at least 80% alike (`SequenceMatcher`) are
one batter; the most common spelling, title-cased when mostly capitals.

**Prototype:** `scoreboard_reader.py` copies `striker` to `ScoreTransition.batter`
-> `Event.batter`; the prompt gets `Batter: <name>` and may use only that name; the
name check allows only its words.

**Real runs** (2 s readings): PSL 3/3 right (Khushdil "left the crease", Abbas
"numbers changed" twice). PAK 3/4 named, all right (by "asterisk"); 0.3 had team
news over the names in all 3 tries. In the prototype's run on its 720p copy PAK
got 4/4, all right.

**The bowler** (`bowlers_in()`, `who_bowled()`, `over_of()`, `_same_over_bowler()`): a
name with figures matching `_BOWLER_FIGURES` (wickets-runs (overs), overs in
brackets, the dot may be lost: `0-1 (02)`; wickets <= 10), in the same piece or the
next piece right (`_right_of()`: touching or overlapping by up to half a text
height, as on PAK where the boxes overlap by 1 px; also used for the batters).
Decided from the same frames as the batters: one bowler shown; else exactly one
whose figures changed; else exactly one with an unfinished over (`x.1`-`x.5`).
Then balls of the same over (`over_of()`) without a bowler take that over's single
name. `ball_players()` takes the balls' overs for this. PAK: Willey on all 4 balls
(0.3 by "same over"). Tests: 7 in `tests/test_players.py`, from the real PAK and WI
text.

(A striker's-score step, runs and balls checked against the ball, was built and then
removed for now; a copy is kept outside the project.)

**Tests:** `tests/test_players.py` (16, built from the real text above) and 2 API
tests (`players.json` has one entry per ball; switched off). The two tests that
count the find pass's OCR calls switch name reading off.

