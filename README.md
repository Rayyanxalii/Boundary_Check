# Boundary check

Part of a final year project on AI commentary for cricket. This module reads
the broadcast **scoreboard overlay** of a recorded match with OCR and labels
every delivery as `SIX`, `FOUR` or `NO BOUNDARY`. It uses no trained model: a
boundary is detected from the change in the score (+6 or +7 is a SIX, +4 is a
FOUR), and the overs counter tells which ball it was.

For how the code is organised, see [CODEBASE.md](CODEBASE.md).

## Setup

Python 3.13, in a virtual environment inside this folder. Run every command
from this folder (`boundary_check/`). The package inside has the same name,
so running from the parent folder makes Python find the wrong one.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install opencv-python numpy pyyaml pytest
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install easyocr
```

- PyTorch is the large download (about 200 MB for the CPU build, much more for GPU).
- The first run of EasyOCR downloads its two model files (about 100 MB) into `~/.EasyOCR/`.
- Installing `easyocr` also installs `opencv-python-headless`, which has no
  windows and **does** break the calibration window (checked on this project).
  Always run these two afterwards:
  `.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python-headless opencv-python`
  and `.\.venv\Scripts\python.exe -m pip install opencv-python`. EasyOCR works
  with either.
- Optional: `tqdm` for a progress bar. Without it, progress prints every 10%.
- Optional, as an alternative OCR engine: `pytesseract` plus the Tesseract
  program (on Windows, the UB Mannheim installer). Set `ocr_engine: tesseract`
  in the config.

Check the install:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 1. Run detection (the scoreboard is found automatically)

```powershell
.\.venv\Scripts\python.exe -m boundary_check run --video "../sample videos/4_ball_six.mp4" --out outputs/4ball_auto --first-innings 2 --debug
```

The run has two passes:

1. **Find (once per video, about 1.5 min on CPU).** 40 frames spread across
   the whole video; the bottom 30% of each is OCR'd, and the text that looks
   like a score (`137-6`, `3/145`), stays in one place and only goes up is
   taken as the scoreboard. Only the bottom is searched, because the
   scoreboard is always there. It prints the boxes and saves `scoreboard_found.png`: **check
   that the boxes sit on the score**. The result is saved in
   `scoreboard.json`, so running the same video again skips this pass.
2. **Follow (every second).** One frame per second: crop the found box(es),
   OCR, parse runs, wickets and overs, stabilise, label, and match to balls.

| Option | Meaning |
| --- | --- |
| `--first-innings N` | the innings the video starts in (default 1; the sample video is the chase, so 2) |
| `--start`, `--end` | only process part of the video, e.g. `--start 00:05:00 --end 00:25:00` |
| `--debug` | also write `readings.csv` and every OCR'd crop, to fix OCR problems |
| `--find-again` | search for the scoreboard again instead of reusing `scoreboard.json` |
| `--broadcaster NAME` | skip finding and use boxes calibrated by hand (see 2.) |

Outputs in the `--out` folder:

| File | Contents |
| --- | --- |
| `balls.json`, `balls.csv` | one row per delivery: the input for the commentary module |
| `events.csv` | one row per accepted score change |
| `summary.txt` | SIX and FOUR counts per innings, parse rate, OCR runs, run time, corrections, match situation |
| `situation.json` | the match situation at the start of the video (see 3b.) |
| `players.json` | who faced each ball: the batter's name from the scoreboard (see 3c.) |
| `scoreboard_found.png`, `scoreboard.json` | where the scoreboard was found (automatic mode) |
| `readings.csv` (debug) | what the OCR read every second, raw and parsed, and from which layout |
| `crops/` (debug) | each crop that went through OCR: raw, and as OCR saw it |

## 2. Use it from Python (e.g. from the commentary module)

```python
from boundary_check import detect_boundaries

balls = detect_boundaries("match.mp4", first_innings=2)
for ball in balls:
    if ball["label"] != "NO BOUNDARY":
        print(ball["over"], ball["label"], ball["estimated_ball_time"])
```

It returns one dict per ball, with the same fields as `balls.json` (below).
The command line uses the same code, so both give the same results.

| Option | Meaning |
| --- | --- |
| `first_innings` | the innings the video starts in (default 1) |
| `out_dir` | also write `balls.json`, `balls.csv`, `summary.txt` ... there, and remember the found scoreboard so the next call on the same video skips finding it |
| `start`, `end` | only read part of the video: seconds (`300`) or `"00:05:00"` |
| `find_again`, `debug`, `broadcaster`, `config` | as on the command line |
| `engine` | reuse one OCR engine for many videos (EasyOCR takes seconds to load): `engine = boundary_check.ocr.make_engine(settings)` |
| `progress` | a function for progress messages, e.g. `progress=print` (default: quiet) |
| `settings_overrides` | change some settings for this call only, e.g. `{"sample_every_seconds": 2.0}` to read every 2 s. Checked like the config file (a wrong name or value raises `BoundaryCheckError`). Only in `run_boundary_check()` |

Problems (missing video, bad option, scoreboard not found, OCR not installed)
raise `BoundaryCheckError` with a message that says what to do.
`run_boundary_check(...)` takes the same options and returns everything:
`.balls`, `.summary`, `.scoreboard_source`, `.run` (readings, score events, timings)
`.situation` (the match situation at the start of the video, see 3b.)
and `.players` (who faced each ball, in the same order as `.balls`, see 3c.).

Run it from the project folder, or add the project folder to the commentary
module's Python path so `import boundary_check` works.

## 3. What each ball row contains

One row of `balls.json` from the sample video:

```json
{
  "ball_id": 3, "innings": 2, "over": "19.3", "is_extra_delivery": false,
  "timestamp_sec": 87.0, "timestamp": "00:01:27",
  "estimated_ball_sec": 86.0, "estimated_ball_time": "00:01:26", "window_start_sec": 47.0,
  "score_before": "149-6", "score_after": "155-6",
  "runs_delta": 6, "wickets_delta": 0, "label": "SIX",
  "confidence": 0.689, "flags": [], "notes": ""
}
```

- `over` is the scoreboard's overs value *after* the ball, so the 6th ball of
  over 17 is `17.0`. An extra (wide or no-ball) that does not move the overs
  gets its own row named after the previous ball with a `+`, e.g. `16.3+`.
- **Timing** (seconds from the start of the video file, so the commentary
  module can seek straight to them):
  - `timestamp_sec`: when the scoreboard first *showed* this ball's result.
    The ball happened before this.
  - `window_start_sec`: when the previous ball's result was shown. The ball
    happened after this.
  - `estimated_ball_sec`: the best guess in between, the last moment the
    scoreboard still showed the old score. Scoreboards update a few seconds
    after the ball, and broadcasts cut to a replay (hiding the scoreboard)
    right after a big shot, so the ball is just before this moment. On the
    sample video the shot was 1–4 s from this estimate (3 s on average),
    against 5–12 s from `timestamp_sec`. To show the shot, look from a few
    seconds before `estimated_ball_sec`.
- `flags`: `ambiguous_5` (+5 runs: 5 wides or a four off a no-ball),
  `wicket` (a wicket fell on the same change), `gap` (the scoreboard was
  unreadable for over a minute, so balls may be missing), `merged_events`
  (two score updates landed on one ball; `notes` lists both), `inferred_ball`
  (this end-of-over ball's overs value was never read: the overs went from
  `x.5` straight to `(x+1).1`, so the ball `(x+1).0` certainly happened and was
  added; its score change, if any, is still the one that was read).

## 3b. The match situation (`situation.json`)

Where the match stood when the video started, so the commentary module does
not need it typed in. From the PSL sample clip:

```json
{
  "start_runs": 120, "start_wickets": 5, "start_overs": 19, "start_balls": 0,
  "target": 129, "total_overs": 20, "innings": 2,
  "notes": {"target": "129, from the chase graphic (15 of 17 frames agree)", "...": "..."}
}
```

- **Start score and overs**: just before the first ball in the video, from
  the first ball row (`19.1` → 19 overs, 0 balls bowled; `17.0` → 16.5).
- **Target**: score + runs needed, read from the chase graphic beside the
  scoreboard ("TO WIN · RUNS 9 · BALLS 6", "NEED 19 MORE RUNS FROM 6 BALLS"),
  or a written "TARGET 202". Only frames with a chase word (`TO WIN`, `NEED`,
  `TARGET`, ...) count, so a batter card's "RUNS" is never taken.
- **Total overs**: balls bowled + balls left, or a `/20` after the overs.
- **Innings**: 2 when a target was found; otherwise not known.
- Each sampled frame gives its own answer and the most common one wins, so one
  misread does not count. A value that could not be read is `null`, and
  `notes` says how each value was found.
- No extra OCR in automatic mode: the text comes from the find pass and is
  saved in `scoreboard.json`. With `--broadcaster`, `situation_frames` (8)
  frames are OCR'd for it. `situation_frames: 0` switches it off.

## 3c. Who faced each ball (`players.json`)

Many scoreboards show the two batters with their runs and balls
(`AZAM KHAN 14 12`, `SURYAKUMAR 0 (2)`, `Rizwan 1* (6)`). One frame is OCR'd
between every two balls (the latest second when the score was readable; up to
3 tries, 4 s apart, when another graphic covers the names), and for each ball:

1. **star**: the batter marked `*` (or `"`, a common misread) before the ball faced it;
2. **left the crease**: on a wicket ball, the batter gone from the next frame was out;
3. **numbers changed**: otherwise, the one batter whose numbers changed by the next frame;
4. none of these clear: `striker` is `null` (a wide changes nobody's numbers).

A frame only counts when it shows exactly two batters. Bowler figures (`0-0 (0.2)`,
a dash), labels (`THIS OVER 00`) and chase text (`19 MORE RUNS`) are not batters.
Spellings are merged and tidied (`KHUsHDIL` -> `Khushdil`).

```json
[{"ball_id": 1, "over": "19.1", "striker": "Khushdil", "how": "left the crease",
  "batters": ["Khushdil", "Azam Khan"]}]
```

Results: PSL 3 of 3 right; PAK 3 of 4 named here (all right) and 4 of 4 in the
prototype run. `read_player_names: false` switches it off (`players` is then `None`).

**The bowler**, when the scoreboard shows one (`Willey 0-1 (0.2)`: name, then
wickets-runs (overs) with the overs in brackets), is read from the same frames:
the only bowler shown; or, with two, the one whose figures changed or who is in the
middle of an over (`0.2`); balls of an over without a clear frame get that over's
bowler. In `players.json` as `bowler` and `bowler_how`. PAK: Willey on all 4 balls.

## 4. If the scoreboard is not found: calibrate by hand

For an unusual design that automatic finding gets wrong, draw the boxes once
per scoreboard design and pass `--broadcaster`:

```powershell
.\.venv\Scripts\python.exe tools/calibrate_roi.py --video "../sample videos/4_ball_six.mp4" --at 00:01:39 --broadcaster icc_wt20_2016
```

```powershell
.\.venv\Scripts\python.exe -m boundary_check run --video "../sample videos/4_ball_six.mp4" --broadcaster icc_wt20_2016 --out outputs/4ball --first-innings 2
```

A window shows the frame at `--at` (pick a time when the scoreboard is
visible). Drag a **tight** box around the score digits only (e.g. `137-6`,
with no team name or logo), press ENTER, then do the same for the overs
(`19.3`), or press C if the scoreboard has no overs. The boxes are saved in
`config/broadcasters.yaml`, and check images go to
`outputs/calibration/<broadcaster>/`: `calib_score.png` and `calib_overs.png`
must show only the digits. Add `--manual` to type the boxes as `x y w h`
instead of drawing them.

## 5. Make ground truth and evaluate

1. Open the match's ball-by-ball commentary on ESPNcricinfo or Cricbuzz and
   copy the text of each innings into its own file, e.g.
   `data/truth/match1_inn1.txt`. Do this by hand; do not scrape the sites.
2. Convert it:
   ```powershell
   .\.venv\Scripts\python.exe tools/commentary_to_truth.py --commentary data/truth/match1_inn1.txt data/truth/match1_inn2.txt --out data/truth/match1.csv
   ```
3. Spot-check about 10 rows against the video. The SIX and FOUR counts must
   match the scorecard's 6s and 4s columns, summed over all batters.
4. Evaluate:
   ```powershell
   .\.venv\Scripts\python.exe -m boundary_check evaluate --pred outputs/4ball_auto/balls.csv --truth data/truth/4_ball_six.csv --out outputs/4ball_auto/eval.txt
   ```

The report gives precision, recall and F1 per label, the **macro F1** (the
main score, because plain accuracy looks high when most balls are NO
BOUNDARY), the confusion matrix, and boundary true/false positives and false
negatives in the same format as Table 3 of Guntuboina et al. (2021). Only the
stretch of each innings that both files cover is scored, so a video of part
of a match is not charged for balls it never showed.

`data/truth/4_ball_six.csv` is the ground truth for the sample video (four
SIXes on 19.1 to 19.4 of the 2nd innings).

## Settings (`config/broadcasters.yaml`)

| Setting | Default | What it does |
| --- | --- | --- |
| `sample_every_seconds` | 1.0 | how often a frame is read |
| `ocr_engine` | easyocr | `easyocr` or `tesseract` |
| `ocr_min_confidence` | 0.40 | EasyOCR text below this confidence is dropped |
| `upscale` | 3 | how much each crop is enlarged before OCR |
| `ocr_target_height` | 0 (off) | speed option: enlarge only until the crop is this tall, e.g. 75. On the sample video: 2× faster but misread `137-6` as `137-8` and lost 2 of 4 sixes |
| `ocr_skip_detection` | false | speed option: read the box directly, without EasyOCR's text search. On the sample video: 4× faster but read 0 of 7 test frames correctly |
| `threshold` | otsu | `otsu`, `adaptive` or `none` |
| `min_consistent_readings` | 2 | identical readings needed before a new value is accepted |
| `max_run_jump` | 7 | a bigger jump in runs is treated as an OCR error... |
| `long_gap_seconds` | 60 | ...unless the scoreboard was unreadable for this long |
| `correction_seconds` | 10 | if one rejected value is read this long while the accepted one never shows, the accepted one was a misread and is replaced (0 = off) |
| `crop_change_percent` | 1.0 | OCR is re-run only if more than this % of a box's pixels... |
| `crop_pixel_change` | 40 | ...changed brightness by more than this (0–255); otherwise the last text is reused |
| `ocr_refresh_seconds` | 10 | safety net: OCR runs at least this often anyway (0 = never force) |
| `ball_match_tolerance_seconds` | 10 | max time between a score change and its overs change |
| `find_frames` | 40 | automatic finding: at most this many frames sampled across the video |
| `find_batch_frames` | 10 | automatic finding: look at the frames 10 at a time (each batch spread over the whole video, the next one filling the gaps) and stop as soon as the scoreboard is found. "Found" is the normal test: the score seen in at least 3 frames, in one place, only going up. 0 = all frames at once (the old way) |
| `search_bands` | `[[0.7, 1.0]]` | automatic finding: strips searched, as [top, bottom] shares of the frame height (the bottom 30%; add `[0.0, 0.3]` to also try the top) |
| `situation_frames` | 8 | match situation: frames OCR'd for the chase graphic when the find pass did not run (`--broadcaster`, or an older `scoreboard.json`); 0 = do not read the situation |
| `read_player_names` | true | player names: OCR one frame between every two balls to work out who faced and who bowled each ball (`players.json`); false = off |

Per broadcaster (only for `--broadcaster`): `reference_resolution`, `score_box`, `overs_box` (or `null`),
`score_format` (`runs_first` for `145-3`, `wickets_first` for `3/145`) and
`score_separators`.

## Limitations

1. **+4 is not always a boundary.** Four runs by running, 4 byes or leg byes,
   and overthrows also add 4 and are labelled FOUR.
2. **+5 is ambiguous** (5 wides, or a four off a no-ball), so it is labelled
   NO BOUNDARY and flagged `ambiguous_5`. A four off a no-ball is missed.
3. **Automatic finding needs a score written as `runs-wickets` or
   `wickets/runs`** in the bottom 30% of the frame (`search_bands`). A
   design that splits runs and wickets into separate graphics, or puts the
   score elsewhere, is not found: calibrate it by hand. Up to 3 layouts of one
   scorebar are found. So far it is tested on three designs (see "Tested
   on"); every new design can bring a new kind of look-alike text, so check
   `scoreboard_found.png` on each new tournament. With hand calibration
   (`--broadcaster`), only the calibrated layout is read.
4. **Ball times are estimates from the scoreboard, not from the action.**
   The module never sees the ball itself, only when the score changes.
   `estimated_ball_sec` (the last moment the old score was shown) was 1–4 s
   from the real shot on the sample video, and the true moment is always
   inside `window_start_sec` to `timestamp_sec`. If the scoreboard is hidden
   for a long time around a ball, the estimate is less precise (the window
   still holds). Readings are 1 second apart, so nothing is finer than that.
5. **Score and overs must update within `ball_match_tolerance_seconds`** of
   each other, or balls can be misaligned. Check this in `readings.csv`.
6. **The scoreboard must be visible.** Long stretches without it are flagged `gap`.
7. **A score change seen only in the last second of a video is lost**, because
   a new value needs `min_consistent_readings` matching readings.
8. **A misread that gets accepted blocks the true score until it is
   corrected.** If a wrong value is read twice in a row, it becomes the
   accepted score, and the true scores then look like impossible jumps or
   drops and are rejected. After `correction_seconds` (10 s) of reading the
   same rejected value without ever seeing the accepted one, the accepted value
   is replaced, with no event. A boundary in that window is missed. This
   happened on the sample video: the scorebar sliding in at the start was
   read as `4-6`. `summary.txt` lists every correction.
9. **The OCR cache is tuned on one video.** The spec's cache test (average
   pixel change below 2.0) failed on the noisy sample screen recording: OCR
   ran 153 of 173 seconds. It was replaced by a share-of-pixels test (more
   than 1% of pixels changing by over 40), plus a forced OCR run every
   10 seconds as a safety net. On the sample video, noise measured about
   0.1% and the smallest real digit change 4.6%, and OCR ran 68 times, with
   identical results in half the time. Check `ocr_ran` in `readings.csv` on
   new footage.
10. **Ground truth assumes extras keep the number of the next legal ball** in
    the commentary (a wide between 16.3 and 16.4 is listed as `16.4`), which
    is how ESPNcricinfo and Cricbuzz show them. Check this on your first match.
11. **Continuous video only, not highlights.** A highlights package jumps
    between moments, so the score leaps by many runs at each cut. The module
    treats such a leap as an OCR error and ignores the next clips, until the
    old score has been unseen for `long_gap_seconds` (60 s). Most boundaries in
    highlights are therefore missed. Rarely, a cut where the runs in between
    add up to exactly 4 or 6 is labelled as a boundary. Supporting highlights
    would need a separate mode (treat a cut as a fresh start, and count a
    boundary only when the score and the overs move by one ball together).
12. **The match situation needs a chase graphic for target, total overs and
    innings.** Tested on two designs (PSL: numbers under `RUNS`/`BALLS`; WT20:
    "NEED 19 MORE RUNS FROM 6 BALLS"). Without one, these are `null`, and a
    first-innings video and a chase look the same (`innings` is `null`, not 1).
    A `/20` after the overs is often read without its slash (PAK), so the
    match length is then not found. The start score and overs only need the
    normal scoreboard.

## Tested on

`sample videos/4_ball_six.mp4` (the last over of the WT20 2016 final, a
1328×744 screen recording), run with `--first-innings 2`.

**Automatic finding (no calibration)**, `outputs/4ball_auto/`:
- Found both scorebar layouts (`ENG v WI 137-6 19` in 22 of 40 sampled
  frames, and the shorter `WI 149-6 19.2` in 3), with the overs in the same
  box. It rejected a bowler-figures panel (`0-29 2.2`) that also looks like a
  score.
- `balls.csv`: SIX on 19.1, 19.2, 19.3 and 19.4, macro F1 1.000. One
  correction: the scorebar sliding in at 0–2 s was read as `4-6`, replaced by
  `137-6` at 14 s.
- Time on CPU: about 80 s to find the scoreboard (once), then 86 s to read
  the 2 min 52 s (about 30 min per hour of video). The found box covers score
  and overs together, so each OCR run takes longer than with two tight boxes.

**Hand calibration** (`--broadcaster icc_wt20_2016`), for comparison:
- Where the scoreboard was visible (98 seconds), the score parsed in 99.0% and
  the overs in 98.0% of seconds, all values correct.
- `balls.csv`: SIX on 19.1, 19.2, 19.3 and 19.4. Evaluation: 4 true positives,
  0 false positives, 0 false negatives, macro F1 1.000.
- Run time 30 s for 2 min 52 s of video on CPU (about 10 min per hour of
  video), with OCR run 68 times for the score box and 66 for the overs box.
  With the spec's original cache test it was 57 s and about 155 runs each,
  with the same balls.

This clip has no FOURs, dot balls, extras or innings change.

### Two more scoreboard designs (automatic finding, no calibration)

Both are screen recordings of about 22 minutes of continuous play, run with
`--first-innings 1`. The correct answers were checked in the frames (shot,
ball reaching the rope, umpire's signal) and, for WI vs IND, against the
broadcaster's own "BOUNDARIES" banner.

| Video | Scorebar | Correct | Found | Balls listed | Total time |
| --- | --- | --- | --- | --- | --- |
| `pak_vs_eng.mp4` (3rd T20I, PAK batting, 0.2–4.4 overs) | `PAK 14-0 \| P \| 2.4 /20 \| …`, overs beside the score, written out of 20 | 3 FOUR, 2 SIX | **3 FOUR, 2 SIX** | all 27 legal balls (1.0 inferred), the wide at `3.0+` | 7 min 55 s (17 min/hour) |
| `wi_vs_ind.mp4` (2nd T20I, IND batting, 0.1–4.2 overs) | small overs printed **above** a big `40-2`; bowler panel `McCOY 1-0 (0.1)` | 0 FOUR, 4 SIX, 3 wickets | **0 FOUR, 4 SIX, 3 wickets** | **all 26 legal balls, 0.1–4.2**, every row matching the broadcast scorecard (1.0, 1.1, 1.4 and 4.0 inferred) | 8 min 43 s (20 min/hour) |

(Total time = finding the scoreboard plus reading; the reading part alone
took 6–8 minutes, and varied between runs on the same laptop.)

What the first attempt on these videos got wrong, and was fixed:
- **WI:** the bowler panel was taken as the scoreboard (seen in 32 frames
  against 31 for the team score). Now the biggest text wins among
  candidates seen about as often.
- **PAK:** the overs were not found. OCR returns them as `0.2`, `24` (decimal
  point lost), `1.4 /20` or just `20`. These are now all recognised.
- **WI:** overs printed above the score were not linked; now they are.

How the ball-by-ball list was made complete (details in CODEBASE.md):
- **Small overs text is not always read** (WI shows a completed over as a
  lone digit, which EasyOCR does not detect). When the overs move forward by
  2 to 6 balls, the balls in between certainly happened and are added,
  flagged `inferred_ball`.
- **Runs added step by step** (WI shows `7-1` then `8-1` three seconds later
  for a 2): score changes 6 s apart or less are one ball.
- **A wicket on the first ball of the video**, shown together with the first
  overs value read, is now ball 0.1, not an extra.
- **A score change while the overs were unreadable** goes to the ball whose
  overs changed in that window (PAK 4.0's single).
- **Dot balls** carry the score at the time, including after a correction.

Known weakness seen here:
- **PAK `2-1`:** the broadcaster briefly showed a wicket (probably reversed on
  review) and also rolled the overs back to `0.5`, then showed `2-0` and
  `3-0`. That change is listed as an extra `0.5+` flagged `wicket`.

## Reference

C. Guntuboina, A. Porwal, P. Jain, H. Shingrakhia. *Deep Learning Based
Automated Sports Video Summarization using YOLO.* ELCVIA 20(1):99–116, 2021.
https://doi.org/10.5565/rev/elcvia.1286
