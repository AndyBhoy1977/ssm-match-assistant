"""Builds the course notebooks from one source.

    python course/build_course.py

Writes course/notebooks/ (student versions, exercises blanked out) and
course/solutions/ (complete). Code between '### BEGIN SOLUTION' and
'### END SOLUTION' is replaced in the student version.
"""
from __future__ import annotations

import re
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

SETUP = '''# Setup: finds the project folder so the imports work from anywhere
import sys, pathlib
ROOT = pathlib.Path.cwd()
while not (ROOT / "pipeline").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "course")]
from checks import *
import numpy as np
import pandas as pd'''


def md(s): return ("md", s.strip("\n"))
def code(s): return ("code", s.strip("\n"))


LESSONS: dict[str, list] = {}

# =====================================================================================
LESSONS["00_setup_and_tour"] = [
    md("""
# 00 · Setup and tour

**Course: Build your own GPS + footage match assistant**

Over eight short lessons you'll build, piece by piece, the app in this repository. It reads a raw GPS export, calculates the physical numbers, finds the most intense spells, lines the GPS up with the match video, pulls frames from those moments and asks an AI what was happening.

You'll write the core of each step yourself. After each exercise, a **check** cell tells you whether your answer matches the reference. Every lesson starts from the reference answers to the earlier ones, so a mistake in lesson 2 never breaks lesson 5.

| Lesson | You'll build | The sport-science idea |
|---|---|---|
| 01 | Read a messy GPS export | What's actually in a provider file |
| 02 | Distance, HSR and sprint distance | Why the time between samples matters |
| 03 | Efforts and accelerations | How smoothing changes your accel counts |
| 04 | Data-quality checks | Spotting signal loss and glitches before reporting |
| 05 | Peak intensity periods | Rolling windows vs fixed blocks |
| 06 | Syncing GPS with video | Match clock vs GPS clock vs video time |
| 07 | Adding the AI | Prompts that keep the AI inside your scope of practice |
| 08 | The full app | Putting it together and making it yours |

**You need:** Python 3.10+, the packages in `requirements-course.txt`, and about an hour per lesson. You don't need an API key until lesson 07, and even then it's optional.
"""),
    md("## 1. Check your packages"),
    code('''
import importlib
for pkg in ["pandas", "numpy", "plotly", "streamlit", "anthropic", "imageio_ffmpeg", "PIL", "matplotlib"]:
    try:
        importlib.import_module(pkg)
        print(f"\\u2705  {pkg}")
    except ImportError:
        print(f"\\u274c  {pkg} missing: run  pip install -r requirements-course.txt")
'''),
    md("## 2. Make the sample data\n\nEverything in the course uses a **synthetic** match: realistic 10 Hz GPS for 14 players, a lineup, analyst tags and a test video with the match clock printed on screen. No real player data is used anywhere. This cell creates it if it isn't there yet (about a minute)."),
    code('''
import subprocess, sys, pathlib
ROOT = pathlib.Path.cwd()
while not (ROOT / "pipeline").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
data = ROOT / "sample_data"
if not (data / "sample_gps_10hz.csv").exists() or not (data / "test_match.mp4").exists():
    subprocess.run([sys.executable, str(ROOT / "tools" / "make_sample_data.py")], check=True)
for f in sorted(data.iterdir()):
    print(f"{f.name:28s} {f.stat().st_size / 1e6:6.1f} MB")
'''),
    md("## 3. Look at the raw file\n\nOpen any GPS export in a text editor and it looks something like this. Notice the two metadata lines above the header: real exports often have them, and they break a naive `pd.read_csv`."),
    code('''
with open(data / "sample_gps_10hz.csv") as f:
    for _ in range(6):
        print(f.readline().rstrip())
'''),
    md("""
## 4. What the finished app does

Run this cell to see where you're heading: the full pipeline on the sample match, in about 10 seconds. You'll rebuild each part yourself.
"""),
    code(SETUP + '''
from pipeline.metrics import Settings, analyse
from pipeline.loader import load_lineup, load_events
from pipeline.report import timeline_figure
times = MatchTimes.from_strings(DATE, "19:35:00", "20:22:12", "20:37:30", "21:26:10", "03:48", "55:40")
an = analyse(ref_load(), times, Settings(), load_lineup(LINEUP_FILE), load_events(EVENTS_FILE))
for w in an.warnings:
    print("\\u26a0\\ufe0f ", w)
timeline_figure(an).show()
an.summary
'''),
    md("Ready? Open **01_reading_gps.ipynb**."),
]

# =====================================================================================
LESSONS["01_reading_gps"] = [
    md("""
# 01 · Reading a GPS export

**Why this matters.** Every number you report starts here. Provider exports differ: metadata lines above the header, different column names, speeds in m/s or km/h, dates written day-first or ISO. Get the read wrong and every number after it is wrong, often without any error message.

**By the end you'll have:** a function that turns the raw file into a clean table with three columns: `player`, `t` (timestamp) and `speed` (m/s).
"""),
    code(SETUP),
    md("## Exercise 1 · Find the header row\n\nWrite `find_header_row(path)` that returns the **index** (counting from 0) of the first line that contains the word `Timestamp`."),
    code('''
def find_header_row(path):
    ### BEGIN SOLUTION
    with open(path) as f:
        for i, line in enumerate(f):
            if "Timestamp" in line:
                return i
    return 0
    ### END SOLUTION

check_header_row(find_header_row(GPS_FILE))
'''),
    md("""
## Exercise 2 · Load and tidy

Write `load(path)` that:
1. reads the CSV, skipping the metadata lines (`pd.read_csv(..., skiprows=...)`)
2. keeps only the timestamp, player and speed columns, renamed to `t`, `player`, `speed`, **in that order: `player`, `t`, `speed`**
3. converts `t` to datetimes

⚠️ **Dates trap.** `2026-01-10` is 10 January. Some parsing options read dates day-first and quietly turn it into 1 October. ISO dates (year first) are safe with `format="ISO8601"`.
"""),
    code('''
def load(path):
    ### BEGIN SOLUTION
    df = pd.read_csv(path, skiprows=find_header_row(path))
    df = df.rename(columns={"Timestamp": "t", "Player Name": "player", "Velocity (m/s)": "speed"})
    df["t"] = pd.to_datetime(df["t"], format="ISO8601")
    return df[["player", "t", "speed"]]
    ### END SOLUTION

df = load(GPS_FILE)
check_loaded(df)
df.head()
'''),
    md("## Explore\n\nHow many samples per player, and what's the sample rate? A 10 Hz unit should give a time step of 0.1 s."),
    code('''
print(df.groupby("player").size())
step = df[df.player == "Player 02"]["t"].diff().dt.total_seconds()
print("\\nTypical time step:", step.median(), "s  ->", round(1 / step.median()), "Hz")
'''),
    md("""
## Think about it
- Units record from the warm-up to after full time, and substitutes wear theirs on the bench. That's why we need **match times** and a **lineup** later on.
- Your provider might export km/h. Divide by 3.6 to get m/s.
- In the full app, `pipeline/loader.py` does all this and also auto-detects column names. Have a look once you've finished.

Next: **02_distance_and_speed_zones.ipynb**
"""),
]

# =====================================================================================
LESSONS["02_distance_and_speed_zones"] = [
    md("""
# 02 · Distance and speed zones

**Why this matters.** Distance is speed × time, summed over every sample. The *time* part is where it goes wrong. If you assume every step is exactly 0.1 s, or let a 2-minute signal dropout count as one long step, your totals drift. Here you'll calculate distance properly and see the size of that error.

We'll work on **Player 02, 1st half**.
"""),
    code(SETUP + '''
df = ref_load()                         # reference answer to lesson 01
p2 = df[(df.player == "Player 02") & (df.t >= H1_KO) & (df.t < H1_END)].copy()
print(len(p2), "samples,", p2.t.min(), "to", p2.t.max())
'''),
    md("""
## Exercise 1 · Distance per sample

Write `add_distance(d, max_gap=1.0)` that adds two columns:
- `dt`: seconds since the previous sample (`d["t"].diff().dt.total_seconds()`). The first row has no previous sample, so fill it with the median step. **If a step is longer than `max_gap`, set it to 0**: the unit lost signal, and we don't know what happened in that time.
- `dist`: `speed × dt`, in metres
"""),
    code('''
def add_distance(d, max_gap=1.0):
    d = d.sort_values("t").copy()
    ### BEGIN SOLUTION
    dt = d["t"].diff().dt.total_seconds()
    dt = dt.fillna(dt.median())
    d["dt"] = np.where(dt > max_gap, 0.0, dt)
    d["dist"] = d["speed"] * d["dt"]
    ### END SOLUTION
    return d

p2 = add_distance(p2)
p2.head()
'''),
    md(f"## Exercise 2 · Totals and speed zones\n\nCalculate total distance, **high-speed running** distance (speed ≥ `HSR`, 5.5 m/s) and **sprint** distance (speed ≥ `SPRINT`, 7.0 m/s)."),
    code('''
### BEGIN SOLUTION
total = p2["dist"].sum()
hsr = p2.loc[p2["speed"] >= HSR, "dist"].sum()
sprint = p2.loc[p2["speed"] >= SPRINT, "dist"].sum()
### END SOLUTION
check_distance(total, hsr, sprint)
'''),
    md("""
## See the error you just avoided

Player 07 lost signal for 2.5 minutes in the 1st half. Compare three methods:
1. your gap-aware method
2. assuming every sample is 0.1 s
3. raw `diff()` with no gap rule, which spreads the last speed before the dropout across the whole 150 s

In this synthetic file every sample is exactly 0.1 s apart, so methods 1 and 2 give the same answer. Real exports are messier: units drop or double up individual samples, and some export at a variable rate. Then a fixed step drifts, while `dt` always uses the real time between samples.
"""),
    code('''
p7 = df[(df.player == "Player 07") & (df.t >= H1_KO) & (df.t < H1_END)].copy()
gap_aware = add_distance(p7)["dist"].sum()
fixed_step = (p7["speed"] * 0.1).sum()
no_rule = add_distance(p7, max_gap=1e9)["dist"].sum()
print(f"Gap-aware:      {gap_aware:8,.0f} m")
print(f"Fixed 0.1 s:    {fixed_step:8,.0f} m")
print(f"No gap rule:    {no_rule:8,.0f} m   (+{no_rule - gap_aware:,.0f} m of distance that never happened)")
'''),
    md("""
## Think about it
- Neither method can *recover* the 2.5 minutes. Player 07's real distance is higher than any of these numbers. That's why lesson 04 flags it, so you don't report it as if it were complete.
- **Thresholds are a choice.** 5.5 and 7.0 m/s are common defaults, but many departments use their own bands, including different ones for women's and youth football. Every function takes the threshold as an input for that reason.

Next: **03_efforts_and_accelerations.ipynb**
"""),
]

# =====================================================================================
LESSONS["03_efforts_and_accelerations"] = [
    md("""
# 03 · Efforts and accelerations

**Why this matters.** Distance in a zone isn't the same as the *number of efforts*. One 6-second sprint and six 1-second blips can cover similar distance but mean very different things. Accelerations depend heavily on how you process the speed signal: change the smoothing and the count changes, sometimes a lot. That's why you should always report your method.
"""),
    code(SETUP + '''
p2 = ref_add_distance(ref_half(ref_load(), "Player 02", 1))   # reference answer to lesson 02
'''),
    md("""
## Exercise 1 · Count efforts

Write `count_efforts(d, column, threshold, min_duration)` that counts **runs of consecutive samples** where `d[column] >= threshold`, keeping only runs that last at least `min_duration` seconds (add up `dt` within the run).

**Tip:** give each run its own number with `(above != above.shift()).cumsum()`. Every time the True/False value changes, the counter goes up.
"""),
    code('''
def count_efforts(d, column, threshold, min_duration=1.0):
    ### BEGIN SOLUTION
    above = d[column] >= threshold
    run_id = (above != above.shift()).cumsum()
    durations = d.loc[above].groupby(run_id[above])["dt"].sum()
    return int((durations >= min_duration).sum())
    ### END SOLUTION

n_sprints = count_efforts(p2, "speed", SPRINT, 1.0)
n_hsr = count_efforts(p2, "speed", HSR, 1.0)
check_efforts(n_sprints, n_hsr)
'''),
    md("""
## Exercise 2 · Accelerations

1. Smooth the speed with a centred rolling mean over `window` samples (5 samples = 0.5 s at 10 Hz).
2. Acceleration = change in smoothed speed ÷ `dt`.
3. Count efforts of at least **3 m/s²** lasting at least **0.5 s**.
"""),
    code('''
def add_accel(d, window=5):
    d = d.copy()
    ### BEGIN SOLUTION
    smooth = d["speed"].rolling(window, center=True, min_periods=1).mean()
    d["acc"] = (smooth.diff() / d["dt"].replace(0, np.nan)).fillna(0)
    ### END SOLUTION
    return d

p2 = add_accel(p2, window=5)
check_accels(count_efforts(p2, "acc", 3.0, 0.5), window=5)
'''),
    md("## See how much smoothing matters\n\nSame player, same half, same threshold. Only the smoothing window changes:"),
    code('''
for w in [1, 3, 5, 10, 20]:
    n = count_efforts(add_accel(p2, w), "acc", 3.0, 0.5)
    print(f"smoothing {w:2d} samples ({w / 10:.1f} s): {n:3d} accelerations")
'''),
    md("""
## Think about it
- Look at the pattern. With no smoothing, sensor noise makes acceleration jump up and down, which breaks real efforts into fragments too short to count. With a shorter minimum duration, the same noise would count as extra efforts instead. Heavy smoothing flattens real efforts until none are left. **The count depends on your method.**
- Provider software applies its own filter, so your counts won't exactly match theirs. Pick one method, report it, and don't compare counts calculated in different ways.
- For decelerations, count `-acc >= 3.0` (or add a column for negative acceleration).
- Count sprint efforts from the raw speed. If you smooth heavily first, short efforts disappear.

Next: **04_data_quality.ipynb**
"""),
]

# =====================================================================================
LESSONS["04_data_quality"] = [
    md("""
# 04 · Data-quality checks

**Why this matters.** A missing unit, a dropout under a stand roof or a speed spike from a bad satellite fix will quietly change your report. The fix is to check *before* interpreting. In the app, these flags are also passed to the AI, so it won't build a story on numbers you can't trust.

The sample match has two planted problems. Your job is to find them automatically.
"""),
    code(SETUP + '''
df = ref_load()
'''),
    md(f"""
## Exercise · Quality table

Write `quality(df)` that returns one row per player with:
- `coverage_pct`: seconds of usable data (steps ≤ `MAX_GAP`) ÷ total match seconds × 100. **Work out each half separately**, so half-time isn't counted as a gap.
- `longest_gap_s`: the longest step between samples within either half
- `glitch_samples`: samples faster than `MAX_PLAUSIBLE` (10.5 m/s, faster than any player can run)
- `flag`: True if coverage < 95%, a gap > 30 s, or any glitch

Match times: `H1_KO`, `H1_END`, `H2_KO`, `H2_END`. Fill the first step in each half with 0.1.
"""),
    code('''
def quality(df):
    rows = []
    expected = (H1_END - H1_KO).total_seconds() + (H2_END - H2_KO).total_seconds()
    for player, g in df.groupby("player"):
        ### BEGIN SOLUTION
        covered, longest, glitches = 0.0, 0.0, 0
        for ko, end in [(H1_KO, H1_END), (H2_KO, H2_END)]:
            h = g[(g.t >= ko) & (g.t < end)].sort_values("t")
            dt = h["t"].diff().dt.total_seconds().fillna(0.1)
            covered += dt[dt <= MAX_GAP].sum()
            longest = max(longest, dt.max())
            glitches += int((h["speed"] > MAX_PLAUSIBLE).sum())
        rows.append({"player": player,
                     "coverage_pct": round(100 * covered / expected, 1),
                     "longest_gap_s": round(longest, 1),
                     "glitch_samples": glitches})
        ### END SOLUTION
    q = pd.DataFrame(rows)
    q["flag"] = (q.coverage_pct < 95) | (q.longest_gap_s > 30) | (q.glitch_samples > 0)
    return q

q = quality(df)
check_quality(q)
q
'''),
    md("## See the problems"),
    code('''
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(13, 3.5))
p7 = df[(df.player == "Player 07") & (df.t >= H1_KO) & (df.t < H1_END)]
ax[0].plot(p7.t, p7.speed, lw=0.4, color="#C9A24A"); ax[0].set_title("Player 07, 1st half: the gap is the dropout")
p10 = df[(df.player == "Player 10") & (df.t >= H1_KO) & (df.t < H2_END)]
ax[1].plot(p10.t, p10.speed, lw=0.4, color="#C9A24A"); ax[1].axhline(MAX_PLAUSIBLE, ls="--", color="grey")
ax[1].set_title("Player 10: spikes above 10.5 m/s are glitches")
for a in ax: a.set_ylabel("m/s")
plt.tight_layout(); plt.show()
'''),
    md("""
## Think about it
- **What to do with a glitch:** the app removes it and fills in the gap from the samples either side (up to 1 s). Always check the max speed before reporting it.
- **What to do with a dropout:** nothing can recover it. Report the number, but flag it as under-reported, and leave that player out of team comparisons.
- **Team totals across matches** (like "total distance vs Ukraine vs China") depend on how many units worked each game. Compare per-player averages, or the same group of players, rather than raw team totals.

Next: **05_peak_intensity.ipynb**
"""),
]

# =====================================================================================
LESSONS["05_peak_intensity"] = [
    md("""
# 05 · Peak intensity periods

**Why this matters.** Whole-match averages hide the hardest moments, and those moments are what training needs to prepare players for. *How* you look for the peak matters. Fixed blocks (0-3 min, 3-6 min, …) can split an intense spell across two blocks and under-read it. A **rolling** window checks every possible 3-minute stretch.

Then you'll find the team's top spells: the moments the app sends to the video and the AI.
"""),
    code(SETUP + '''
H2_LEN = (H2_END - H2_KO).total_seconds()
p2 = ref_half(ref_load(), "Player 02", 2)
'''),
    md("""
## Exercise 1 · Distance per second

Turn the samples into one number per second of the half: metres covered in second 0, second 1, and so on.
1. Use `ref_add_distance(p2)` for the gap-aware `dist`.
2. Work out whole seconds since kick-off: `(t - H2_KO).dt.total_seconds().astype(int)`.
3. `np.bincount(seconds, weights=dist, minlength=int(H2_LEN) + 1)` adds up the distance for each second.
"""),
    code('''
def per_second(d, ko, half_len):
    ### BEGIN SOLUTION
    d = ref_add_distance(d)
    sec = (d["t"] - ko).dt.total_seconds().astype(int).clip(0, int(half_len))
    return np.bincount(sec, weights=d["dist"], minlength=int(half_len) + 1)
    ### END SOLUTION

ps = per_second(p2, H2_KO, H2_LEN)
check_per_second(ps)
'''),
    md("""
## Exercise 2 · Rolling vs fixed 3-minute peak

- **Rolling:** the sum over every 180-second stretch is `np.convolve(ps, np.ones(180), "valid")`. Take the max and divide by 3 for m/min.
- **Fixed:** cut `ps` into back-to-back 180-second blocks (drop the leftover at the end), sum each, take the max, divide by 3.
"""),
    code('''
### BEGIN SOLUTION
rolling = np.convolve(ps, np.ones(180), "valid")
rolling_peak = rolling.max() / 3
blocks = len(ps) // 180
fixed_peak = ps[: blocks * 180].reshape(blocks, 180).sum(axis=1).max() / 3
### END SOLUTION
check_peaks(rolling_peak, fixed_peak)
'''),
    md("""
## Exercise 3 · Top non-overlapping spells

The highest rolling values bunch together: if 58:00 is the peak, 58:01 is nearly as high. To find *different* spells, write `top_windows(values, window, n)`:
1. Pick the index with the highest value.
2. Ignore any index within `window` of one you've already picked.
3. Repeat until you have `n` (or run out).

Return the list of start indices.
"""),
    code('''
def top_windows(values, window, n):
    ### BEGIN SOLUTION
    order = np.argsort(values)[::-1]
    picked = []
    for i in order:
        if all(abs(int(i) - j) >= window for j in picked):
            picked.append(int(i))
        if len(picked) == n:
            break
    return picked
    ### END SOLUTION

check_top_windows(top_windows)
'''),
    md("## Apply it to Player 02's 2nd half"),
    code('''
import matplotlib.pyplot as plt
starts = top_windows(rolling, 180, 3)
minute = np.arange(len(rolling)) / 60 + 45 + 1.5   # window midpoint on the match clock
plt.figure(figsize=(12, 3.5))
plt.plot(minute, rolling / 3, color="#C9A24A", lw=1.5)
for s in starts:
    plt.axvspan(45 + s / 60, 45 + (s + 180) / 60, color="#C9A24A", alpha=0.2)
    print(f"Spell starting {MatchTimes.clock_label(2, s)}: {rolling[s] / 3:.0f} m/min")
plt.xlabel("Match minute"); plt.ylabel("m/min (rolling 3-min)"); plt.title("Player 02, 2nd half")
plt.show()
'''),
    md("""
## Think about it
- The app does the same thing for the **team**: average metres per second across outfield players with data, then a rolling window and `top_windows`. The sample match has spells planted at 12', 38', 58' and 82'. Did Player 02's peaks line up with them?
- 1-, 3- and 5-minute windows answer different questions. Short windows capture repeated high-intensity bursts; longer ones capture sustained pressure.

Next: **06_syncing_video.ipynb**
"""),
]

# =====================================================================================
LESSONS["06_syncing_video"] = [
    md("""
# 06 · Syncing GPS with video

**Why this matters.** Three clocks are involved:
- the **GPS clock** (time of day in the file, e.g. 20:37:30)
- the **match clock** (what the scoreboard shows, e.g. 58:20; the 2nd half always starts at 45:00)
- the **video time** (how far into the file you are, e.g. 1:05:10)

Video files rarely start at kick-off, and half-time is often cut short. So you anchor **each half separately**, at its kick-off. Once that's done, any GPS moment maps to an exact point in the video.
"""),
    code(SETUP + '''
print(f"1st-half kick-off is at {V_H1} s into the video ({V_H1 // 60}:{V_H1 % 60:02d})")
print(f"2nd-half kick-off is at {V_H2} s into the video ({V_H2 // 60}:{V_H2 % 60:02d})")
'''),
    md("## Exercise 1 · Video time\n\n`sec` is seconds since that half's kick-off. Return the matching video time in seconds."),
    code('''
def video_time(half, sec):
    ### BEGIN SOLUTION
    return (V_H1 if half == 1 else V_H2) + sec
    ### END SOLUTION

check_video_time(video_time)
'''),
    md("## Exercise 2 · Match clock label\n\nReturn the scoreboard label, e.g. `clock_label(1, 766)` → `'1H 12:46'` and `clock_label(2, 943)` → `'2H 60:43'`. Round to whole seconds."),
    code('''
def clock_label(half, sec):
    ### BEGIN SOLUTION
    total = int(round(sec)) + (half - 1) * 45 * 60
    return f"{half}H {total // 60:02d}:{total % 60:02d}"
    ### END SOLUTION

check_clock_label(clock_label)
'''),
    md("""
## Exercise 3 · Pull a frame with ffmpeg

ffmpeg comes bundled with the `imageio-ffmpeg` package, so there's nothing to install. Write `extract_frame(video, t, out_path)` that saves one JPEG at video time `t` seconds.

The command is:
```
ffmpeg -y -loglevel error -ss <t> -i <video> -frames:v 1 -q:v 3 <out.jpg>
```
Putting `-ss` **before** `-i` makes ffmpeg jump straight to that point instead of decoding from the start, which matters on a 2-hour file.
"""),
    code('''
import subprocess, imageio_ffmpeg
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

def extract_frame(video, t, out_path):
    ### BEGIN SOLUTION
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-ss", f"{t:.2f}", "-i", str(video),
                    "-frames:v", "1", "-q:v", "3", str(out_path)], check=True)
    return out_path
    ### END SOLUTION

frames_dir = ROOT / "course" / "frames"; frames_dir.mkdir(exist_ok=True)
half, sec = 2, 13 * 60 + 20          # 2H 58:20 on the match clock
out = extract_frame(VIDEO_FILE, video_time(half, sec), frames_dir / "test_frame.jpg")
check_frame(out)
print("Expected on-screen clock:", clock_label(half, sec))
from IPython.display import Image, display
display(Image(filename=str(out), width=640))
'''),
    md("""
## Think about it
- **Always check the sync visually.** Pull the frame at each kick-off and make sure it shows the kick-off. The app has a *Check sync* button that does exactly this.
- If the GPS and video come from the same system (some providers sync them for you), you can skip the manual step, but still check one frame.
- Broadcast footage follows the ball. Wide tactical-camera footage is far better for this, because it shows the players whose numbers stand out.

Next: **07_adding_the_ai.ipynb**
"""),
]

# =====================================================================================
LESSONS["07_adding_the_ai"] = [
    md("""
# 07 · Adding the AI

**Why this matters.** This is where the frames and numbers come together, and where it's easiest to go wrong. Three design rules:
1. **The AI never does the maths.** You calculated everything in lessons 02-05. The AI only gets the results.
2. **Give it everything it needs and nothing it could misuse:** the window's numbers, the thresholds, the analyst tags, the data-quality warnings and which frame is which.
3. **Tell it the limits of your scope of practice.** It describes what's visible, keeps guesses separate, never judges fitness from GPS numbers alone and phrases suggestions as options.

You can do this whole lesson **without an API key**: the dry run builds exactly the same prompt.
"""),
    code(SETUP + '''
from pipeline.metrics import Settings, analyse
from pipeline.loader import load_lineup, load_events
from pipeline.frames import window_frames
from pipeline import ai
times = MatchTimes.from_strings(DATE, "19:35:00", "20:22:12", "20:37:30", "21:26:10", "03:48", "55:40")
an = analyse(ref_load(), times, Settings(), load_lineup(LINEUP_FILE), load_events(EVENTS_FILE))
peak = next(p for p in an.peaks if p["rank"] == 1)          # the most intense spell
frames = window_frames(VIDEO_FILE, peak, ROOT / "course" / "frames")
print(peak["clock_start"], "to", peak["clock_end"], "|", peak["team_mpm"], "m/min")
peak["players"].head(4)
'''),
    md("""
## Exercise 1 · Write the prompt

Write `build_prompt(peak, warnings, frames)` that returns one block of text containing at least:
- the match clock range (`peak["clock_start"]`, `peak["clock_end"]`)
- team intensity `peak["team_mpm"]` and the match average `peak["match_avg_mpm"]`
- the thresholds `HSR` and `SPRINT`
- the top few players' numbers (`peak["players"]` is a DataFrame; `.head(6).to_string(index=False)` works)
- the analyst tags (`peak["events"]`, a list of dicts with `clock` and `label`)
- **every** data-quality warning
- a line per frame giving its match clock (`f["clock"]` for `f` in `frames`)
"""),
    code('''
def build_prompt(peak, warnings, frames):
    ### BEGIN SOLUTION
    tags = "\\n".join(f"- {e['clock']}: {e['label']}" for e in peak["events"]) or "- none"
    warn = "\\n".join(f"- {w}" for w in warnings) or "- none"
    fr = "\\n".join(f"- Frame {i + 1}: match clock {f['clock']}" for i, f in enumerate(frames))
    return f"""High-intensity window: {peak['clock_start']} to {peak['clock_end']}
Team intensity: {peak['team_mpm']} m/min (match average {peak['match_avg_mpm']} m/min)
Thresholds: HSR >= {HSR} m/s, sprint >= {SPRINT} m/s

Players (highest m/min first):
{peak['players'].head(6).to_string(index=False)}

Analyst tags:
{tags}

Data-quality warnings:
{warn}

Frames attached, in order:
{fr}"""
    ### END SOLUTION

prompt = build_prompt(peak, an.warnings, frames)
check_prompt(prompt, peak, an.warnings, [f["clock"] for f in frames])
print(prompt)
'''),
    md("""
## Exercise 2 · Your rules (system prompt)

The system prompt is where you set the AI's role and boundaries. Write your own version **before** you look at ours. Cover:
- what it's for, and who it's helping
- only describe what's visible, and say when stills can't show something
- observation vs interpretation vs suggestion
- no fitness, fatigue or effort judgements from GPS numbers alone
- take data-quality warnings seriously
- stay within physical/tactical performance, and refer other topics to specialists
- reply as JSON with set keys, so your code can use it

There's no automatic check here: compare yours with ours in the next cell.
"""),
    code('''
MY_SYSTEM_PROMPT = """
Write your rules here.
"""
'''),
    code('''
print(ai.SYSTEM_PROMPT)
'''),
    md("## Exercise 3 · Read the reply safely\n\nModels sometimes wrap JSON in a sentence or a ```json fence. Write `parse_reply(text)` that pulls out the JSON object and returns a dict. If there's no JSON, return `{'raw': text}` instead of crashing."),
    code('''
import json, re

def parse_reply(text):
    ### BEGIN SOLUTION
    m = re.search(r"\\{.*\\}", text, re.S)
    if not m:
        return {"raw": text}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"raw": text}
    ### END SOLUTION

check_parse_reply(parse_reply)
'''),
    md("## Run it\n\nDry run first (free). If you've set `ANTHROPIC_API_KEY` in a `.env` file in the project folder, the second cell makes a real call: 4 images plus your prompt, one request."),
    code('''
dry = ai.analyse_window(an, peak, frames, dry_run=True)
print(dry["phase_of_play"])
'''),
    code('''
import os
ai.load_env(ROOT / ".env")
if os.environ.get("ANTHROPIC_API_KEY"):
    result = ai.analyse_window(an, peak, frames)
    for k, v in result.items():
        if not k.startswith("_"):
            print(f"{k}: {v}")
else:
    print("No API key set: skipping the live call. Copy .env.example to .env and add your key to try it.")
'''),
    md("""
## Think about it
- The frames in the sample match are a cartoon with dots, so the AI should say confidence is low and the frames don't show much. **That's the right answer.** Check the AI is honest about its limits before you trust it on real footage.
- Read the replies critically. If one makes a fitness judgement or invents an event, tighten the rules and run it again.
- **Data protection:** real GPS and footage are personal data. Check your club's policy before sending them to any AI service.

Next: **08_the_full_app.ipynb**
"""),
]

# =====================================================================================
LESSONS["08_the_full_app"] = [
    md("""
# 08 · The full app

You've now built every core piece. The `pipeline/` folder holds the same logic, tidied into reusable modules:

| Your lesson | Module |
|---|---|
| 01 | `pipeline/loader.py` |
| 02-04 | `pipeline/metrics.py` (distance, efforts, quality) |
| 05 | `pipeline/metrics.py` (`analyse`, peak windows) |
| 06 | `pipeline/sync.py`, `pipeline/frames.py` |
| 07 | `pipeline/ai.py` |
| report | `pipeline/report.py` |

`app.py` is a Streamlit interface on top. In this lesson you'll run everything, then make it yours.
"""),
    code(SETUP + '''
from pipeline.metrics import Settings, analyse
from pipeline.loader import load_lineup, load_events
from pipeline.frames import window_frames
from pipeline.report import build_html
from pipeline import ai
'''),
    md("## 1. The whole pipeline in one cell"),
    code('''
times = MatchTimes.from_strings(DATE, "19:35:00", "20:22:12", "20:37:30", "21:26:10", "03:48", "55:40")
settings = Settings(hsr=HSR, sprint=SPRINT, window_s=180, n_peaks=4)
an = analyse(ref_load(), times, settings, load_lineup(LINEUP_FILE), load_events(EVENTS_FILE))
frames = {p["rank"]: window_frames(VIDEO_FILE, p, ROOT / "course" / "frames") for p in an.peaks}
results = {p["rank"]: ai.analyse_window(an, p, frames[p["rank"]], dry_run=True) for p in an.peaks}
out = ROOT / "course" / "my_report.html"
out.write_text(build_html(an, frames, results, None, title="My match report"))
print("Report written to", out)
'''),
    md("""
## 2. Run the app

In a terminal, from the project folder:
```bash
streamlit run app.py
```
Switch on **Use sample data** in the sidebar, then click **Run analysis**.
"""),
    md("""
## 3. Make it yours: exercises

No checks here: these are open-ended. Try one or more.

1. **Your thresholds.** Set your department's HSR and sprint bands in `Settings(...)` above and re-run. Which numbers change most?
2. **A new column.** Add `hsr_per_min` (HSR distance ÷ minutes) to the player summary. Find where `rows.append({...})` builds each row in `pipeline/metrics.py`.
3. **Different windows.** Change `window_s` to 60 and 300. Do the same spells come out on top?
4. **Your prompt.** Copy your rules from lesson 07 into `SYSTEM_PROMPT` in `pipeline/ai.py`, run a real call and compare the replies.
5. **Per-player spells.** Use `top_windows` from lesson 05 on one player's per-second distance, then pull frames for their top three spells.
6. **Your own data.** Once your club's data policy allows it, export a match from your GPS system and load it in the app. You may need to choose the column names in step 1.
"""),
    code('''
# Exercise 2 starter: try it here first, then move it into pipeline/metrics.py
summary = an.summary.copy()
summary["hsr_per_min"] = (summary["hsr_m"] / summary["minutes"]).round(1)
summary[["player", "position", "minutes", "hsr_m", "hsr_per_min"]]
'''),
    md("""
## Where next
- Read through `pipeline/metrics.py`: you'll recognise most of it.
- Run the tests (`pytest -q`) before and after you change anything.
- Ideas for bigger projects are at the bottom of the main README: Sportscode XML import, sending short clips instead of stills, comparisons across a season.

**Well done.** You've built a working GPS + footage assistant from a raw file upwards.
"""),
]


# =====================================================================================
SOL = re.compile(r"(?P<indent>[ \t]*)### BEGIN SOLUTION\n.*?[ \t]*### END SOLUTION\n?", re.S)


def student(src: str) -> str:
    return SOL.sub(lambda m: f"{m['indent']}# YOUR CODE HERE\n{m['indent']}raise NotImplementedError(\"Write your code here\")\n", src)


def solution(src: str) -> str:
    return re.sub(r"[ \t]*### (BEGIN|END) SOLUTION\n?", "", src)


def build() -> None:
    for folder, transform in (("notebooks", student), ("solutions", solution)):
        out = HERE / folder
        out.mkdir(exist_ok=True)
        for name, cells in LESSONS.items():
            nb = nbf.v4.new_notebook()
            nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
            for kind, src in cells:
                nb.cells.append(nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(transform(src)))
            nbf.write(nb, out / f"{name}.ipynb")
    print(f"Built {len(LESSONS)} notebooks in course/notebooks and course/solutions")


if __name__ == "__main__":
    build()
