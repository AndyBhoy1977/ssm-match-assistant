# Course: Build your own GPS + footage match assistant

Nine Jupyter notebooks that take you from a raw GPS export to a working app. The app combines the numbers with match video and asks an AI what was happening in the most intense spells.

Written for **football performance practitioners** (sport scientists, S&C coaches, performance analysts) with basic Python. If you can write a `for` loop and have used pandas a little, you're ready.

## What you'll build

| # | Notebook | You'll write | Sport-science idea | Time |
|---|---|---|---|---|
| 00 | Setup and tour | (setup only) | What the finished app does | 15 min |
| 01 | Reading GPS | Header detection, a tidy loader | What's actually in a provider export; the day-first date trap | 30 min |
| 02 | Distance and speed zones | Gap-aware distance, HSR and sprint distance | Why the time between samples matters | 45 min |
| 03 | Efforts and accelerations | Effort counting, smoothed acceleration | How smoothing changes accel counts | 45 min |
| 04 | Data quality | Coverage, gaps and glitch flags | Checking before interpreting | 45 min |
| 05 | Peak intensity | Per-second distance, rolling vs fixed peaks, top spells | Why fixed blocks under-read the peak | 60 min |
| 06 | Syncing video | Video-time mapping, match clock, frame extraction | GPS clock vs match clock vs video time | 45 min |
| 07 | Adding the AI | The prompt, the rules, safe reply parsing | Keeping the AI inside your scope of practice | 60 min |
| 08 | The full app | Open-ended exercises | Making it yours | open |

There are 15 checked exercises (plus open ones in lessons 07 and 08), each followed by a **check** cell that tells you straight away whether your answer matches the reference. Every lesson starts from the reference answers to the earlier ones, so you can do them in any order and a mistake never carries forward.

## Getting started

```bash
git clone <this repository>
cd ssm-match-assistant
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-course.txt
python tools/make_sample_data.py       # synthetic match: GPS, lineup, tags, video (~1 min)
jupyter lab course/notebooks
```
Start with `00_setup_and_tour.ipynb`.

- **`course/notebooks/`**: your working copies, with exercises marked `# YOUR CODE HERE`
- **`course/solutions/`**: complete versions with outputs. Try the exercise first.
- **`course/checks.py`**: the check functions (no need to edit)

## Data

The course uses a **synthetic** match only: 14 made-up players, 10 Hz GPS, planted high-intensity spells, a planted signal dropout and planted speed glitches, plus a cartoon video with the match clock on screen. No real player data is involved.

To use your own data afterwards, check your club's data policy first. GPS and footage are personal data, and sending them to an AI service needs the right agreements in place.

## AI costs

Lessons 00-06 make no AI calls. Lesson 07 works fully in **dry-run** mode (free). One optional live call needs an Anthropic API key in a `.env` file (see `.env.example`); each window sends 4 small images and a short prompt.

## For course authors

The notebooks are generated from one source, so exercises and solutions never drift apart:

```bash
python course/build_course.py
```
This writes both folders. In `build_course.py`, code between `### BEGIN SOLUTION` and `### END SOLUTION` is blanked out in the student version.
