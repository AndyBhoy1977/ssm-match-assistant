# SSM Match Assistant: GPS + footage

**An open-source starter kit for football performance practitioners.** Upload a raw GPS export and the match video. The app:

1. **Computes the numbers in code:** distance, m/min, HSR, sprint distance and efforts, accels/decels, max speed, 1/3/5-min peak intensity (MIP). It also runs data-quality checks for signal loss and speed glitches.
2. **Finds the most intense team spells** (rolling window, outfield players, non-overlapping).
3. **Lines up the GPS clock with the video** using each half's kick-off.
4. **Pulls 4 frames from the video** across each peak window.
5. **Asks the AI what was happening:** phase of play, how what's visible links to the numbers, what to check on the full video and training considerations.
6. **Exports** an HTML report (works offline), a player summary CSV and the AI results as JSON.

The AI never does arithmetic on raw GPS data. It only receives the computed numbers, the frames and any analyst tags. It is told not to judge fitness from numbers alone, to flag data-quality limits and to frame suggestions as options for the practitioner.

**Everything runs on your own computer with your own API key.** Club data and footage go only to the AI provider you choose, and only when you switch dry run off.

> 🎓 **Want to build it yourself?** The [`course/`](course/README.md) folder has 9 Jupyter notebooks that walk you through writing each piece, with instant answer checks. No AI key needed until lesson 07.

Built by [Soccer Science Mentor](https://soccersciencementor.com). MIT licensed: use it, change it, share it.

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/AndyBhoy1977/ssm-match-assistant?quickstart=1)

## Run it in your browser (no installing)

Click **Open in GitHub Codespaces** above, or on the repository page click **Code › Codespaces › Create codespace on main**. GitHub builds the app on its servers. The first time takes a few minutes while it installs everything and creates the sample match, and then the app opens in a browser tab. Switch on **Use sample data** and click **Run analysis**.

- If the app tab doesn't open, click the **Ports** tab at the bottom and open port 8501.
- A codespace stops by itself after about 30 minutes without use. Reopen it from **Code › Codespaces** and it starts again in seconds.
- Personal GitHub accounts get a monthly allowance of free Codespaces hours. Stop or delete codespaces you're not using under github.com/codespaces.
- Codespaces runs on GitHub's servers, so the same rule applies as for any hosted version: sample or made-up data only, no real player data.

## Setup


You need Python 3.10 or newer. ffmpeg is bundled through `imageio-ffmpeg`, so there's nothing else to install.

```bash
cd ssm-match-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Try it on the synthetic test match

```bash
python tools/make_sample_data.py     # GPS, lineup, tags and test video (~1 min)
streamlit run app.py
```
In the sidebar, switch on **Use sample data**, then click **Run analysis** and **Build prompts (dry run)**.

The test match has four planted high-intensity spells (1H 12:00, 1H 38:00, 2H 58:00, 2H 82:00), a 2.5-minute signal dropout (Player 07) and speed glitches (Player 10). The app should find all four spells and flag both data problems. Each test-video frame shows its match clock on screen, so you can see that the sync is right.

## Turn on the AI

1. Get an API key from the Anthropic Console (console.anthropic.com).
2. Copy `.env.example` to `.env` and paste your key in, or paste it into the sidebar.
3. Untick **Dry run**. The default model is `claude-sonnet-5-5` and can be changed in the sidebar.

Each window sends 4 images plus a short text block, and the match overview is one extra text-only call. So a 4-window match is 5 API calls. Never put the key in the code or commit it to GitHub (`.gitignore` already excludes `.env`).

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```
The tests use small hand-built data where every answer can be worked out on paper, e.g. 2 m/s for 60 minutes = 7,200 m. GitHub runs them automatically on every push (`.github/workflows/tests.yml`).

## Put it online (Streamlit Community Cloud)

A free hosted link, handy for trying it on any device or sharing with a few testers.

1. **Push the repository to GitHub:**
   ```bash
   git init && git add . && git commit -m "SSM match assistant"
   git branch -M main
   git remote add origin https://github.com/<your-username>/ssm-match-assistant.git
   git push -u origin main
   ```
   (Create the empty `ssm-match-assistant` repository on github.com first.)
2. Go to **share.streamlit.io**, sign in with GitHub and create a new app: choose the repository, branch `main` and main file `app.py`. Python 3.12 is a good choice in the advanced settings.
3. Open the app and switch on **Use sample data**. On first launch it creates the sample match itself, which takes about a minute, and then it's cached.

**API key on the hosted app.** Leave the app's secrets empty, and testers paste their own key in the sidebar (it lasts only for their session). If you add your own key in the app's secrets (`ANTHROPIC_API_KEY = "sk-ant-..."`), everyone who opens the link spends from your account. So only do that once the app is restricted to people you invite.

**The hosted demo is for sample or made-up data only.** Files uploaded to it go to a shared server, and the app shows a warning saying so whenever it's opened from anywhere other than your own computer. Full matches and real club data belong on the local version, which also takes a video file path instead of an upload.

## Contextualised running (add-on)

Two extra pages in the sidebar label every high-intensity effort (≥ 5.5 m/s for ≥ 1 s) by its tactical purpose, using categories adapted from Ju et al. (2023):

- **Code efforts:** a looping clip of each effort, one-click categories, optional AI suggestions (free local model through Ollama, or the Claude API). Labels save to `labels/labels.db` as you go.
- **Profiles:** high-intensity distance and efforts by category per player (per 90), in vs out of possession, the actions inside each peak spell, coder reliability (agreement and Cohen's kappa), and CSV export.

`pipeline/taxonomy.json` is adapted from CC BY-SA 4.0 papers and shared under the same licence; the code stays MIT. Code real matches on your own computer only.

## Players and PDF reports

- **Players page:** pick one player to see their per-90 numbers against the other players in their position, their intensity across the match, their own three most intense spells with video frames and, if coded, what their high-intensity running was for. Or pick 2-4 players to compare them side by side. Players with under 30 minutes are flagged, because per-90 numbers swing a lot over short spells.
- **Sprints, accelerations and decelerations in context:** sprint distance is broken down by the tactical purpose of the runs it happens in. Accelerations and decelerations that start or end a coded run take its label automatically (about two thirds on the sample match); the rest can be coded on the same screen. The categories were defined for high-intensity running, so treat the accel/decel profiles as exploratory.
- **Video with the reports:** a *Show clip* switch on every peak spell and player spell, a highlight reel MP4 (a title card and the most intense 30 s of each spell), and a video pack ZIP: report.html with a clip playing beside each spell, the clips and the reel.
- **PDF reports:** *Prepare PDF report* on the main page (timeline, player table, peak spells with frames, AI context, contextualised running) and *Prepare PDF* on the Players page (one player or a comparison). Reports made from the sample match are marked "Synthetic demo data".

### Catapult (OpenField) exports

Export the **raw 10 Hz sensor data** for each athlete from OpenField (one CSV per player), then upload all the files together. The app reads the athlete's name and the session date from the lines above the header, picks `Timestamp` and `Velocity` (m/s), and ignores `Player Load` when looking for the player column. `Excel Timestamp` works too. Summary exports (totals per period or drill) won't work: the app needs the second-by-second trace.

## Match context (Context page)

The numbers mean more once you know what the team was doing. The **Context** page adds whatever context you have, one layer at a time. Each layer is optional, and the sample match has all of them.

**Where it comes from (pick what you have):**
- **Sportscode / Hudl export (XML):** most practitioners have an analyst who codes the game. Export the timeline as XML; the app reads codes like *In possession*, *Out of possession*, *Ball out of play*, phase labels (build-up, high press, transitions...) and player-tagged actions. A mapping table lets you match your analyst's code names to the app's.
- **Timeline CSV:** Start, End, Code (and optionally Player) in video time. Any tagging tool that exports a table works.
- **Event data CSV:** if you have it (Opta, StatsBomb, Wyscout style), possession is worked out from the possession team on each event.
- **None:** formations, goals and match details still work without any of the above. You type them into two small tables.

**What you get:**
- **Formation timeline:** your shape and the opposition's across the match, with intensity in each (the Formation Load idea; Bradley et al., 2011; Carling, 2011).
- **Possession and phase of play:** team and player running per minute *spent* in possession, out of possession and in each phase, so a phase the team was rarely in isn't under-counted (Bradley & Ade, 2018).
- **Match context:** game state (winning, drawing, losing), venue and opposition standard.
- **After the peaks:** team intensity in the 5 minutes after each peak spell, against the spell and the match average. Runs usually drop off after intense passages (Ju et al., 2022); the context shows whether that was the ball going dead, the score or the shape.
- **Specialised roles:** add a `role` column to the lineup (e.g. *Overlapping full-back*, *Inverted full-back*, *Target forward*). The Players page then compares a player with others in the same role first, then with their position (Ju et al., 2023).
- **Technical actions within runs:** runs that end in an on-ball action coded by the analyst (a cross, a shot, a tackle) are flagged on the *Runs in context* tab.
- **Ball in play:** effective playing time per half, and running per minute of ball in play.

Once built, the context also appears on the main page's peak cards, in the AI prompt (labelled as coming from the analyst, not inferred) and in the PDF report (a context line per spell, an *After the peaks* page and a *The match in context* page). The aftermath line on the peak cards works even without any context.

Note that the synthetic GPS doesn't slow down when the ball goes dead, so the sample's ball-in-play numbers show how the feature works, not what real data would say.

## Getting help

Open an issue on GitHub (**Issues → New issue**) and pick the form that fits: *My GPS export won't load*, *Bug report*, *Question* or *Feature idea*. Issues are public, so never attach real player data or club footage: paste the first lines of a file with names replaced, or reproduce the problem with the sample match.

## Command line (no UI)

```bash
python cli.py --gps sample_data/sample_gps_10hz.csv --lineup sample_data/sample_lineup.csv \
  --events sample_data/sample_events.csv --video sample_data/test_match.mp4 \
  --date 2026-01-10 --h1-ko 19:35:00 --h1-end 20:22:12 --h2-ko 20:37:30 --h2-end 21:26:10 \
  --v-h1 03:48 --v-h2 55:40 --dry-run --out output
```
This writes `output/report.html`, `player_summary.csv`, `data_quality.csv`, `ai_results.json` and the frames. Drop `--dry-run` when a key is set. Run `python cli.py -h` for thresholds and other options.

---

## Your own data

### GPS export
- **One long CSV** with a player column, or **one CSV per player** (the file name becomes the player name).
- Needs a **time** column and a **speed** column (m/s or km/h). Column names are auto-detected and can be changed in the app.
- Metadata lines above the header are skipped automatically, as many provider exports include them.
- Timestamps can be datetimes (ISO or UK day-first), unix seconds/ms, or seconds from the start.
- 10 Hz is ideal. 1 Hz works, but accel/decel counts are less reliable.

### Lineup CSV (recommended)
```
player,position,role,on_min,off_min
Player 01,GK,Goalkeeper,0,95.9
Player 09,W,Inside forward,0,60
Player 12,W,Inside forward,60,95.9
```
`role` is optional. Names must match the GPS file. Without a lineup, bench players wearing units are counted as playing. Goalkeepers (`GK`) are left out of team intensity by default.

### Analyst tags CSV (optional)
```
half,clock,label
2,58:20,Change of shape - 4-4-2 high press
```
`clock` is the match clock (the 2nd half starts at 45:00). Lineup minutes work the same way: a substitution in 1st-half stoppage time is still minute 44.9 or less, because 45 means 2nd-half kick-off. Tags within 30 s of a peak window are passed to the AI. These make the AI's context far more reliable, so export them from Sportscode/Hudl where you can.

### Match times (how sync works)
Enter, on the **GPS clock**, each half's kick-off and final whistle, then each half's kick-off on the **video**. Each half is mapped separately, so it doesn't matter how much of half-time the video includes. Use **Check sync** to view the frame at each kick-off.

### Video
Type the **file path** for full matches, which are too big to upload through a browser. A wide tactical angle works much better than broadcast footage, which follows the ball and often misses the players whose numbers stand out. Use footage the club holds the rights to, not downloads from YouTube.

---

## Settings and definitions
| Setting | Default | Notes |
|---|---|---|
| HSR threshold | 5.5 m/s (19.8 km/h) | Set your own department's bands. Women's and youth programmes often use different thresholds |
| Sprint threshold | 7.0 m/s (25.2 km/h) | Sprint *efforts* need ≥ 1 s above threshold. Sprint *distance* counts every sample above it |
| Accel/decel | 3.0 m/s² | Calculated on 0.5 s smoothed speed; an effort needs ≥ 0.5 s above threshold |
| Glitch filter | > 10.5 m/s | Removed and interpolated (up to 1 s), then flagged |
| Signal loss | gaps > 1 s | Distance isn't counted across gaps; a player is flagged if coverage is < 95% or one gap is > 30 s |
| Peak window | 3 min | 1/2/3/5 available. Team value = mean per-second distance across outfield players with data |

Windows appear in match order. "Intensity rank #1" is the highest.

## Limits to keep in mind
- **Stills are snapshots.** Four frames can't show everything that happened over 3 minutes. The AI is told to say so, and it reports its confidence.
- **Player identification from a wide shot is unreliable**, so the AI isn't asked to name players in frames.
- **Team totals depend on unit coverage.** Missing or faulty units lower team numbers, and the data-quality section says when.
- **Suggestions are prompts for your own review**, not conclusions.

## Data protection
GPS data is personal data, and footage of players is too. Before running real club data through the AI:
- check the club or federation's policy on sending player data to third-party AI services
- have a data processing agreement in place with the club, and check the AI provider's terms
- consider pseudonymising names in the GPS file (e.g. `Player 07`) before upload
- agree how long frames and reports are kept

## Project structure
```
app.py                    Streamlit UI
cli.py                    same pipeline from the command line
pipeline/
  loader.py               read GPS / lineup / tags, auto-detect columns
  sync.py                 GPS clock <-> match clock <-> video time
  metrics.py              metrics, data-quality checks, peak windows
  frames.py               frame extraction with ffmpeg
  ai.py                   prompts, API calls, dry run, .env loading
  report.py               timeline chart + HTML report
  contextual.py           effort detection, clips, labels, profiles, reliability
  players.py              per-90 comparisons, player timelines, player peak spells
  pdf_report.py           PDF match and player reports
  video_pack.py           spell clips, highlight reels, video pack ZIP
  context.py              Sportscode/Hudl XML, timeline CSV and event data import; splits, ball in play, aftermath
  taxonomy.json           tactical-purpose categories (CC BY-SA 4.0)
pages/
  2_Code_efforts.py       coding screen
  3_Profiles.py           contextualised profiles
  4_Players.py            one player, or 2-4 side by side
  5_Context.py            formations, goals, analyst/event data, context splits
assets/ssm-logo.png       logo for the PDF cover
tools/
  make_sample_data.py     all synthetic test data in one command
  make_sample_gps.py      synthetic 10 Hz GPS + lineup + tags
  make_test_video.py      synthetic match video with on-screen clock
  make_sample_context.py  sample Sportscode XML, timeline CSV, event data, formations, goals
tests/                    pytest unit tests
course/                   9-notebook course: build it yourself (see course/README.md)
.streamlit/config.toml    SSM dark/gold theme, 2 GB upload limit
.env.example              where your API key goes
```

## Contributing
Issues and pull requests are welcome. Please add a test for any change to the metrics, and never commit real player data. Use the synthetic generator.

## Possible next steps
- Send short clips to a model that accepts video, instead of stills
- Per-player peak windows (e.g. "show me Player 05's top 3 sprints on video")
- Compare with previous matches and with the player's own camp/season peaks
- Run it as a backend service and call it from the SSM platform (Base44) through an API
