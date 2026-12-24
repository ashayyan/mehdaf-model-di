# On-ball decision model and labelling app: design

Decisions marked **(my call)** were made while the owner was away, under their instruction to pick the best approach.

## Intent

Put in a full football match video. Get back every on-ball action, counted per team and per player: "Team A: 312 passes
(260 successful, 41 long), 9 shots (4 on target), 5 corners". It must run fast on an ordinary Windows PC with an AMD
GPU, an NVIDIA GPU or no GPU. The owner can also label their own matches in a Windows app and train the model on them.

"Google decision model / type safe" is read as the Gemini Decision and Jev (TypeSafe AI) style of model: fixed
questions with fixed answers, each with a probability, no generated text. Both are cloud services, so only the idea is
copied. Here every event answers typed questions and may answer "unsure".

## Goals

- Video in, events out: time, action, team, player, length, success, on target, restart type, probability of each.
- Actions: pass, shot, clearance, interception, tackle, carry, block, save. Corners, throw-ins, free kicks, goal kicks,
  kick-offs and penalties are stored as the *restart type* of the pass or shot that takes them, so nothing counts twice.
- CPU-only laptop processes a match in less time than the match lasts.
- A Windows app: open a match, jump between candidate moments, see the key image and the images after it, label with
  the keyboard, train, export counts.

## Non-goals

Live streaming input, offside or tactics analysis, automatic real names for players.

## Anti-goals

- Reporting simulator accuracy as if it were real-match accuracy.
- Shipping code or weights with licences that restrict the owner (AGPL, GPL, non-commercial).
- Guessing silently. Low-confidence team, player or outcome is shown as unknown.

## Constraints found

- No labelled match video is reachable from the build machine; the hosts are blocked and mostly need an account or a
  signed agreement. First training data therefore comes from a football simulator (Google Research Football,
  Apache-2.0) patched to log every ball touch. Its players almost never force a corner or a throw-in or clear the
  ball, so in training matches half of the goal kicks become corners, some fouls become throw-ins and pressed defenders
  sometimes kick the ball away. Matches 900-903 are left as the simulator plays them. It has no real kick-off: what
  starts play there is not taught as anything.
- At first one labelled real clip of 30 s was reachable (SoccerTrack v2 demo, CC BY 4.0), used only as a check. Later the
  owner got access to the whole set: ten matches from a fixed camera that sees the whole pitch. `training/soccertrack.py`
  cuts a moving view out of it, as a cameraman would, and converts the labels. Version 2 of the networks learned from
  six of these matches (1000-1011) together with simulated ones.
- No GPU on the build machine. GPU paths can be written and checked for loading, not measured.
- Passes last about 1.3 s (median) and long ones 2.4 s. 10-15 *consecutive* images cover 0.4-0.6 s, too short to see
  the outcome. Images after the action are kept at 10-15 but spaced to cover about 3 s.

## Approaches

1. **Filter key frames, then classify each clip** (the original idea). Easy to picture, but events can be under a second
   apart, a filter miss is lost for good, and every clip repeats the same image work.
2. **One network on the whole downscaled frame, dense in time** (published ball-action winners). Strong with GPUs and
   real data. At a size this CPU can train, the ball is 2-3 pixels.
3. **Locate, then look closely, dense in time.** A small locator finds ball and players in a 640x360 frame. The action
   model sees a sharp crop at the ball plus a small overview, and reads several seconds before and after each frame.

**Picked: 3 (my call).** Less than half the image work of 2 at higher detail where it matters, and the locator also
provides the players needed for team and player IDs. The key-frame idea stays in the app, where people need it.

## How it works

```
video -> 12.5 images/s at 640x360
      -> locator     : ball (x, y, confidence), player boxes
      -> encoder     : 128x128 crop at the ball + 200x112 overview -> one vector per image
      -> temporal net: 1-D convolutions over about +/-5 s -> per image: action, offset, length, success,
                       on target, restart
      -> peak picking-> events with probabilities
      -> teams       : shirt colour of the player at the ball, two clusters, referee/keeper kept apart
      -> players     : tracks between events, shirt number when readable or typed in once by the user
      -> counts      : per team, per player
```

- All networks are plain 2-D/1-D convolutions so they run on DirectML, CUDA and CPU from the same ONNX files.
- The locator names up to six places per image that may be the ball. The likeliest path through them is followed: staying
  put and going on at the same speed are free, a change of speed, a jump and an image without a ball cost. A place is
  final 2 s later. On four simulated validation matches this put the ball right in 91% of the images where it can be
  seen; the single best place per image does that in 73%.
- The locator is also trained on parts of pictures around its own false alarms, and the temporal network also on what the
  engine really saw, mistakes included.
- Team and player: the shirts of a match form two crowds of colour, each with its own spread; other colours are referee,
  keepers and mistakes. Kits that cannot be told apart stay unknown. Everybody near the ball is weighed by how close they
  were in the images around the contact, with weights learned from the simulator's true actors. Then the actions before
  and after count too: after a pass that worked, the same team acts next. How much this tells is learned from matches
  that no network has seen, because on its own lessons the engine makes no mistakes.
- If the ball is not found, the crop stays at the last known place and the confidence input tells the network so.
- Success is read from the seconds after the action, not from the key image.

### Definitions (editable in one place)

| Term | Rule |
|---|---|
| Pass length | short < 15 m, medium 15-30 m, long >= 30 m |
| Successful pass | next touch is a teammate and the ball stayed in play |
| On target | goal, or keeper stops a ball that was going in |
| Clearance | pressured long or high kick out of the own third that finds no teammate |
| Interception | first touch by an opponent after a pass |
| Tackle | ball won from an opponent who had it under control |
| Carry | same player moves the ball 5 m or more |

### Event record

`{type, time_s, frame, end_frame, team, player, length, success, outcome, on_target, setpiece, probs, source}` where
`source` is `model`, `user` or `sim`. `None` means unknown.

### Compute

ONNX Runtime. Windows build: DirectML (AMD, NVIDIA, Intel) with CPU fallback; CUDA when that package is installed. On
first start each provider is timed and its output compared with CPU; the fastest that agrees is used.

Training: PyTorch with `cuda` device code, which also covers AMD's ROCm build. "Quick training" fits only the temporal
network on stored vectors and works on a CPU. "Full training" also adapts the encoder and wants a GPU.
When the user has marked the ball in at least 20 pictures it adapts the locator too, and keeps the old one if the new
one is not at least as good on marks that were held out.

### Labelling app

PySide6 (LGPL), PyAV for video, SQLite project file. Main screen: large image of the moment, strip of 12 images over
the next 3 s, question panel with keys (P pass, S shot, C clearance, I interception, T tackle, D carry, B block,
V save; 1/2/3 length; Y/N success or on target; A/B team; number for the player; X not an action), list of candidates
sorted by how unsure the model is, counts, train button, export to CSV/JSON. Events the model missed can be added.

## Checking it

- Rules, counting, decoding, tracking, storage: unit tests.
- Model: whole simulated matches kept apart from training, with their own kits, camera and light. Matches 800-899 are for
  progress checks, tuning and thresholds. A first exam on 904-907 showed that too many actions got no team, and led to
  the team model above. A second one on 908-911 showed that it refused kits which can be told apart, and corrected its
  limit. After each change the exam moved to new matches: the final one is on 912-915. Report per action: precision,
  recall and F1 within 1 s; accuracy of length, success and on target; error of the final counts.
- Exported ONNX must match PyTorch. Windows app is built and started on a Windows machine in CI.
- Real footage: matches 128057 and 132831 (950-953, both halves, 25 minutes each) are kept out of all training and tuning.
  Two others (850-853) set the thresholds. New networks replace the old ones only when they are better there and still
  work on the simulated exam. F1 within 0.5 s, all actions:

  | Networks | Real, 950-953 | Simulated, 912-915 |
  |---|---|---|
  | Version 1, simulated matches only | 0.31 | 0.67 |
  | Version 1, thresholds set on real matches | 0.32 | not measured |
  | Version 2, simulated and real matches | 0.47 | 0.63 |
  | Version 2, its guesses moved to wrong times (chance) | 0.14 | 0.16 |
  | Version 3, sees the pitch and who is who | 0.50 | 0.62 |
  | Version 3, its guesses moved to wrong times (chance) | 0.15 | 0.16 |

- Not measured: other stadiums and cameras, television pictures, moving cameras that a person steers.

## Left to the builder

Network widths, loss weights, augmentation, tracker details, exact layout and colours of the app.
