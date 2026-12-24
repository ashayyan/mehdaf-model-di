# OnBall

Put in a football match video. OnBall finds the on-ball actions and counts them for each team and each player:
passes (short, medium, long), shots (on or off target), clearances, interceptions, tackles, carries, blocks and saves,
whether each worked, and how it started (corner, throw-in, free kick, goal kick, penalty, kick-off).

It has a Windows app to check and correct what it found, and it learns from your corrections. It runs on AMD, NVIDIA
and Intel graphics cards, and without any.

![Checking a moment](docs/images/app-check.png)

*The pictures on this page show simulated football, and the guesses in them are made up for the picture.*

## How good is it?

**On real football it is a help, not yet a counter you can trust alone.** It finds two of three passes and the right team
five times out of six, but no shots yet. Use it to find moments for you to check. Your answers make it better, see
[Training](#training).

Measured on two real matches that it had never seen (100 minutes, 1,933 actions; a hit is the right action within one
second):

| Action | Found | Reported ones that are right | Number in the matches |
|---|---|---|---|
| Pass | 67% | 71% | 1282 |
| Carry | 42% | 45% | 326 |
| Tackle | 26% | 14% | 92 |
| Block | 24% | 6% | 33 |
| Interception | 21% | 11% | 128 |
| Clearance | 21% | 7% | 33 |
| Shot | 0% | 0% | 29 |
| Save | 0% | 0% | 10 |

| Question about an action it found | Answered | Right, if answered | Always giving the most common answer |
|---|---|---|---|
| Which team | 92% | 84% | 65% |
| Short, medium or long | 60% | 69% | 51% |
| Did it work | 93% | 83% | 84% |
| Corner, throw-in, free kick or open play | 97% | 96% | 95% |

The last two are no better than always giving the most common answer. Asked for the right action within half a second,
the model scores 0.47 (F1). The first version, which had only seen simulated matches, scored 0.32.

Three limits of this measurement:

- The matches come from one data set, filmed in Japan by a fixed camera that sees the whole pitch. A computer cut a
  moving view out of that, like a cameraman would. Television pictures can look different.
- Other stadiums, cameras and shirts were not measured. Expect less there.
- It learned from six real matches of the same data set, and two more set its limits. That is little: shots and saves
  are rare in them.

On four simulated matches that it had never seen (20 minutes, 681 actions) it scores 0.63 within half a second, a little
less than the first version (0.67).

Speed: on 4 processor cores without a graphics card it worked 5 times faster than the video plays, so 90 minutes take
about 18. It was not tried on a real AMD or NVIDIA card: none was at hand. The app compares the numbers from a card with
those from the processor before it uses the card.

## Start on Windows

**The app, ready to run.** Open the newest run on the [build page](../../actions/workflows/build.yml), download
`OnBall-windows` at the bottom, unzip it and start `OnBall.exe`. You must be signed in to GitHub. Windows may warn that
the publisher is unknown, because the app is not signed. This version can do everything except training.

**From the source, which can also train.** Install [Python 3.12](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads/win). Then open **Command Prompt** (`cmd`, not PowerShell, which may refuse the
`activate` line) and run:

```
git clone https://github.com/ashayyan/mehdaf-model-di
cd mehdaf-model-di
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -e ".[windows,app]"
onball-app
```

Next time, only `cd mehdaf-model-di`, `.venv\Scripts\activate` and `onball-app` are needed.

`windows` works with every graphics card that supports DirectX 12: AMD, NVIDIA and Intel. For NVIDIA you can install
`nvidia` in its place to use CUDA, and `cpu` for no graphics card. Install only one of the three. Do not use
`pip install onball`: this project is not on PyPI.

`onball devices` shows what can do the work on your PC and how fast it is. The app tries them once and takes the
fastest one that gives the right numbers.

## Use the app

1. **Open match…**, then **Analyse**. The found moments appear when it is done.
2. **Check moments.** The large picture is the moment itself, the 12 small ones show the next 3 seconds, so that you
   see how it ends; `+` shows 5 seconds. Dashed answers are the app's guess, filled ones are yours.

   | Key | Answer | Key | Answer |
   |---|---|---|---|
   | P S C I | pass, shot, clearance, interception | 1 2 3 | short, medium, long |
   | T D K V | tackle, carry, block, save | Y N | worked or not; on target or not |
   | X | no action here | A B | team |
   | 0, 4 to 9 | open play, corner, throw-in, free kick, goal kick, penalty, kick-off | W | name the player |
   | Enter | save and go on | Shift+Enter | save, and nothing else happens in these seconds |
   | Space | play | Insert | add an action that the app missed |

3. If the yellow circle is not on the ball, **click on the ball** in the large picture. Right-click takes it back.
4. The small **map** under the list shows where on the pitch the moments happened, in the colours of the teams and with the
   far side on top. Click a moment to go to it. This needs networks that see the pitch; the first version that comes with
   the app does not, and then the app says that the places are not known.
5. **Counts** shows the table for each team and player, and saves it for Excel, with the separators that your Windows uses. Two
   numbers that are the same player can be joined there.
6. **Training**, see below.

Pass lengths: short is under 15 m, medium 15 to 30 m, long 30 m or more. A pass worked when a teammate touches the ball
next. A corner or throw-in is counted as a pass, and also in its own column.

![Counts](docs/images/app-counts.png)

### Without the app

```
onball analyse match.mp4 --out results\match1
```

This writes `counts.csv`, `events.csv` and `events.json`. Give every video its own folder. In `events.csv`, `metres along`
and `metres across` count from the centre spot, to the right and away from the camera; they are empty where the pitch was
not recognised.

## Training

The version that comes with the app has seen simulated football and a few real matches from one data set. **Your own
matches are what makes it good.** Check
one whole match first, then train, then check the next one: each time there is less to correct. Four to seven matches
are a sensible first goal.

Training needs the source version and PyTorch, in the same `.venv`:

- **NVIDIA:** choose Windows, Pip and the newest CUDA on [pytorch.org](https://pytorch.org/get-started/locally/) and run
  the command it shows.
- **AMD:** follow
  [AMD's page for PyTorch on Windows](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html).
  It is meant for Radeon RX 7000 and 9000 cards on Windows 11. Check your card in AMD's list there. With other AMD
  cards the app still runs on the card, but training runs on the processor.
- **No graphics card:** nothing special.

Then `python -m pip install -e ".[app,train]"` and start `onball-app` again.

- **Train on my answers** needs 20 confirmed actions or more ("No action" does not count towards them), takes minutes and
  works on any PC.
- **Full training** also learns how your matches look. It is made for a graphics card and can take hours without one.
  Mark the ball in 20 pictures or more first, best where the circle was wrong. Afterwards analyse your matches again.

The app compares the new version with the old one on moments that it kept out of the training, and you choose which to
keep.

![Training](docs/images/app-training.png)

## What to expect

- One steady main camera that follows play, as on television, suits it best. Replays and close-ups are not recognised as
  such and can add actions that did not happen.
- Players are followed while the camera sees them. After a cut, or when they leave the picture, the same player can get a
  new number. Teams are more reliable than players.
- Teams are told apart by shirt colour. If the two kits look alike in the video, the team stays open.
- A length, a result or a start that is less than 60% sure is left open. An action that is less than 60% sure gets a `?`
  in the list, but it is counted until you reject it. **Counts** can also show only the moments that you checked.
- Kick-offs are mostly counted as open play until the app has learned them from you (key 9): it has seen only 18.
- Joined recordings whose clock jumps can give wrong times. Convert such a file once with a video converter.

## How it works

```
video, 12.5 pictures a second
  -> finder    ball, players and marked points of the pitch in the whole picture
  -> camera    pixels to metres, from these points and the white lines
  -> looker    a sharp part around the ball, and a small overview
  -> timeline  several seconds before and after: what happened, when, how far, did it work
  -> team by the clothes; keepers, referees and people beside the pitch by where they stand; player by following
  -> counts
```

Three small networks do the work. They are plain ONNX files and run through DirectML, CUDA or on the processor. The
[design](docs/superpowers/specs/2026-12-22-onball-decision-model-design.md) explains the choices.

| Folder | Contents |
|---|---|
| `onball` | the engine, the training and the app (`onball/app`) |
| `models` | the networks |
| `sim`, `training` | making simulated matches, converting real ones, and training the networks on both |
| `packaging` | building the Windows app |

Tests: in a new `.venv`, `python -m pip install -e ".[cpu,app,train,test]"`, then `python -m pytest -q`.

The work of others in OnBall and its licences: [licences/THIRD-PARTY.md](licences/THIRD-PARTY.md). Only analyse and train
on videos that you may use.

The networks learned from [SoccerTrack v2](https://github.com/AtomScott/SoccerTrack-v2) (Atom Scott and others,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Its videos were cut to a moving view and its labels were
corrected and converted for this.
