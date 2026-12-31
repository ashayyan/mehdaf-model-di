# OnBall

Put in a football match video. OnBall finds the on-ball actions and counts them for each team and each player:
passes (short, medium, long), shots (on or off target), clearances, interceptions, tackles, carries, blocks and saves,
whether each worked, and how it started (corner, throw-in, free kick, goal kick, penalty, kick-off).

It has a Windows app to check and correct what it found, and it learns from your corrections. It runs on AMD, NVIDIA
and Intel graphics cards, and without any.

![Checking a moment](docs/images/app-check.png)

*The pictures on this page show simulated football. The guesses in the training picture are made up, all others are the app's own.*

## How good is it?

**On real football it is a help, not yet a counter you can trust alone.** It finds three of four passes and the right team
nine times out of ten, but hardly any shots yet. Use it to find moments for you to check. Your answers make it better, see
[Training](#training).

Measured on two real matches that it did not learn from (100 minutes, 1,933 actions; a hit is the right action within one
second). Earlier versions were measured on them too:

| Action | Found | Reported ones that are right | Number in the matches |
|---|---|---|---|
| Pass | 79% | 73% | 1282 |
| Carry | 52% | 55% | 326 |
| Interception | 30% | 12% | 128 |
| Tackle | 27% | 20% | 92 |
| Clearance | 12% | 9% | 33 |
| Shot | 10% | 9% | 29 |
| Block | 0% | 0% | 33 |
| Save | 0% | 0% | 10 |

| Question about an action it found | Answered | Right, if answered | Always giving the most common answer |
|---|---|---|---|
| Which team | 95% | 90% | 64% |
| Short, medium or long | 67% | 71% | 51% |
| Did it work | 93% | 84% | 85% |
| Corner, throw-in, free kick or open play | 97% | 96% | 94% |

The last two are hardly better than always giving the most common answer. Asked for the right action within half a
second, the model scores 0.55 (F1); the version before it scored 0.53, and the first one, which had only seen simulated
matches, 0.32.

**Who is who, and where.** The same two matches, one picture in ten of all 100 minutes:

| | First match | Second match |
|---|---|---|
| Players that get a box (300 pictures of each) | 93% | 97% |
| Players put in the right team | 99% | 98% |
| Keepers known as keepers | 97% | 99% |
| Referee known as the referee | 96% | 69% |
| People beside the pitch wrongly put in a team | 9% | 4% |
| People beside the pitch called referee, linesmen included | 6% | 3% |
| Pictures in which the pitch is not found | under 1% | 4% |
| A player's place on the map is typically off by | 0.2 to 0.3 m | 0.4 m |

In the second match the picture leans by about 25 degrees when the camera looks at a goal. That is where the pitch is
lost. The referee of that match is the other weak point: three times in ten the referee is put in a team. Some of
those called referee beside the pitch are real linesmen, whom the published places do not name. The ball could not be measured
here, because its place is not published for these matches.

**Saudi matches (SAFF+).** One clip from each of eleven matches that were kept aside: night, low sun, hard light, a worn
brown pitch, a referee in a dark shirt. Nothing was trained on them or adjusted to them, and this version was tested on
them once. People and ball were marked by a stronger, slower network and corrected by eye:

| Still pictures | Version 6 | This version |
|---|---|---|
| People that get a box, those beside the pitch included | 91% | 93% |
| The smallest of them | 77% | 82% |
| Boxes around nobody, for each picture | 1.8 | 0.9 |
| The first guess for the ball is right | 66% | 73% |

| The same matches, as played | Version 6 | This version |
|---|---|---|
| Players that are found (of 1,362) | 94% | 95% |
| Those found that are put in the right team | 98% | 99% |
| Keepers that are found (of only 54) | 91% | 91% |
| Those found that are called keeper | 86% | 98% |
| Those found that are put in the right team | 90% | 98% |
| Referees and linesmen that are found (of 156) | 90% | 94% |
| Those found that are called referee | 71% | 96% |
| People beside the pitch that are found (of 134) | 74% | 79% |
| Those found that are called people beside the pitch | 69% | 86% |
| Those found that are wrongly called players | 12% | 4% |
| Pictures in which the pitch is found and less than 1 m off | 96% | 97% |

**The closer look** came after these two tables. Twice a second everybody is cut out as sharp as the video shows them, and a
small fourth network helps to say who is a player, a referee or somebody from beside the pitch. The same eleven matches,
once more:

| | Without it | With it |
|---|---|---|
| Referees and linesmen with the right name (of 156) | 141 | 140 |
| People beside the pitch with the right name (of 134) | 92 | 102 |
| Others wrongly called referee | 10 | 0 |

So it does not find more referees, but it no longer takes coaches for them, and names change 70% less often while a match
goes on.

**Five full Saudi matches,** by day and at night, none of them trained on. In twelve pictures of each, everybody was labelled by eye
and compared with what the app says about the whole match. Fully right means: found, with the right role and the right team.

| | Fully right | From match to match |
|---|---|---|
| Players | 888 of 965 (92%) | 88% to 96% |
| Keepers | 32 of 34 (94%) | 80% to 100% |
| Referees and linesmen | 99 of 108 (92%) | 71% to 100% |
| People beside the pitch | 114 of 187 (61%) | 51% to 85% |

Three of the matches were also used to compare versions; the last two were scored once each. The pitch was found in 97% of the
pictures or more. The weakest match for referees has black shirts at night and two teams in blue.

What still goes wrong most: the ball, players who stand close together (68% of those in a tight group are found), and people
beside the pitch who get no box. From match to match the people found range from 87% to 97%. In one match with a high, far
camera no keeper was found at all in the five pictures that show one, and in another the pitch was right in only 70% of the
pictures. Rain and fog were not tested. The actions were not measured on Saudi matches yet.

Three limits of these measurements:

- The matches come from one data set, filmed in Japan by a fixed camera that sees the whole pitch. A computer cut a
  moving view out of that, like a cameraman would. Television pictures can look different.
- The actions were not measured in other stadiums, with other cameras or shirts. Expect less there. The app takes it that
  one camera stays in one place; a broadcast that cuts between cameras does not suit it yet.
- It learned the actions from six real matches of the same data set, and two more set its limits. That is little: shots and
  saves are rare in them. Only the part that finds people, ball and pitch also learned from 73 short Saudi clips.

On four simulated matches that it had never seen (20 minutes, 681 actions) it scores 0.64 within half a second, a little
less than the version before (0.65) and the first one (0.67), which had only learned from such matches.

Speed: on 4 processor cores without a graphics card it works only a little faster than a Saudi clip in full HD plays, so
90 minutes take about 80. Version 6 needed 36 for the same: the new version looks at pictures with more than twice as many
points. It was not tried on a real AMD or NVIDIA card: none was at hand. The app compares the numbers from a card with
those from the processor before it uses the card.

## Start on Windows

**The app, ready to run.** Download `OnBall-windows.zip` from the [newest release](../../releases/latest), unzip it and start
`OnBall.exe`. Windows may warn that the publisher is unknown, because the app is not signed. This version can do everything
except training. Newer states between two releases are on the [build page](../../actions/workflows/build.yml), at the bottom
of each run, for those who are signed in to GitHub.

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
   | E | who is who, on or off | | |

3. **Who is who** draws a box around everybody that the app sees, in the shirt colour of the team, at every moment of the match
   and while it plays. If the two shirts are much alike, the lighter one is drawn lighter and the darker one darker.
   A double box is a goalkeeper, yellow with an R a referee, white and dashed a player whose team is not known, and thin
   and grey somebody beside the pitch. One line counts them, and the map shows where they stand, with a ring
   around a goalkeeper and a referee as a diamond. For a match that an earlier version analysed, press **Analyse** again.
   It takes about 16 MB on the disk for a match.

   ![Who is who, in a simulated match](docs/images/app-who.png)

4. If the yellow circle is not on the ball, **click on the ball** in the large picture. Right-click takes it back.
5. The small **map** under the list shows where on the pitch the moments happened, in the colours of the teams and with the
   far side on top. Click a moment to go to it. Where the ball or the pitch was not found, the app says
   that the place is not known.
6. **Counts** shows the table for each team and player, and saves it for Excel, with the separators that your Windows uses.
   Above the players you choose between what they did **on the ball** and their **running**. See below.
7. **Training**, see below.

Pass lengths: short is under 15 m, medium 15 to 30 m, long 30 m or more. A pass worked when a teammate touches the ball
next. A corner or throw-in is counted as a pass, and also in its own column.

**What the teams ran** stands on top of the table when the pitch was found: how far a player of the team ran in 90 minutes, on
average, the highest speed that one of them kept up for a second, fast runs (2 seconds over 15 km/h with 0.8 over 20) and
sprints (with 1 second over 25). For a match that an earlier version analysed, press **Analyse** again. Good to know:

- Only players in the picture can be measured, so runs and sprints are those that were *seen*. The last line says how many
  players of the team were followed at a time, on average over the whole film. The distance is their pace, carried over to
  90 minutes of film, pauses too. It is left open if hardly anything was seen.
- Compared once with GPS watches (20 minutes of one match, before the filter for jumps was added): distance 4.3% higher than
  GPS, 4.8% off for one player on average. The GPS data are by Synowiec, Nowak and Kamola,
  [doi:10.5281/zenodo.14867795](https://doi.org/10.5281/zenodo.14867795), CC BY 4.0.
- Compared once with the cameras of another company: team distance 2% to 3% higher over a whole match; in its second half,
  which had no part in choosing the method, 3% fewer fast runs and 20% fewer sprints. When several men sprint side by side,
  some of it is lost. For this the place of the camera was measured by hand, not found by the app.
- Both were filmed with cameras that see the whole pitch. With a camera that follows the ball, expect less.

![Counts](docs/images/app-counts.png)

**What each player ran** is under **Running**: minutes, kilometres and by how much they may be off, kilometres in 90 minutes, top
speed, fast runs and sprints, and for how much of the time the player was in view. The app gives everybody a name such as `A-7`. It
cannot read shirt numbers or tell when play starts and stops, so four things are yours:

1. For a whole match, press **Match times** first and enter when each half starts and ends in the video. Otherwise the warm-up and
   the break can count as playing time. In two full matches this made the kilometres of the first half 12% and 22% too high.
2. Select a player and press **Show in the video**: the app goes to a moment where the player is seen well, with the name in orange.
   Then press **Name the selected player**.
3. A player has another name in each half. Give both the same name, and they become one line for the whole match.
4. If somebody was replaced or sent off, select the player, press **Went off** and enter the minute of the video. From there on it is
   another player with a new name. If that was wrong, press Ctrl+Z, or give both the same name.

How good this is, tested once on two matches that had no part in making it (80 players, 25 minutes of each half, with those who went
off told to the app):

- Kilometres are 4.2% off on average, and 74 of 80 players are within 10%. If one gave everybody the same pace, it would be 7.5%.
  In one of the four halves it was 7.6%, and all too low.
- Against GPS watches (5 minutes of one match, 15 of 18 players): 3.3% more than GPS in all, 4.3% off for one player on average,
  top speed 1.4 km/h off. On the other three no name of the app stayed well enough to compare. A first run was void, because the
  video and the GPS were not laid over each other rightly. The camera saw the whole pitch, so this says nothing about the time
  out of view. The GPS data are from the same source as above.
- What a player ran while the camera looked elsewhere is an estimate, from the pace of the others at that moment. That is about half
  of the time, with a camera that follows the ball.
- Goalkeepers are in view too seldom for kilometres, so there is a dash. So there is for players who were hardly in view.
- In two full Saudi matches 69 of the 80 outfield places of the four halves had kilometres. For the others no name stayed long enough.
  There are no true distances for these matches, so how exact the numbers are was not tested on them.
- Fast runs and sprints are only those that were in view, so they are fewer than in reality.
- About 5 of 6 times that the app sees a player it gives the right name, so a single action can be on the wrong player.

### Without the app

```
onball analyse match.mp4 --out results\match1
```

This writes `counts.csv` (with what the teams and players ran), `events.csv` and `events.json`. Give every video its own folder. In `events.csv`, `metres along`
and `metres across` count from the centre spot, to the right and away from the camera; they are empty where the ball
or the pitch was not found.

## Training

The version that comes with the app learned the actions from simulated football and a few real matches from one data set.
**Your own matches are what makes it good.** Check one whole match first, then train, then check the next one: each time there
is less to correct. Four to seven matches are a sensible first goal.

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

- One steady main camera that follows play from one place suits it best. Replays and close-ups are not recognised as
  such and can add actions that did not happen.
- Teams are more reliable than players: two players of one team can be taken for each other when they cross or come back into the
  picture. Where the pitch is not found, a player gets a new number after a cut or after leaving the picture.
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
  -> closer    twice a second a sharp look at each person: player, referee or from beside the pitch
  -> team by the clothes; keepers, referees and people beside the pitch by where they stand too; player by following
  -> once all is seen: everybody is followed again, and gets one name for each half
  -> counts and running
```

Four small networks do the work. They are plain ONNX files and run through DirectML, CUDA or on the processor. The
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
corrected and converted for this. The finder also learned from 4,092 still pictures of 73 Saudi clips that the
owner of this project provided. Those pictures are not part of this repository.
