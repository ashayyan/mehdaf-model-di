# People, ball and pitch: design

**Asked for by the user (23 December):** better player detection, teams by colour, referees, coaches and substitutes
outside the pitch, the ball, and detection of the pitch itself, so that every event has a place on a map.

## What was seen on real matches (tuning matches 117093 and 132877)

- Boxes on goalposts and on the tight bends of the penalty arc and centre circle. Big players near the camera get two
  boxes on top of each other.
- Two teams by colour works in even light. White shirts in the shade look blue and go to the wrong team. The referee
  is often put in a team, and so are people beside the pitch and white posts.
- The ball is right in 83% of single pictures. Mistakes: boots, bends of lines, spare balls behind the goal.

## Parts

1. **Truth** (`training/scene.py`): for each image of a SoccerTrack half the true place of every line, player, team and
   keeper. The published cameras miss the paint by about ten pixels, so the camera is fitted to the paint.
2. **Pitch** (`onball/pitch.py`, `training/train_pitch.py`): a head on the finder's frozen features marks fixed points of
   the pitch. A camera is fitted to these points over time. Result per image: a function image -> metres with a
   confidence, or nothing. The finder's own outputs must stay exactly as they are.
   Metres: x along the pitch, y across, from the middle; y grows towards the side far from the camera. Boxes, goal and
   circles have fixed sizes; the length and width of the pitch are not fixed (default 105 x 68).
3. **People** (`onball/people.py`, `onball/teams.py`): shirt colour measured against the light on the grass beside the
   player, then two crowds of colour. For each track over time: `player`, `keeper`, `referee`, `outside` (coaches,
   substitutes, linesmen beside the pitch) or `nobody` (post, line), and team A, B or unknown. A keeper is whoever stays
   deepest near a goal over time, not who is near the post once; the keeper gets the team that defends that goal. After
   half-time shirt colour says who defends which goal. Without a pitch the colours alone must still work as today.
4. **Finder clean-up** (`onball/locate.py`): one box per person, no boxes on things that never move with the pitch; ball
   places that lie still on a line bend, on the penalty spot or well outside the pitch lose against moving ones.
5. **Engine, export, app**: events get their place in metres, a referee or coach never acts, and the app shows a map.

## Added when three pictures from Saudi stadiums showed what was missing

The first pitch head knew the grounds of its training matches and found almost nothing in stadiums it had not seen.

- **Painted pitches** (`training/grounds.py`): pictures of pitches drawn with many cameras, sizes, grasses, lights, kinds of
  worn lines and things that hide them. Real and painted pictures are learned from together.
- **Everything together** (`training/train_both.py`): ball, people and pitch are trained at once. The frozen features were
  too poor for unseen grounds. This gives up "the finder's own outputs must stay exactly as they are"; they are
  measured again in its place.
- **Worn paint** (`onball/pitch.py`): many marks that agree on one camera can stand for lines that are hardly there.
- **People side by side** (`onball/locate.py`): two cells next to each other are two people if both are sure (0.5) and their
  boxes lie 0.6 of a person apart. A lower limit was tried and gave two to four false boxes for each player gained.
- **Who sits behind the far line** (`onball/people.py`): his box reaches down into the pitch, and he often wears the
  clothes of a team. He is told by hardly moving along the line in eight seconds, while the finder is not sure of him.

## Results

On 0850-0853, whole halves of 25 minutes. The first column is the first joined version, before the points above.

| | First version | Now |
|---|---|---|
| Players put in the right team | 95.6, 97.2, 98.6, 97.9% | 95.9, 96.8, 98.9, 98.4% |
| Keepers known as keepers | 70.6, 71.0, 97.1, 90.5% | 73.8, 73.7, 96.2, 91.4% |
| Referee known as referee | 94.1, 79.8, 85.4, 80.9% | 94.8, 80.2, 83.4, 82.3% |
| People outside put in a team | 35.0, 21.5, 12.3, 12.2% | 20.1, 21.0, 6.2, 8.5% |
| Posts and lines put in a team | 3.5, 4.5, 9.3, 9.7% | 2.9, 1.0, 2.0, 5.8% |

- Finder: 93 to 94% of the players on the pitch get a box; 1.4 to 2.4 boxes per image are extra. When it is sure of the
  ball it is right in 94, 86, 97 and 96%.
- Pitch: an answer in 1535 of 1536 images; places of players are 0.28 to 0.42 m off (median), one in ten more than 0.8 to
  1.7 m.
- Three pictures from stadiums it never saw: 13 of 18, 20 of 23 and 12 of 18 visible points right (4, 3 and 0 at first). In
  two of them the camera is found, 0.2 and 1.5 m off. In the third, with a crowd in front of the goal, it is not, and
  some players in the crowd are missed too. Three pictures show a direction, not how good it is in general.
- Speed: 29 s for two minutes of video on 4 processor cores, 13% slower than before.

The limits were chosen on these same halves, so new matches will do a little worse.

**The matches kept aside** (0950-0953), looked at once with the finished version:

| | 0950 | 0951 | 0952 | 0953 |
|---|---|---|---|---|
| Players put in the right team | 97.5% | 97.8% | 97.9% | 97.3% |
| Keepers known as keepers | 89.4% | 93.3% | 48.9% | 95.6% |
| Referee known as referee | 84.7% | 86.4% | 73.0% | 50.2% |
| People outside put in a team | 14.3% | 20.1% | 49.4% | 16.4% |
| Posts and lines put in a team | 1.7% | 0.8% | 85.9% | 39.9% |
| Images without a camera | 1.0% | 0.3% | 43.4% | 11.2% |
| Players off, median (where there is a camera) | 0.35 m | 0.42 m | 0.93 m | 1.76 m |

In 0952 and 0953 the picture leans by about 25 degrees near the goals. The painted pitches lean by about one, so the finder
puts many marks several metres beside their places there, and no camera fits them. The camera step is not the reason: with
the true places of the points it finds a camera in all six lost images that were tried, 2 to 3 m off. Next: painted and real
pictures that lean. These halves are no longer unseen for the pitch and the people after this.

## Version 4: pitches that lean, and Saudi matches

What changed in the finder's training:

- Two in five painted pitches lean, by up to 30 degrees; one in five real training pictures is tilted.
- 532 still pictures of six Saudi clips. D-FINE-X (Apache-2.0) proposed the people and the ball, and the labels were
  corrected by eye. It only makes labels and is not shipped. Two clips from other stadiums were kept out.

What changed in the engine: before it follows the camera, it looks at 48 pictures of the video and learns one place of the
camera and one size of the pitch. After that only the direction and the zoom can change. This needs one camera in one place.

| | Version 3 | Version 4 |
|---|---|---|
| 0952 / 0953: images without a camera | 43% / 11% | 5% / 0% |
| 0952 / 0953: players off, median | 0.93 / 1.76 m | 0.82 / 0.35 m |
| 0950-0953: keepers known as keepers | 89, 93, 49, 96% | 93, 92, 93, 98% |
| 0950-0953: people outside put in a team | 14, 20, 49, 16% | 7, 6, 11, 5% |
| 0950-0953: referee known as referee | 85, 86, 73, 50% | 93, 90, 62, 47% |
| 0950-0953: actions, F1 within 0.5 s / 1 s | 0.499 / 0.553 | 0.497 / 0.555 |
| Al-Wehda / Al-Arabi: people that get a box | 70 / 78% | 79 / 77% |
| Al-Wehda / Al-Arabi: ball, first choice right | 23 / 69% | 40 / 71% |

The two clips' pitch, with the ground learned: within 1 m in all pictures, against 55 and 90% for a finder that had
learned leaning pitches but no Saudi pictures.

Worse than before: the referee in 0952 and 0953. Not solved: people smaller than 12 pixels (about 40% found) and people who
overlap (about half).

Tried, not taken: a second look at the far side at double size. It finds 80 to 83% of the people under 16 pixels instead
of 58 to 68%, but adds false boxes and costs four looks instead of one. It would need its own training.

## Version 5: more Saudi stadiums, and names that hold there

The finder also learned from 810 still pictures of 12 more Saudi clips, 1,342 of 18 in all. Four new clips and the two
from before were kept out. Changes in the engine:

- Teams: kits may be closer in colour, and of several ways to split them the one is taken that has about as many players
  of both teams in every picture.
- Referee: the one whose clothes nobody else on the pitch wears. Linesmen walk along the line and are called referees.
- The two halves of a person who got two boxes are joined.
- How far a camera may be off was worked out for the wrong places on small pitches; the camera was thrown away there.

| | Version 4 | Version 5 |
|---|---|---|
| 0950-0953: players in the right team | 98.2, 98.0, 98.0, 97.5% | 97.6, 97.7, 97.3, 97.2% |
| 0950-0953: keepers known as keepers | 93, 92, 93, 98% | 93, 94, 92, 98% |
| 0950-0953: referee known as referee | 93, 90, 62, 47% | 89, 90, 61, 53% |
| 0950-0953: people outside put in a team | 7, 6, 11, 5% | 6, 5, 20, 6% |
| 0950-0953: people with two boxes, per picture | 0.03, 0.02, 0.12, 0.11 | 0.07, 0.05, 0.33, 0.27 |
| 0950-0953: actions, F1 within 0.5 s / 1 s | 0.497 / 0.555 | 0.495 / 0.553 |
| 0952: pictures with a camera, whole half | 83% | 75% |
| 0952: pictures with the players within 1 m, median | 58% | 68% |

Version 5 is made for new stadiums, and gains there (see the README); on the matches kept aside it is level or a little
worse. In 0952 it gives a camera less often, but a right one more often. These halves have now been used by several
versions, so they are no longer a fresh exam.

Not solved: keepers, people beside the pitch near the camera, two boxes on one person, and pitches with faint lines.

## Version 6: a bigger finder, trained on a graphics card

28 more Saudi clips came in. 22 of them teach, 6 were set aside before anything was tried and used once, at the end. Four
older clips (practice) decided everything below.

- The finder's backbone is MobileNetV3 large instead of small: 13 MB instead of 5. The whole app needs a fifth more time.
  People found on the practice clips: 78% before, 80% with the small backbone and the new clips, 87% with the large one.
- Trained for 30 minutes on a rented card (`training/train_both.py --big`). The shipped weights are the mean of two
  moments of one run.
- Other shirts, shadows, and copies of people who hide each other (`training/vary.py`, `--vary`): no measurable gain on
  the practice clips (86.2 to 87.3% with and without). The shipped network was trained with them.
- The small backbone with larger pictures (960 instead of 640 columns) got worse the longer it trained: 80% after a third
  of the time, 68% at the end. It lost the people near the camera.
- People who stand just outside the near line for most of the time around, without walking along it, are no players,
  whatever they wear. On the four practice halves this halves such mistakes and loses 1 of 1,480 players near that line.
  The risk: a player who is seen only while standing still on that line, as at a throw-in, can be taken for one of them.

The exam on the six clips is in the README. Players in the right team, of all marked ones: 86.7% before, 90.3% now.
What got worse there: keepers found are called keeper less often (89 to 85%) and are more often in the wrong team, and two
of the six clips have more boxes around nobody (4.1 to 6.3 and 1.3 to 2.3 for each picture).

On 0950-0953, looked at once with the finished version (nothing about the actions was trained anew):

| | Version 5 | Version 6 |
|---|---|---|
| Players in the right team | 97.6, 97.7, 97.3, 97.2% | 98.3, 98.2, 98.3, 97.6% |
| Keepers known as keepers | 93, 94, 92, 98% | 92, 95, 97, 99% |
| Referee known as referee | 89, 90, 61, 53% | 95, 97, 76, 60% |
| People outside put in a team | 6, 5, 20, 6% | 7, 9, 5, 3% |
| People with two boxes, per picture | 0.07, 0.05, 0.33, 0.27 | 0.07, 0.06, 0.11, 0.11 |
| Actions, F1 within 0.5 s / 1 s | 0.495 / 0.553 | 0.532 / 0.581 |
| Simulated matches, F1 within 0.5 s / 1 s | 0.602 / 0.631 | 0.652 / 0.682 |

Worse: more people outside are put in a team in 0950 and 0951, and in 0950 slightly fewer keepers are known.

## Version 7: larger pictures, and a finder that sees who is who

44 more Saudi clips. 33 of them teach, 11 were set aside before anything was tried and used once, at the end. Ten older clips
(practice) decided everything below.

- **Roles are learned.** The finder has a fifth answer: player, keeper, referee or outside for everybody it sees. Each person
  is compared with the 40 likeliest people of the picture, because a referee is who wears what nobody else does. `people()`
  weighs this together with clothes and places; an answer the finder is sure of counts whatever somebody wears. A keeper in
  clothes that tell nothing gets the team of the nearer goal.
- **Pictures of 960 x 540** instead of 640 x 360, with the large backbone. Before any new training the same network found
  about 91% of the people on the practice clips instead of 87%. The training in this size added little to that, but took away
  a third of the boxes around nobody (1.54 to 1.05 for each picture). The small backbone had got worse with larger pictures.
  The pitch is still looked at in the usual size, and everything after the finder works in the usual units.
- Trained on a rented card: two runs of 38 minutes in the usual size, their mean, then 52 minutes in the larger size. The
  shipped weights are the mean of two moments of that last run.
- **As sure of the ball as before.** The first check on the matches from Japan showed fewer actions found than with version 6 on
  one half (0.514 instead of 0.533), although the ball was found more often. The larger pictures had made the finder less sure
  of the ball where it was right, and the ball path and the temporal network, which learned from the finder before, dropped
  those places. `training/ball_heat.py` turns the logits of the ball in the last layer (1.3 times, plus 2). It was chosen on
  0850-0853: the ball path is right in 96.5% of the images with a sure label (version 6: 96.4%, before the turn: 91.5%) and
  wrong in 2.4% (2.7%, 1.8%). Every other answer of the finder stays the same to the last bit, and so does the order of the
  places for the ball, so the exam below holds.
- **Price:** the finder needs 48 ms for a picture instead of 15 on four cores. A whole match of 90 minutes takes about 80
  minutes instead of 36 on such a computer without a graphics card, both measured alone on the same clip.

The exam on the eleven clips is in the README. By kind of match (version 6, then 7; keepers, referees and people outside: of
those found, the share that is called so):

| | People found | Keepers | Referees | Outside | First guess for the ball |
|---|---|---|---|---|---|
| Night (1 clip) | 92, 94% | 100, 100% | 55, 100% | 75, 100% | 57, 53% |
| Low sun, long shadows (5) | 91, 93% | 81, 96% | 79, 94% | 63, 82% | 69, 75% |
| Hard light, shadow of the stand (4) | 90, 92% | 87, 100% | 58, 96% | 74, 87% | 61, 73% |
| Worn brown pitch (1) | 95, 96% | 100, 100% | 93, 100% | 75, 100% | 75, 90% |
| Referee in a dark shirt (2) | 90, 92% | 60, 100% | 71, 90% | 55, 63% | 75, 79% |
| People close to the near line | 90, 92% | 76, 96% | 76, 93% | 64, 75% | 65, 73% |
| All 11 | 91, 93% | 86, 98% | 71, 96% | 69, 86% | 66, 73% |

Weakest: a clip from a high, far camera (87% of the people found, and none of the 5 keepers), a clip with a referee in black
and many people at the side (87% found, 44% of those outside called so), and one in which the pitch is right in only 70% of the
pictures.

On the matches from Japan (nothing about the actions was trained anew). Two of the four halves had been looked at once before
the heat of the ball was turned; how far to turn it was not chosen on them:

| | Version 6 | Version 7 |
|---|---|---|
| Actions, F1 within 0.5 s / 1 s | 0.532 / 0.581 | 0.553 / 0.602 |
| - better on each of the four halves, F1 within 0.5 s | 0.504, 0.533, 0.535, 0.549 | 0.520, 0.564, 0.559, 0.567 |
| Right team, of the actions found | 91.2% | 90.3% |
| Players that get a box, first and second match | 92.4, 96.8% | 93.4, 96.9% |
| Players in the right team | 98.2, 98.0% | 98.6, 98.3% |
| Keepers called keeper | 93.6, 98.0% | 97.4, 99.2% |
| Referee called referee | 96.1, 66.9% | 95.6, 69.8% |
| People outside put in a team | 8.2, 4.1% | 6.8, 2.8% |
| People outside called referee (linesmen among them) | 6.6, 6.5% | 41.9, 20.6% |
| Simulated matches, F1 within 0.5 s / 1 s | 0.652 / 0.682 | 0.635 / 0.661 |

## Version 9: 50 more Saudi clips for the finder, tried and not used

The app keeps version 7. Version 9 was better on Saudi film and failed the last check, on the people of 0950-0953.

Only the finder was new. Version 8 (36 more clips, role labels from the matches from Japan) named people worse and was not used,
but it was the start for version 9: 14 newer clips, 60 minutes for each of two runs, each without half of the new clips, and
15% of the windows laid on a referee or somebody beside the pitch. Its weights are the mean of both runs. Every rule
below was written before the numbers it judges were seen.

- **On the half that each run had not seen** it failed its rule: 1,641 of 1,725 players found (1,644 asked for, as many as
  version 7), and 215 of 276 people beside the pitch (220 asked for; version 7: 207). So a tie was not enough any more: it
  had to be clearly better on clips that nothing had seen.
- **Ten clips kept aside, once:** 1,593 of 1,788 people with the right role instead of 1,569 (8 more were asked for); 458 boxes
  around nobody instead of 558; the pitch less than 1 m off in 96.8% of the pictures instead of 91.8%.
- **Five full matches, once:** players 898 instead of 888 of 965, beside the pitch 125 instead of 114 of 187,
  keepers and referees the same, false players 2 instead of 1. The whole gain beside the pitch comes from one match; in the
  other four together it was 2 worse.
- **The ball failed its rule at first:** on 0850-0853 95.0% right and 2.6% wrong instead of 96.5% and 2.4%; 1.0 point less
  was allowed. Version 9 was ruled out for the app. Two repairs failed too: mixing the weights with those of version 7, and
  training the part for the ball alone. Afterwards the cause was found in the turn of the heat. `ball_heat.best()` takes no
  turn that is wrong more often than version 6 was, and so it had chosen a more careful one than version 7 has. With the
  turn of version 7 (1.3 times, plus 2) version 9 has 96.3% right and 3.0% wrong there. That was seen after the test and on
  the film used for choosing, so it proved nothing. A new rule with the same limits was written for 40 other minutes of
  these halves, which neither had been measured on, and both ran once with that one turn (11,278 images with a sure label):
  right 95.5% (version 7: 95.3%), wrong 4.2% (4.0%). So version 9 got the turn of version 7.
- **Actions,** 0950-0953, both versions once with the same code: F1 within 0.5 s 0.552 (version 7: 0.553), within 1 s 0.595
  (0.602), passes found 77.5% (78.7%), right team 91.5% (90.4%). At most 0.010, 2 points (passes) and 1 point (team) less
  were allowed.
- **Four simulated matches:** F1 within 0.5 s 0.629 (version 7: 0.635), within 1 s 0.658 (0.661).
- **People of 0950-0953: failed.** At most 5 points less were allowed for referees and keepers, 2 for the teams of players.
  In 0950 and 0951 the referee wears black on bright turf in the sun. Version 9 is less sure of the referee there (0.50
  instead of 0.70 for the usual box) and misses the referee in 5% to 6% of the pictures. By the usual count the referee was
  right in 75% and 74%, version 7 with the same code 96% and 95%.
- **One cause was a rule of ours:** a box on the centre circle or an arc that is less sure than others counted as a bend of
  the painted line. All 56 such boxes looked at in 0950 and 0951 were people. On ten Saudi practice clips the rule still
  removes shadows and letters of the broadcaster, so it stays, but it now spares whom the finder and the closer look
  together see as the referee. Goalposts and shadows are judged as before.
- **What that brings back:** with version 9, of 85 boxes looked at on practice film, 84 are the referee, all in three halves
  from Japan; the only one in the Saudi clips is a shadow. With version 7, 52 boxes in 0950-0953; of the 22 looked at 21 are
  the referee and one is a player. In the five full Saudi matches 71 of 8.6 million boxes change, and all scores stay the
  same.
- **With that change, on the same people** (those that version 7 finds; who is missed counts as wrong): referee 77%, 88%,
  77%, 63% in the four halves instead of 96%, 96%, 78%, 63%; keepers 90% instead of 97% in 0950. Counting only those that
  version 7 finds favours version 7, but by the usual count it fails as well (78% and 83% in the first two). No second
  repair was tried on these matches.
- **Beside the pitch the fall is the largest,** though the rule did not ask for it: version 9 misses 68%, 64%, 28% and 19%
  of those that version 7 finds, mostly dim people before a dark fence, and gives 22%, 21%, 51% and 59% the right role
  instead of 92%, 84%, 83% and 87%. So the gain beside the pitch on Saudi film does not hold everywhere.
- **For the next finder:** pictures of people in black on bright turf in strong sun, and of dim people before dark fences;
  and this check before the long ones.

The same check with version 7 and the code of today, instead of the code of version 7: beside the pitch 6% and 3% are called
referee (42% and 21%), and 9% and 4% are put in a team (7% and 3%).

## Not in this work

Shirt numbers. Player names. Automatic offside.

## How it is judged

On 0850-0853, which nothing is trained on, before and after:
pitch: median error in metres and share of images with an answer; people: share of true players found, false boxes per
image, right team among all true players, right role; ball: share within 10 pixels and share of false places.
The matches 0950-0953 are used once, at the end. The engine may become at most 15% slower.
