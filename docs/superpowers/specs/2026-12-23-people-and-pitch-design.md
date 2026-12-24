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

## Not in this work

Shirt numbers. Player names. Automatic offside.

## How it is judged

On 0850-0853, which nothing is trained on, before and after:
pitch: median error in metres and share of images with an answer; people: share of true players found, false boxes per
image, right team among all true players, right role; ball: share within 10 pixels and share of false places.
The matches 0950-0953 are used once, at the end. The engine may become at most 15% slower.
