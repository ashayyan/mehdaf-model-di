# Seeing who is who

## Why

Version 1 is the version that knows players and their team, goalkeepers, referees, people beside the pitch, and the pitch. On
five full Saudi matches players, keepers and referees are right nine times in ten. But the app only lists actions and what the
teams ran: whoever wants to try Version 1 on a match of his own cannot see any of it. This adds the view. The user approved
decisions of this kind in advance.

**Goal:** open a match, press Analyse, and see at every moment who the app takes for whom, on the picture and on the map.

**Not now:** correcting a role by hand, numbers or names of single players on the picture, saving a marked film (the encoder that
everybody can play is GPL), a list for spreadsheets with every person in every image, live pictures while the analysis runs.

## Ways that were weighed

1. **Keep what the analysis knows, and draw it (chosen).** `people()` already says it for every image; it is thrown away at the
   end. About 1.5 million rows for a match, some 16 MB on disk. Moving to any moment is immediate and shows exactly what the
   counts are made of.
2. Run the finder again for the picture on screen. Nothing to store, but no roles or teams: those need the whole match.
3. Write a marked film. Easy to share, but slow, large, and the encoder question is open.

## What is kept

`onball/shown.py`, class `Shown`: for each image (12.5 a second) of the video everybody who was seen, without second boxes and
without `nobody`:

- `box`: x0, y0, x1, y1 in the 640 x 360 picture, 1/16 px, 16-bit
- `role`: player (also those with role "", who play but nobody knows for which team), keeper, referee, outside
- `team`: 0, 1, or -1 when not known; the same numbers as in the events, so that names and colours of the teams fit
- `place`: metres from the centre spot in centimetres, 16-bit, or "not known" where the camera is not sure (`PLACE_SURE`), or the
  place is further than `BESIDE` beside the pitch; from the middle of the lower edge of the box
- `pitch`: for each image, whether the pitch is known

`Shown.at(i)` gives the people of image i, empty outside the film. `save(path)` writes to a temporary file and then swaps, as the
cache does; `Shown.load(path)` returns None if the file is missing, broken or from another layout. The engine puts it in
`Analysis.shown` (None if the finder does not see the pitch). A run that was stopped keeps what it has.

## In the app

- Analysis stores it beside the cache of the video, under the same rule as the events: a run that got less far than an earlier one
  changes nothing. If the disk is full the events stay and the app says what is missing.
- A button that stays down, **Who is who** (key **E**: H already answers "Saved"), under the large picture, on at first and
  remembered. It works while playing, stepping and sliding.
- On the picture: a thin box in the shirt colour of the team with a dark edge, so that it shows on grass and on white shirts;
  keepers with a double box; referees yellow with a small **R**; people beside the pitch thin and grey; players without a team
  white and dashed. The mark of the ball and of the acting player stay on top. The small pictures below stay clean.
- One line under the picture: "10 and 9 players, 1 goalkeeper, 2 referees, 6 beside the pitch. Pitch found."
- The colours of the teams come from the analysis: the middle shirt of all players of a team (`Analysis.shirts`). They were taken
  from the few players at the ball, where an opponent often stands too: white and dark green both became grey. Colours that are
  near each other are drawn lighter and darker. A new analysis brings new colours, but never in place of one the user chose.
- On the map: with the button down, everybody whose place is known at this image, in the same colours, on top of faint moments;
  a keeper with a ring and a referee as a diamond, because a team may play in yellow;
  clicking a moment works as before.
- A match that was analysed before: the button is off and says "Press Analyse again to see who is who."

## How it is tested

Without a real video wherever possible: `Shown` there and back, broken and old files, places; the engine test with the simulated
match compares `shown` with what `people()` said; the app tests show a made-up `Shown`, press E, step, play and look at the pixels and
the line. An old project opens as before. Measured: a whole match (1.5 million rows) loads in under a second, one image in under 5 ms,
and analysis is not slower by more than 1%.
