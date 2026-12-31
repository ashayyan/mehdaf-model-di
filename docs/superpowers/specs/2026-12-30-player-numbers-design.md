# What each player ran

## Why

Version 1 tells what a team ran. Version 2 tells it for every player: kilometres, top speed, fast runs and sprints. The user asked
for this ("like SkillCorner") and approved decisions of this kind in advance.

**Goal:** press Analyse, open Counts, and see a table of the players with what they ran; give each a name once in each half, and
have one row for the whole match.

**Not now:** reading shirt numbers (only about one player in four can be read), finding substitutions, kilometres of goalkeepers,
correcting a single mix-up of two players by hand.

## How it works

1. `follow.py`: when the film is over, everybody is followed again, with what came after in view. Far fewer mix-ups than while the
   film is read.
2. `people.py` as before, on these numbers.
3. `names.py`: the pieces are handed out to eleven names for each team and half.
4. `running.each()`: what each name ran. What was not seen is estimated from the others at that moment.
5. `squad.py`: names with a label ("A-7"), what the user calls them, and who went off when.

## Ways that were weighed

- **Substitutions:** the program looks for them (found only when many men change at once, and wrongly at times); the user tells
  only the minute (then the wrong man was often taken for the one who left); **the user points at the player and tells the minute
  (chosen)**: the name is simply cut there. Working everything out again was no better than the cut.
- **Names over half-time:** tied automatically (right for 4 to 7 of 10), or **a name of his own in each half (chosen)**. Who gets the
  same label twice is one row, added up. This is also how a wrong cut is undone.
- **Players of the actions:** a second numbering beside the first, or **the same labels (chosen)**, so that passes and kilometres of
  a player stand in one row. An action whose player has no name, or one of the other team, has none.

## How good it is

The rule was written before the test, and the test was run once, on two matches that nothing was learned or chosen on: 80 field
players in four halves of 25 minutes, with the substitutions told as a user would.

| | needed | result |
|---|---|---|
| kilometres off, on average | at most 5 % | 4.2 % |
| players within 10 % | at least 90 % | 92.5 % |
| the same if everybody ran at the same pace | at least 1.5 times as much | 7.5 % |
| players with a row | at least 90 % | 100 % |

One of the four halves was much worse than the others (7.6 %, all too low); its published places also shake twice as much. The
range that the table shows held for 89 %. Kilometres of goalkeepers were off by up to 35 % (they are seldom in the picture), so the
table does not show them. About 83 % of a player's boxes carry his name, so single actions can be on the wrong player.

Against GPS (side view 2 of doi:10.5281/zenodo.14867795 by Synowiec, Nowak and Kamola, CC BY 4.0; the first 295 s, as far as the GPS
goes; rule written before): the sum of 15 players is 3.3 % over GPS (allowed: 0 to 8 %), players are 4.3 % off on average and 2.4 %
after taking out what all share (allowed: 8 %). The same pace for all would be 6.8 % off. Three of the 18 with GPS are not in it: on
two lay no name at all, on one only a third of its boxes. What limits this:

- It is the second run. In the first one no player was matched, since the axis across the pitch was upside down in the comparing
  script and the GPS ends 32 s before the film. Both were found with places only, and nothing else was changed, but kilometres
  had been on the screen by then. A helper had also seen two lines of these GPS files before.
- The camera stood still and saw the whole pitch, so the estimate for the time out of view was hardly tested.

## What is kept

- `*.who.npz` as before, with the name of each box as `names.py` gave it.
- `*.who.json` next to it: the names, their labels, when each took part, and what each ran. Only this file changes when the user names
  somebody or says that he went off. It carries a check sum of the names in the other file; if that does not fit, there is no table
  and the app asks to analyse again.

## In the app

- Counts, players: a choice between **On the ball** and **Running**. Running shows minutes, km with its range, km in 90 minutes, top
  speed, fast runs, sprints, and for how much of his time he was in view.
- **Show in the video** goes to a moment in which he is seen well. With Who is who on, the picture shows everybody's label.
- **Went off…** asks for the minute of the video. From there on it is another player, with another label. Nobody comes back: what had
  that name in the second half is the new player's too.
- Naming works as before, for several rows at once, and now also reaches the running numbers. Ctrl+Z takes it back, on this page
  too. After a new analysis it can not be undone any more, because the old labels may be those of others then.
- The Excel file of the counts gets the same numbers.
- A new analysis keeps the names that the user gave: all that was said if nothing changed, else by the boxes. Who went off then has to
  be told again, and the app says so. If two at the same time would get one name, only the one with more of the old boxes does. A
  checked action whose player only had a label gets the new label of the same box, or none.
- If a new analysis can not be stored, the names wait beside it for the next one.
- Where the pitch was never found there are no names. The actions then have the numbers of the first pass, as in version 1.

## Match times (added after a look at two full matches)

The halves of the tests had no warm-up and no break. In two full Saudi matches 7 to 10 people were still followed in the break, so
it counted as play: the first halves had 68.6 and 34.8 minutes in place of 47.7 and 29.8, and the kilometres were 22% and 12% too high
(second halves 6% and 2%). There is no true distance for these matches, so this says only what the extra minutes added.

The user tells when play starts and ends (`Squad.play`). Outside of it nobody has a team when the numbers are worked out, so the
measuring itself is the one that was tested. The numbers of the teams then come from the named players. A film of more than 50
minutes without these times shows a warning. The app does not guess them: a threshold would have to be chosen on these same matches.
