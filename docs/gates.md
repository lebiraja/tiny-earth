# Stage gates

Written before any test, from the same wording as `tinyearth/lab/gates.py`. **No gate has been run yet.**
The pass marks below are fixed; changing one after a run has to be recorded in `DECISIONS.md` with the reason.

Every gate runs on 20 seeds (1,000,000 + 1,000 x gate + batch, two batches of 10 worlds) that evolving never
uses, against a control that changes one thing and keeps the land, weather and seeds. `result` and `control` are on the same
scale; `interval` is the 95% bootstrap interval (10,000 resamples) of the paired difference `result - control`. Results go to `runs/lab/gate-<n>.json` and the Lab page.
Run one with `docker compose run --rm earth python -m tinyearth.lab gate <n>`. Gates 1 to 6 need an ancestor run;
they use the newest one that passed, else the newest one.

| # | Title | Question | Measure | Pass mark | Control |
|---|---|---|---|---|---|
| 0 | A steady world | Does the land stay in balance for 100 years without creatures? | Share of worlds whose energy and water books stay within 0.1% for 100 years and whose mean air temperature in years 91-100 is within 3 C of years 11-20. Speed of one empty 128 x 128 world. | At least 19 of 20 worlds, and at least 1,000 steps per second. Looking right in the browser is judged by eye. | The same worlds without sudden weather changes (storms, droughts, cold snaps). |
| 1 | Grazers evolve | Do evolved grazers live longer than random ones on maps they never saw? | Mean years lived by 32 placed grazers, counted up to 50 years; share of worlds with grazers left after 50 years, with no help. | The lower end of the interval (evolved minus random) at least as large as the control, so evolved at least 2x random, and grazers left in at least 80% of worlds. | The same number of grazers with random brains. |
| 2 | Hunters and hunted | Can grazers and predators last together on a 256 x 256 map? | Share of worlds in which both species are still alive after 50 years, no help. | At least 70% of worlds. | The same, with random predator brains. |
| 3 | Learning in life | Do the same evolved brains live longer when they can learn, while food moves? | Mean years lived by 32 placed grazers in 20 years, learning on, food patches moving one width a year. Repeated at food_shift 0, 0.5 and 2 for the note. | The interval of the paired difference (on minus off) lies above 0. If not, adjust how fast the world changes and repeat. | The same brains and worlds with learning off. |
| 4 | A family of humans | Can one couple found a people? | Share of couple worlds in which a third generation is born within 60 years. | At least 25% of worlds, and more than the control. | A couple with random brains. |
| 5 | Useful things | Are changed or joined things used more when their properties mean something? | Uses of made things per human year in 60 years; in the note, years lived by adult users against adults who never used one. | The interval of the paired difference lies above 0, and users live longer than non-users. | New objects get shuffled properties. |
| 6 | Passing it on | Do behaviours spread beyond the family and outlive their first user? | Kinds of made things per world used by at least three creatures outside the first user's close family, and used after the first user died, in 80 years. | The interval of the paired difference lies above 0. | Copying switched off. |

## Known weaknesses of these measures

- Gate 5: users may live longer only because they had more time to use things. The measure does not separate
  the two; the note says so with every result.
- Gates 1 to 3 place creatures as young adults from the newest saved moment of the ancestor run, so the
  population's age structure is not carried over.
- A gate that fails twice goes back to Lebi with the options (docs/plan.md).
