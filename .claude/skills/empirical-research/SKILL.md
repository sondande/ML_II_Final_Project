---
name: empirical-research
description: Judge a new request, idea, library, or claim by trying it against the project's principles and goals, and record the verdict in research/. Use before building anything whose value or feasibility is not already shown.
---

# Empirical research

Opinions, posts, and benchmarks run elsewhere suggest what to try. Only a trial in this project decides.

1. Write the question so that a result could answer it "no".
2. Read `PRINCIPLES.md` and `goals.toml`. If a principle already forbids the idea, reject it and stop. If a goal would move, name it.
3. Look for what already exists: an earlier note, a library, a dataset. Give each source, the date read, and whether you read it yourself or a summary of it.
4. Before running anything, write what result would mean adopt and what would mean reject.
5. Run the smallest trial that could show the idea is wrong, against how things are now. Keep the command, and repeat it if the result varies.
6. Write `research/0001-short-name.md`, with the next number:

```markdown
# 0001: The question

Date: 2026-01-31
Verdict: adopt
Cites: P1, G2

## Question
## Experiment
What ran, against what, and what would have meant no.
## Result
The numbers, and what was not tested.
## What would change this
```

The verdict is one word. `adopt`: build it as tried. `adapt`: build the changed version the trial supports. `reject`: do not build it. `ask`: only the owner can weigh it, and the note says what to weigh.

If the result shows that a principle or a goal is wrong, propose the change to the owner with this note as the reason. Finish with the factory's `check direction`.
