---
name: project-goals
description: Say how success is measured, for a whole project and for each part, in goals.toml. Use when starting a project, adding a part, or when nobody can say whether a change helped.
---

# Project goals

`goals.toml` holds numbers, because a goal nobody can measure decides nothing.

1. Name what the person using the project gets when it works. That is a goal with `part = "project"`. Have one to three.
2. For each part, add the goal that best supports one of those, and name it in `serves`.
3. Say how each is measured. Prefer `measure`, a command whose last printed number is the value. Use `by_hand` only when no command can, and say exactly what the person does.
4. Measure before choosing a target. Write the first measurement and its date in a comment.
5. Give each goal a `guardrail`: what someone could wreck to hit the number.

```toml
[[goal]]
id = "G1"
title = "A photo is ready to send"
part = "project"            # or a part, with serves = "G1"
follows = ["P1"]
at_most = 5                 # or at_least
unit = "seconds"
measure = ["python3", "tools/time_photo.py"]
guardrail = "The photo still passes every rule"
```

Run the factory's `goals` to see which are met. Never move a target to meet it. Change one only with a research note.
