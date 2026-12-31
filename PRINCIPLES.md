# Principles

The few rules that settle a choice here. Status: a draft until the owner agrees.

## P1: Prepare a photo the way training prepared it

A faster or simpler shortcut at serving time changes the answer without failing. This gives up speed. It settled that the app cuts an aligned face before measuring it ([research 0001](research/0001-serving-matches-training.md)).

## P2: Say how wrong the estimate can be

The app states its error and whom it saw little of. This gives up a confident-looking number. It settled the caption under the title.

## P3: Keep nothing that describes a person

Photos are read and not stored, and no face data is committed. This gives up easy re-evaluation from the repository alone. It settled leaving the images and label files of pull request 1 out of `main`.

## P4: Load only what has been verified

Every model file is checked against a hash, and pickles are replaced where possible. This gives up swapping a file in by hand. It settled converting the regressor to JSON.

## P5: A script decides what passes

A change is done when `make verify` passes. This gives up judgment calls, which go to a person.
