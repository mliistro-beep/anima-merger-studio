# Queue

The jobs that wait, run or ended, with their log.

[User manual](index.md)

## What it is for

The long jobs (merges, bakes, resizes, conversions, previews) run one after the other, outside
the window, so the window stays responsive and a job can be stopped. This page lists them with
their status (Waiting, Running, Finished, Failed, Cancelled) and progress.

## Using the Queue

- Select a job to read its **log**: what it did, the file it wrote, or why it stopped.
- **Cancel** stops the selected job. A file being written is removed, so nothing half-written
  is kept.
- **Remove finished** takes the jobs that ended off the list (the History keeps them).
- **Copy command** copies the same job as a command for a terminal.

Closing the window cancels the jobs still running or waiting, after a question.
