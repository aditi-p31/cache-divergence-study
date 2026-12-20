# Private operator note

Keep this in your own issue tracker or evaluation record. No return is required. Use your own wording. Record a neutral result, a failed setup or an unused check just as you would a decision change.

## Before the comparison

- Date, owner, intended update and who selected the workload
- Type of run (example, archived data or current evaluation), tool version and exact builds
- Who performed the run, who assisted and what the author supplied
- Ordinary decision rule and preliminary decision before seeing the paired result
- Planned sample, ordering, per-path minimum, any joint minimum, critical groups with their own separate jobs, scorer and controls
- How actual deployment and template will be checked for each request, and whether expected service fingerprints are pinned
- Which trusted records establish the trial, execution order, successful fresh responses and warm or cold state for every scored request
- Whether requests were serialized, or which service clock and execution intervals ruled out overlap and reordering

## After the comparison

- Observed case count, missing measurements, exclusions, exit, warnings and any uncertainty
- Private job attempt and protected settings used to reproduce any hold, with missed score floors distinguished from new losses
- Whether both builds passed the independent trace checks, including any missing, repeated or ambiguous joins
- For a service-backed release, the [trusted collector](COLLECT.md#require-both-trace-checks-in-one-job) process exit, JSON `exit_code` and `both_traces_checked` value for this run. Hold unless both codes are 0 and the marker is boolean `true`
- Which evidence, if any, differed from the ordinary check? Was an apparent difference reproducible?
- Actual decision, date and reason. Did the result change an action or add nothing?
- Existing record of any change, owner and date of next use, if planned
- On a later run, did the team keep, adapt or remove the check? Why?

Keep private files and paths out of external summaries. Share only an approved summary or public link if useful. Agree separately on naming the organization or quoting anyone.
