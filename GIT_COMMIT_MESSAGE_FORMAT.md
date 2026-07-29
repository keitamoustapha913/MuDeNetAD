# Git Commit Message Format

All repository commits must use a detailed, bracketed subject followed by the
required explanatory sections.

## Required format

```text
[fix/chore/feat/...][scope] concise subject

[Summary]
...

[Details]
...

[Safety]
...

[Validation]
...

[Comprehension]
...

[Rollback]
...
```

The first line must identify the change type and scope. Keep the subject
concise, written in the imperative mood, and specific enough to understand the
change without opening the commit. Use lowercase change types such as
`feat`, `fix`, `chore`, `docs`, `refactor`, `test`, `build`, or `ci`.

The sections after the subject must describe the commit completely:

- `[Summary]`: State what changed and why it was needed.
- `[Details]`: Explain the implementation, affected files, behavior changes,
  and any relevant design decisions.
- `[Safety]`: Describe safeguards, compatibility considerations, data impact,
  and any known risks. State `None` when no special risks apply.
- `[Validation]`: List the checks, tests, commands, or manual verification
  performed. Include meaningful results and identify checks that were not run.
- `[Comprehension]`: Explain the concepts, assumptions, configuration, or
  operational details a maintainer needs to understand the change.
- `[Rollback]`: Give the precise reversal procedure, including the commit to
  revert and any generated artifacts or configuration that may need cleanup.

## Example

```text
[feat][training] add selectable frozen teacher architectures

[Summary]
Add an explicit teacher architecture option to the logical-module training
command so users can select the ResNet-18 or lightweight replication teacher.

[Details]
- Added the required `--teacher-arch` CLI option.
- Map `ResNet-18` to `FrozenMuDeNetTeacher`.
- Map `MuDeNetReplicate` to `LightweightMuDeNetTeacherReplication`.
- Updated usage documentation and smoke-test handling.

[Safety]
The architecture must be selected explicitly. Existing generated checkpoints
are not modified by the source change.

[Validation]
- Ran `python -m py_compile train_mudenet_logical.py`.
- Ran the MuDeNet replication smoke test successfully.

[Comprehension]
Teacher selection applies when loading a state-dict teacher. The selected
teacher remains frozen while the logical autoencoder and R2 network train.

[Rollback]
Revert this commit. Remove any checkpoints produced with the changed
configuration if they should not be retained.
```
