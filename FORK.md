# FreeHand fork

This fork of [microsoft/FreeHand](https://github.com/microsoft/FreeHand) adds Agent Client Protocol (ACP) support needed to run FreeHand with Fleet.

## What differs from upstream

The fork's `main` branch tracks upstream `main`. The `fleet` branch carries the fork version and the features listed below as they are merged.

| Feature | Branch | Upstream issue or PR | Status |
|---|---|---|---|
| ACP `session/list` | `tirish/2026-12-10-fh-acp-session-list` | none yet | In `fleet` |
| Opt-in system-prompt append over ACP | `tirish/2026-12-10-fh-acp-system-prompt-append` | none yet | In `fleet` |
| Opt-in mid-turn steering over ACP | `tirish/2026-12-10-fh-acp-steer` | none yet | In `fleet` |

A feature is removed from `fleet` when upstream ships an equivalent.

## Versions

A fork release adds a build suffix to the upstream version, for example `0.1.5+fleet.1`. Use the `fleet-` prefix for fork release tags, for example `fleet-0.1.5+fleet.1`.

## Rules for this fork

- Keep GitHub Actions disabled on this fork.
- Update `main` only by fast-forwarding from upstream.
- Each feature branch holds one change and its tests.
- The license and the third-party notices are the upstream files, unchanged.
