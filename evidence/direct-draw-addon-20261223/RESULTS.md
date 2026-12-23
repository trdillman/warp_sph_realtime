# Direct draw in the add-on: GPU checks, 2026-12-22

Tested code: add-on 4379286, SDK c9964e5. Private add-on zip built from that commit, sha256
`397522bc03e92eb61f440123eb699357eb9fe8059f29288cd5322eff39682c72`, installed into an isolated profile.
Stock Blender 5.2.0 LTS (fbe6228777e7), Vulkan, Warp 1.18.0, RTX 4080 SUPER, NVIDIA 621.14.
Runs went through blender-gate. Logs, results, gate receipts and screenshots are kept here (see "Retained files").

## Add-on (script-driven, not real mouse clicks)

| Check | Result |
|---|---|
| Solver state (positions, velocities, ids), direct vs normal route, 100k x 30 frames | bit identical |
| Same with an emitter (88,200 to 113,213 particles) | bit identical |
| Same at 4,000,000 particles x 3 frames | bit identical |
| Buffer on screen changed or handed to the solver (39 + 128 + 18 checked steps) | never |
| Picture, points | identical |
| Picture, spheres / liquid at 100k | 0.3% / 1.2% of particle pixels differ (more than 8/255) |
| Resize, Reset, Bake, Stop, file load, add-on disable and re-enable, quit while running | all released cleanly |
| Second window opened during a run, then closed | run continues; second window shows no particles on either route |
| Forced drawing failure mid-run | moves to the normal route, state bit identical at frame 30 |

Open: pressing Start while a second window is already open falls back to the CPU copy ("owner window is not
available"). The normal route does the same with direct draw off, so it predates this change.

One bug was found and fixed during these runs: the point shader was given nested lists for a matrix.

## SDK c9964e5

The window-release checks used for SDK PR 33 (main, quit, fallback): all 8 cases pass.
Direct-draw unit tests: 106 pass. Shared core 1.4 OK. Full suite on Windows: 1029 pass, 4 fail
(3 host-validation tests and the import-independence test, which also fail without this change in a
plain source checkout).

GPU time: about 7 minutes. Not run: the 20-minute soak (release preparation) and any speed comparison.

## Re-run after the bounded close drain (SDK fbfb48d)

Review finding on SDK PR #34: `close` could wait forever on stalled producer work. The SDK now
waits on a CUDA event for at most 5 s. Stock Blender 5.2.0, same PC, SDK file byte-identical to
fbfb48d (sha256 1cfe6354aa4c…), add-on zip sha256 8727f566276a…

- main phase: same as before. Every check passes except the two second-window Start cases
  (pre-existing, also on the normal route). Stop, file load, disable and forced drop all close
  `completed`.
- quit while running: exit 0, close `completed`.

The stall itself (timeout path) is covered by fake-GPU tests only; a hung GPU was not provoked.

## Retained files (all in this folder)

- `addon_check.py` (the check), `run.ps1`, `run-shared.ps1` (the drain re-run used a shared GPU
  lease), `build.ps1`, `build.log`.
- `runs/<name>/`: `result.json`, `stdout.log`, `exit.txt`, `at_exit.txt`, `bgate.json` (gate
  receipt, trimmed). `main1` and `main2` are the earlier failing runs, kept on purpose; `main3`,
  `big1`, `quit1` are the passing set; `drain-main`, `drain-quit` and `takeover-main` are re-runs.
- `screenshots/`: normal and direct route, three styles, from `main3`, at half size and 128
  colours. The pixel comparison in `result.json` used the full-size captures.

The user folder is written as `%USERPROFILE%`.

## Re-run after the takeover fix

Review finding on add-on PR #51: if the normal route failed to show its first frame while taking over,
its memory was dropped. Main phase re-run with that fix (`sim_session.py` sha256 87817e689076…, zip sha256
3968f37d1d5f…): same result as before, including the forced-drop and bake takeovers. The failure itself
is covered by CPU tests only.
