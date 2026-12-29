# Surface device-state maintenance, 2026-12-29

Runtime source candidate: `ebf70b88a78788a2a21d79c31f772ff8e1594719`, based on
`b9d6a491a224eef3772f2b11eaf34cb7bba0c19b`; PR #62.

CPU host suite: 947 passed, 68 skipped; Ruff passed; Pyright reported zero errors.
The Windows host used CPython 3.13.9 and the local Warp 1.19 host environment.
These results do not qualify the installed native GPU transport.

Review comments 5087975994 and 5087976016 identified three independent frame-wait
helper gaps: scene FPS edits, stopped sessions whose retained timeline looked
complete, and backward seeks before modal acknowledgement. The helper now uses
the session FPS and checks running state and acknowledged target before completion.
Five generator regression tests pass, including the combined FPS edit and backward-reset case. The original four unchanged tests fail against the
original helper at ebf70b8; see the negative-control log. No runtime package files
change in this follow-up.

Installed archives queued for native acceptance:
- Baseline b9d6a49: SHA256 2780c28e9d10cfb6892a7dad400d11e3fa8622d3a8a93f211e8b5e9393db1aab.
- Candidate ebf70b8: SHA256 617ac1192f205e3ed8a060c1623ed269978024a4b13e8d287ffbcabea018971b.
- Exact SDK: b59a468edc8ab9038779162624bb4cc74571cfd5, shared core 1.6.

Native jobs a55e16ed4988, 3d1df1dc1dd2, 939aa0d4d6fc and c4f5b647ff6d are queued
behind independently owned SpaceSim GPU processes. Their original source worktrees
are retained unchanged, including their original evidence helpers. This follow-up
is in a separate worktree. Native outcomes are pending and are not claimed here.
The queued cases do not exercise scene-FPS editing, stopped-state rejection or a
backward seek; those changes have host generator coverage above. Native proof of
the final combined helper remains a separate acceptance check.
