# Opt-in `STEWARD_*` flags

The flags below are off by default. The [default-path changes](#default-path-change) apply even when none is set. A flag is on when its environment variable is `1`, unless the table says it takes a value.

The "Used by" column lists the task and level combinations that turned the flag on. `all cases`
means the evaluation runner exported the flag for every case.

**World-side flags.** The flags marked in the World column change the simulated World (the
detections it reports, its rendering or its physics), not the robot's Ego. Results produced with
any World-side flag on are not directly comparable to results produced with the upstream World
defaults. `STEWARD_HOLE_FRAME_FIX` was exported for all cases, so this applies to every case.

## Ego and World flags

| Flag | Module(s) | What it changes when on | Used by | World |
|---|---|---|---|---|
| `STEWARD_ASSEMBLY_PINCH_FIX` | assemble, assembly_motion, esim, estimator, fasten | A stationary assembly registered while its body lay tipped keeps the observed tip roll and bakes it into size, holes and normals. A flip carries the full turn into hole positions (3D) and normals, keeps `tip_roll = pi` on a body it left upside down, and drops a stale post-flip record when the body is placed again. Grasp size for an assembly pick uses its lying extents. | all cases; chores/phase0, kitchen-cup/phase0, shuttle-cycle/phase0 | |
| `STEWARD_BLOATED_HELD_FIX` | esim | A held box far larger than its class prototype is not used as the held object's size. | toy-assembly | |
| `STEWARD_BOARD_BOX_FIX` | estimator | A single fused view may not cut an established screw-board box that fitted its prototype. | screw-board/phase1 | |
| `STEWARD_BOARD_GRIP_FIX` | esim, skills | Skips a grasp probe for a screw or driver when the pinch would close into the top of a screw board. | cobot-drive-screws/phase1-sam | |
| `STEWARD_BOARD_INSERT_FLOOR_FIX` | esim | Plans a toy screw's release at least 3 cm above the board hole entry so the fingers do not push it through the hole bottom. | cobot-drive-screws/phase1-sam | |
| `STEWARD_BOARD_KEEP_ID_FIX` | estimator | A latched screw board's id passes back to the track that now stands where it lay. | cobot-drive-screws/phase1 | |
| `STEWARD_BOARD_LATCH_FIX` | estimator | After `BOARD_LATCH_VIEWS` views read as a screw board, an unnamed track keeps that name. | cobot-drive-screws | |
| `STEWARD_BOARD_RELOCATE_FIX` | estimator | Moves an established board and the stale tracks of parts resting on it when repeated whole-board views agree on a new pose. | cobot-drive-screws/phase1-sam | |
| `STEWARD_BOARD_STEADY_FIX` | esim, estimator | One fuse may not move a named screw board more than 3 cm or swell its height; a toy screw is not taken as a holed support. | cobot-drive-screws/phase1 | |
| `STEWARD_BOARD_TRACK_FIX` | estimator | A part on a holed body, or a mask over a board and its screws, is not merged into the board. | screw-board/phase1 | |
| `STEWARD_BODY_COLLISION_MASK_FIX` | estimator | Includes collision geometry in the robot-body depth mask so rendered arm links without visuals do not become object tracks. | cobot-drive-screws/phase1-sam | |
| `STEWARD_BODY_TILT_FIX` | estimator, runtime | Hole normals of a fuselage follow its observed top-face pitch or the detection tilt. | toy-assembly | |
| `STEWARD_BOSS_REGISTER_FIX` | estimator | The screw board is registered to (or made from) its four hole bosses by a rigid layout fit. | cobot-drive-screws/phase1 | |
| `STEWARD_CARRIED_BODY_FIX` | fasten, skills | After closing on a part, a 12 cm lift probe checks whether a holed body rises with it; if so the part counts as fastened and the pick fails. | toy-assembly | |
| `STEWARD_CAR_ROLL_AXIS_FIX` | esim | Refuses place rolls that would set a side-holed car body on its nose; prefers docks along the body; `keepUpright` keeps a finished car upright. | toy-assembly | |
| `STEWARD_CLOCK_WAIT_S` (seconds) | runtime | Timeout of the robot clock wait (default 60 s). | all cases; cobot-bowl-on-plate, cobot-carry-to-counter, cobot-nest-bowls (phase1-sam) | |
| `STEWARD_DRAWER_OPENING_FIX` | esim, estimator | The drawer opening is measured from the observed front panel; planning uses it. | chores/phase1 | |
| `STEWARD_DRAWER_PULL_HANDLE_FIX` | skills | The drawer pull follows the handle where it was found, not where it was planned. | chores/phase1 | |
| `STEWARD_DRAWER_SPOT_GRID_FIX` | esim | Drawer place spots are searched over the whole open part, not only its middle line. | chores/phase1 | |
| `STEWARD_DRAWER_WALL_SLIVER_FIX` | estimator | Drops thin slivers of an open drawer's side wall boxed as objects. | chores/phase1 | |
| `STEWARD_DRIVER_BIT_LEFT_FIX` | esim | For a pitched drive, prefers a broadside dock that leaves the bit on the gripper's left; retains the other docks as fallbacks. | cobot-drive-screws/phase1-sam | |
| `STEWARD_DRIVE_PITCHED` | esim, pitched_drive, skills | Drives a screw with a held screwdriver on a pitched wrist (arms with `wrist_pitch_max > 0`). | cobot-drive-screws | |
| `STEWARD_DUAL_GRIPPER_FIX` | estimator, runtime | Reads per-link `grippers` from a dual-arm body that sends no `gripper` summary. | phase1-sam cases | |
| `STEWARD_EMBEDDED_SCREW_FIX` | esim, fasten | A screw inside a holed body's box is treated as driven into it, not loose on top. | toy-assembly | |
| `STEWARD_FASTENED_PARTS_FIX` | fasten, runtime, skills | Verified, welded attempts and sunk-head drives mark the screw and its part as fastened; a fastened part is not picked off its assembly. | all cases | |
| `STEWARD_FLIP_CLEAR_FIX` | esim, fasten | A flip refuses, naming them, while loose parts rest on the body. | all cases | |
| `STEWARD_FLIP_REFUSE_KEEP_FIX` | fasten | A flip that fails without moving the body restores its record and track. | toy-assembly | |
| `STEWARD_FLOATING_GHOST_FIX` | estimator | Drops small, unsupported tracks with few observations after 15 s without a view; keeps supported and established tracks. | cobot-drive-screws/phase1-sam | |
| `STEWARD_FRESH_SEAT_TIP_FIX` | runtime | Accepts an unconfirmed drive target when a raw view no more than 60 s old shows its tip upright within 5 mm of a hole on the mate. | cobot-drive-screws/phase1-sam | |
| `STEWARD_HANDOFF_PIXELS_FIX` | runtime | A camera takes over a region only when it images enough pixels of it. | screw-board/phase1, cobot-drive-screws | |
| `STEWARD_HELD_CLOUD_FIX` | estimator | Uses a whole in-hand RGB-D view of a toy screw to correct its horizontal grasp offset without changing its height. | cobot-drive-screws/phase1-sam | |
| `STEWARD_HELD_DRIVER_REFIT_FIX` | estimator | Re-centres a displaced or overlong shaft estimate on the held driver before using its endpoints. | cobot-drive-screws/phase1-sam | |
| `STEWARD_HELD_RECORD_SIZE_FIX` | stationary_assembly | A held body's overlay box leaves out the loose screws and its live box. | toy-assembly | |
| `STEWARD_HELD_SCREW_LENGTH_FIX` | esim, estimator | A held toy screw's endpoints come from its measured box, not the catalogue length. | screw-board/phase1 | |
| `STEWARD_HELD_SNAP_FIX` | estimator | Books a nearby same-category part at the pinch when it is substantially closer than the small track the pick targeted. | cobot-drive-screws/phase1-sam | |
| `STEWARD_HELD_TOOL_BOX_FIX` | estimator | A held tool's box extent is measured along its heading, not the world axes. | cobot-drive-screws | |
| `STEWARD_HIGH_CLOSE_FIX` | esim, skills | Retries a grasp that closed too high over a loose screw and releases it if the correction fails. On a screw board, only logs the high close. | cobot-drive-screws/phase1-sam | |
| `STEWARD_HOLE_FACING_FIX` | esim, runtime | Holes that open upward rank first when choosing the nearest hole. | toy-assembly | |
| `STEWARD_HOLE_FRAME_FIX` | hole_registration, world/sim | The World reports detected hole markers about the detection pose (OBB centre) instead of the body origin; Ego hole templates are centred to match. | all cases; chores/phase0, kitchen-cup/phase0, shuttle-cycle/phase0 | yes |
| `STEWARD_HOLE_FUSE_FIX` | estimator | Detection hole offsets hang off the fused track centre, not the latest detection's. | all cases | |
| `STEWARD_HONEST_RECEIPTS` | estimator, fasten, runtime, skills | Skill receipts are checked against a view taken after the motion (seat, flip turn) instead of the robot's own belief. | all cases | |
| `STEWARD_HONEST_WELD_FIX` | skills | An upright screw counts as welded only if its head sank. | toy-assembly | |
| `STEWARD_HUB_RELEASE_FIX` | esim | A held car wheel is released 3 mm over a hole of an inferred support. | toy-assembly | |
| `STEWARD_INSERT_EXIT_CLEAR_FIX` | skills | After insert release, retracts and backs the base away before lowering the arm to stow height. | cobot-drive-screws/phase1-sam | |
| `STEWARD_INSERT_HEIGHT_FIX` | esim | The insert release lift is capped from the hole's entry height. | toy-assembly | |
| `STEWARD_INSERT_LIFT_CLEAR_FIX` | skills | Raises the open fingers straight above the screw before drawing back, trying smaller rises if the full 12 cm is unreachable. | cobot-drive-screws/phase1-sam | |
| `STEWARD_INSERT_REACH_FIRST_FIX` | skills | Reaches and settles over the insert hole before descending when no higher approach is already planned. | cobot-drive-screws/phase1-sam | |
| `STEWARD_INSERT_RELEASE_FIX` | esim, skills | An insert aims the screw tip at the hole and lowers to the release height before opening. | all cases; chores/phase0, kitchen-cup/phase0, shuttle-cycle/phase0 | |
| `STEWARD_KEYFRAME_REDRAW_FIX` | runtime | Returns a stale segmented frame's keyframe slot so the next poll can redraw it, unless a newer frame has already booked the slot. | cobot-drive-screws/phase1-sam | |
| `STEWARD_LOOK_CLEAR_FIX` | esim, runtime, skills | Checks the turning circle before a look-around and moves straight to a clear spot if one is reachable. | cobot-drive-screws/phase1-sam | |
| `STEWARD_LOST_GRASP_FIX` | estimator, runtime, skills | Follows a merged target to a live track near the pinch. Releases a hold the Ego cannot book after a pick, or an unbooked hold on an extended arm before a look-around. | cobot-drive-screws/phase1-sam | |
| `STEWARD_MATE_TOP_FIX` | esim | A part aligned to a flipped stationary assembly is released at the assembly's top, not as if on the table. | all cases | |
| `STEWARD_MUTUAL_SUPPORT_FIX` | world/sim | Of two entities that support each other, only the higher rests on the lower. | toy-assembly | yes |
| `STEWARD_OBSERVER_GT_FIX` | observer | Diagnostic recorder on the observer side: records small objects' true centres, matched Ego IDs and errors, plus robot and gripper positions. It does not feed the Ego or change the World. | cobot-drive-screws/phase1-sam | |
| `STEWARD_OCCUPIED_HOLE_FIX` | esim | Never inserts onto a screw already standing in the hole. | all cases | |
| `STEWARD_PICK_LOWER_FIX` | skills | A pick lowers to the grasp lift and probes only its own target. | all cases | |
| `STEWARD_PICK_STACK_TOP_FIX` | esim | Refuses to pick a body something rests on, naming what is on it. | toy-assembly | |
| `STEWARD_PITCHED_FLAT_BIT_FIX` | pitched_drive | Projects a nearly flat driver's bit into the finger plane when choosing the pitched drive posture. | cobot-drive-screws/phase1-sam | |
| `STEWARD_PITCHED_SWEEP_FIX` | pitched_drive | Repeats the drive press at nearby reach offsets, returning to hover between presses and skipping unreachable offsets. | cobot-drive-screws/phase1-sam | |
| `STEWARD_PITCHED_TIP_LENGTH_FIX` | pitched_drive | Uses half the measured shaft length instead of half the padded box extent to locate the bit from the driver's centre. | cobot-drive-screws/phase1-sam | |
| `STEWARD_PLACED_ITEMS_FIX` | estimator | Keeps tracks the robot itself put down against per-frame drop rules. | chores/phase1 | |
| `STEWARD_PLACE_EXIT_CLEAR` | skills | After a place, drives back before lowering to stow height. | cobot-carry-to-counter | |
| `STEWARD_PLACE_LOWER_FIX` | esim, skills | A close or hole place lowers to the release height before opening. | all cases | |
| `STEWARD_PLACE_RAISE_FIRST` | skills | Lifts the load to the release height before driving in. | cobot-carry-to-counter | |
| `STEWARD_PLATE_EDGE_FIX` | estimator | A piece may stand slightly past a plate's edge and still count as on it. | cobot-bowl-on-plate, cobot-nest-bowls | |
| `STEWARD_PRE_RELEASE_SEAT_FIX` | runtime, skills | Checks the held screw's believed position just before opening. If it is more than 1 cm from the target hole, keeps the screw and backs out. | cobot-drive-screws/phase1-sam | |
| `STEWARD_RECORD_REFRESH_FIX` | estimator, stationary_assembly | A record written by the robot's own release is moved onto a fresh near view of the body. | all cases | |
| `STEWARD_REFRESH_MEDIAN_FIX` | stationary_assembly | With `RECORD_REFRESH_FIX`, follows the median of recent views instead of one. | toy-assembly | |
| `STEWARD_RELEASE_REST_FIX` | estimator | Books a small part released in the air above observed furniture at resting height instead of hand height; excludes releases over a screw board. | cobot-drive-screws/phase1-sam | |
| `STEWARD_RELEASE_SPAN_FIX` | estimator | Clears a released object's pre-carry span so later views associate with it. | screw-board/phase1 | |
| `STEWARD_RGBD_SEAT_FIX` | estimator | Keeps an RGB-D view of a small part at rest for the seat check. | screw-board/phase1 | |
| `STEWARD_RGBD_TIP_FIX` | estimator | Two upright RGB-D views confirm a toy screw's tip end. | screw-board/phase1 | |
| `STEWARD_SAM_BOARD_PRIOR_FIX` | estimator | Fits the catalogue board footprint to raised SAM depth points and absorbs its bosses. Rejects oversized held-screw regions, recovers a dropped screw at grasp and estimates standing screws' endpoints vertically. | cobot-drive-screws/phase1-sam | |
| `STEWARD_SCREW_HOLE_BLIND_FIX` | assets/generators, scene/fasteners, world/fastening | Gives board holes a 16 mm blind depth. A screw meeting the fastening criteria can weld to a single part without a second mating hole. | cobot-drive-screws/phase1-sam | yes |
| `STEWARD_SCREW_MATE_FIX` | esim | Excludes loose screws as mates and accepts a board hole aligned with a screw sunk below the estimated board top. | cobot-drive-screws/phase1-sam | |
| `STEWARD_SCREW_MERGE_FIX` | estimator | Two toy screws more than 6 mm apart are never merged. | all cases; cobot-drive-screws | |
| `STEWARD_SCREW_TIP_FIX` | estimator | A head-down toy screw keeps `tip_roll = pi`. | all cases | |
| `STEWARD_SEATED_TIP_FIX` | estimator | Counts a compact, upright-sized box as a standing screw in RGB-D seat and tip checks even when the boss ring widens the box. | cobot-drive-screws/phase1-sam | |
| `STEWARD_SEAT_TIP_RELAX_FIX` | runtime | Allows an unconfirmed, unheld screw to be driven if it stands at least as tall as it is wide within 1.5 cm of a mate hole. Previously observed tilt is still checked. | cobot-drive-screws/phase1-sam | |
| `STEWARD_SEG_NOMSAA_FIX` | world/sim | The World renders depth and segmentation without multisampling. | chores/phase1, screw-board/phase1 | yes |
| `STEWARD_SIDEBOARD_SPAN_FIX` | estimator | Two pieces longer together than any sideboard are not merged. | chores/phase1 | |
| `STEWARD_SMALL_PARTS_APART_FIX` | estimator | Small parts whose centres are far apart for their size stay separate. | screw-board/phase1, cobot-drive-screws | |
| `STEWARD_STACK_TOP_FASTENED_FIX` | esim, skills | A fastened part does not count as resting on its body. | toy-assembly | |
| `STEWARD_STALE_FRAME_FIX` | runtime | An older frame of the same episode is skipped, not taken for a reset. | cobot-bowl-on-plate/phase1-sam | |
| `STEWARD_TABLETOP_FILL_FIX` | providers/geometric_masks | Raised-plane reference from the lowest plane in view; oversized clusters split at 1.5 cm. | cobot-bowl-on-plate/phase1-sam | |
| `STEWARD_TABLE_MEMORY_FIX` | esim | Adds a median of recent table footprints to navigation obstacles where the current boxes leave a previously observed corner uncovered. | cobot-drive-screws/phase1-sam | |
| `STEWARD_TOOL_APART_FIX` | estimator | A hand tool lying among small parts stays a separate track. | screw-board/phase1 | |
| `STEWARD_UNGRASPABLE_GHOST_FIX` | esim, estimator, runtime | A track every pick of which missed (two or more) is dropped once fresh views do not show it. | chores/phase1, cobot-drive-screws/phase1 | |

`STEWARD_BOARD_LATCH_FIX` and `STEWARD_HELD_TOOL_BOX_FIX` are not in any task's settings file; the
cobot-drive-screws runs set them directly.

## SAM segmenter client settings

These change how the robot-side SAM client reaches the service, not what Steward does with the
masks. They were used for phase1-sam runs.

| Setting | What it changes | Used by |
|---|---|---|
| `STEWARD_SAM_OUTPUTS_FIX` | Asks the service for `scores` and `prompt` explicitly (newer services return only masks unless asked). | all cases |
| `STEWARD_SAM_URL_PROBE` | Probes the configured URLs once and starts from the fastest; hedges slow requests to the next URL. | phase1-sam cases |
| `STEWARD_SAM_HEDGE_S` (seconds) | With `SAM_URL_PROBE`, how long a request waits before it is also sent to the next URL (default 20). | operator setting |
| `STEWARD_SAM_PROBE_S` (seconds) | With `SAM_URL_PROBE`, how long the probe waits (default 15). | operator setting |
| `STEWARD_SAM_RETRY_FIX` | Retries a transient failure after 2, 5 and 10 s. | operator setting |
| `STEWARD_SAM_LOCAL_URL` (URL) | Puts this URL first for every request; the configured URLs stay as fallback. | operator setting |
| `STEWARD_SAM_CONCURRENCY` (count) | Overrides the segmenter's request concurrency. | phase1-sam cases |
| `STEWARD_SAM_KEYFRAME_THROTTLE` (`min_s,max_s`) | Spaces SAM keyframes while driving and while idle. | phase1-sam cases |
| `STEWARD_SAM_TIMING` | Logs the cost of each segmentation round to stderr. | operator setting |

## Default-path change

With every flag unset and ordinary task inputs, two changes affect task behavior:

- `assets/generators.py` `sideboard()`: the drawerless branch's `return` sat outside that branch,
  so `sideboard(drawer_width > 0)` raised `UnboundLocalError` before building the drawer model.
  The `return` now sits inside the drawerless branch.
- `authoring/service.py` and `world/goals.py`: `screw-board` and `cobot-drive-screws` use `screw-matchfree-2026-12-07`. With the board upright, each hole needs one upright screw within 2.5 cm in the board plane. Any screw can fill any hole, but a screw counts only once (`matchFree`). Yaw is reported but not checked (`yawFree`). The judge does not check insertion depth, whether a screw was driven in, or whether it welded. Verdicts for these two tasks are not comparable to upstream, even with every flag unset.

Explicit request options are separate from these defaults. Even without environment flags, `place` accepts `edgeKeep` to allow overhang, and `drive_screw` accepts `aimTip` and `aimTipDepth` to aim the bit rather than the driver body. Omitting these options retains the usual placement and drive calculations.
