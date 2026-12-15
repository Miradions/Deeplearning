# Revised A1 poster — 15 December 2026

Final editable poster: `last_files/Poster_Block_Stacking_revised.pptx`.
Print export: `last_files/Poster_Block_Stacking_revised.pdf`.
Rendered review: `poster-preview.png`.
Copies of the two final files are also in the owner's Downloads folder; the
original `Poster Block Stacking.pptx` was preserved unchanged.

The main story is reliable two-block stacking. Changes from the supplied draft:

- Entered Carlos Gourine and Valentino Yang as the authors.
- Replaced the generic negative-first banner with a balanced two-block takeaway.
- Added a large real-policy grasp/carry/stack sequence and closer manipulation
  views, using the original verified PPO-from-BC seed-1 model. Native MuJoCo
  rendering uses brighter visualization-only colors/lighting; no trained actions
  or physical cube/arm poses were edited. Provenance is in `assets/`.
- Added a metric top-down diagram and explicit red/blue spawn ranges, minimum
  separation, yaw range and between-episode versus within-episode distinction.
  These are evaluated spawn ranges, not a maximum-reach claim.
- Prominently labelled 99.2% as the wide fixed-target, zero-yaw study with 595/600
  outcomes and a 10 x 20 cm red-cube starting region. Kept it separate from the
  later 98.2% both-random/yaw reference study.
- Relabelled the imitation-loss comparison as PPO plus decaying/sustained loss.
- Kept three-block stacking as a small exploratory sidebar, with its one-seed
  limitation, controller roles and negative correction pilot.
- Corrected speaker notes: GRU memory is within a placement, reset between
  placements. Historical PPO runs were on VSC; recurrent extension was local.

PowerPoint opens the new file without repair and exports a portrait A1 PDF.
All 42 native text boxes were checked via PowerPoint text bounds: zero
overflows. The PNG preview was visually inspected after the final corrections.
ZIP/XML/image relationships, authors and key scientific claims were checked.
`validation.json` records final hashes and dimensions. No new experiment or
training was performed for this poster revision.

`project-files/scripts/build_project_poster.py` builds native editable text,
cards, arrows and embedded assets while retaining the source KU Leuven master.
Pass the original supplied one-slide poster with `--source`; the file is never
overwritten. Charts/diagrams are deterministic matplotlib assets; simulator
screenshots are genuine renders. No generative image model was used.

## v3 review fixes (15 December 2026)

`last_files/Poster_Block_Stacking_revised_v3.pptx` (+ `.pdf`) edits the hand-edited v2 file
via `project-files/scripts/revise_poster_v3.py` (assets in `assets_v3/`). Changes:
added a BC-only bar (13/150 on 50 development poses per seed; marked as not the test set);
captioned the 98.2% (re-evaluated OOD reference) versus 98.0% (588/600, earlier ramp test);
fixed chart label collisions; larger same-episode intro frames with matching background;
tighter three-block tower crop; shortened hyperparameter text; added course/date line.
No experiment was run; all numbers come from archived results.

### v3 second pass (review feedback)

- Intro strip re-rendered from the same ramp400 seed-1 rollout with the native close-up camera
  (`project-files/scripts/capture_policy_frames.py`; steps 16/32/54 of 54, context 0 of
  `three_cube_diagnostic_v1`; frames in `assets_v3/frames/`). Frames now show grasp, lift over the target, release.
- BC-only bar is white with a dashed outline and labelled "(dev)"; footnote unchanged.
- Hyperparameter line restored in Methods; generalization caption cut to one short line
  (98.2% vs 98.0% provenance moved to the speaker notes); chart fonts enlarged.
- Conclusion now cites the BC-only result and the assisted three-block result.
- Checked against code: position scale 1.5 and canonical yaw +/-45 deg (`ood_generalization.py`).
