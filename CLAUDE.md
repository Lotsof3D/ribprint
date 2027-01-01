# ribprint: notes for AI coding assistants and contributors

ribprint is a local-only, rule-based tool (no AI model weights) that turns chest and
abdomen CT scans into 3D-printable rib cage models. It reads DICOM folders or
`.nrrd`/`.nii`/`.nii.gz`/`.mha`/`.mhd` files and writes `print_model.3mf`, STLs,
`viewer.html` and `report.json`. Many users are patients, often with slipping rib
syndrome, looking at a model of their own body.

## Rules that come first
1. **Patient safety.** Never let the app mislead someone about their own model.
   - Never show partial, old or empty results as if they were final. A failed or empty
     step says so in plain words and clears the old model. It must not show a blank
     view marked "ready", or the last scan's model.
   - Never quietly lower model quality. If a fix would make a worse model on some
     scans, it needs a visible warning or it doesn't ship.
   - Features that only change the display (previews, markers, highlights) must not change
     the exported files. Prove it with a test (see the `peek` checks in `tests/test_app.py`).
   - Say plainly what a model can't show. A still CT can miss a rib that only slips when
     the body moves, and a normal-looking model doesn't rule slipping rib out.
2. **Privacy.** Scans never leave the computer. Nothing written by the app (outputs,
   export folder names, logs, the anonymized copy) may carry patient details. This
   repository is public:
   - No real scans, screenshots of real scans or patient details in code, tests, commits,
     issues or pull requests. Tests use synthetic phantoms only (`tests/make_phantom*.py`).
   - The anonymizer (`scan_io.anonymize_dicom_folder`) blanks names, dates and free text
     by value type everywhere, nested sequences included. It renumbers UIDs consistently,
     drops overlays, and leaves out files that can't be cleaned (DICOMDIR, screenshots,
     burned-in text, non-image files), and the app reports what it left out. Keep it
     that strict. Widen it rather than add a fixed list of tags.
   - The troubleshooting log (`tlog.py`) is shared on public issues. Every line goes
     through `tlog.scrub` (paths, user and computer names, e-mails, UIDs), and paths the
     user picks are registered with `tlog.private` before anything can log them. Never
     log DICOM values or free-text series names (use `scan_io.safe_series_name`).
     `test_troubleshooting_log_keeps_patient_details_out` must keep passing.
3. **Builds.** Windows, macOS and Linux builds must all pass on every push to main.

## Commands
- Converter and segmentation tests: `python tests/test_phantom.py`, `python tests/test_ribtrace.py` and
  `python tests/test_canal.py`
- 3MF and browser-export tests (use Node.js when available): `python tests/test_threemf.py`
- Display stand tests: `python tests/test_stand.py`
- Desktop engine tests (and the page's code after a Stop, with Node.js): `python tests/test_app.py`
- NVIDIA graphics card option, with a stand-in for the card and the compiled kernels run
  instruction by instruction: `python tests/test_acceleration.py`
  (add `--require-gpu` on a computer with an NVIDIA card to run it on the real one)
- Run the app from source: `python -m ribprint.app` (add `--browser` to skip pywebview)
- Command line: `python -m ribprint SCAN OUTPUT_FOLDER` (`--anonymize-to FOLDER` for a shareable copy)
- Package: `pyinstaller packaging/ribprint.spec --noconfirm`. The packaged app is checked
  with `--self-test REPORT` (and `--window-test REPORT` on Windows and macOS).
- Pinned versions: `packaging/constraints.txt` (Python 3.10+; CI uses 3.13).

## Architecture and things not to break
- **Coordinates:** `scan_io.py` returns volumes in LPS `(z, y, x)` order (+x patient left,
  +y posterior, +z head). `mesh.py` turns them into `(x, y, z)` mm for export.
- **Tilted scans (`scan_io._tilt_warnings`):** slices are stacked straight, so a scan made
  with a tilted scanner comes out slanted. It is said, not corrected.
- **Segmentation (`segment.py`):** keep `masked_smooth` (no blurring bone into
  cartilage), `ridge_strength`/`thin_walls` (one-voxel cortical walls at the sternum and
  front rib ends), `contrast_blood` (dye-filled heart and vessels left out), and the
  live `peek` view read-only, holding masks only through `weakref`.
- **Two models from one search:** the app starts every scan with the model as found
  (`Session.model`), and the command line makes the one with the fixes. As found leaves out
  what `segment.guessed` names. Found walls and the marrow space inside them
  (`walled_in_marrow`, `ring_marrow`) stay in, and every text says that marrow is inferred, not
  seen. Marrow only counts where the scan shows the bone closed around it (`closed_shells`);
  an opening the scan doesn't close stays open. A brightness limit for "this opening is a
  wall" was tried and closed real openings plugged with cartilage: don't bring it back.
- **Faint rib walls (`ribtrace.py`):** adds no bone. It tells which part of what the fixes
  filled the scan backs up, by averaging the profile over a patch of wall and comparing it
  with places in the same scan where there is no bone.
- **Faint cartilage (`bands.py`):** follows a band from the end of a rib, one cross-section at a time, where
  cartilage is hardly brighter than muscle. It must never close a tear: `torn` (one layer of voxels of the
  unfiltered scan) and `tears` (a dark sheet at any angle, or part way) compare a place with the band to both its
  sides (`DIP_SHARE`), against grain measured in the scan's own muscle (`patch_grain`: CT grain isn't independent from voxel to
  voxel). Judge a change to these over many noise patterns, never one: a single pattern has pointed the wrong
  way. A tear as bright as muscle and one or two voxels wide can still be painted over, and the README says so.
- **Dark spots in found cartilage (`bands.gaps_through`):** a dark layer on a blurred copy only marks where to look. The seam
  where its two sides meet decides, in the unfiltered scan: it is cut when it is dark all along, with its sides read
  3.5 and 5 mm off. What isn't settled is left as found and marked. Every cut and doubtful spot is listed
  (`cut_report`), and the app counts only those in the height kept and not edited by hand since
  (`Session._dark_report`; the page asks again after such a change, and never leaves an old number standing).
- **Thin slanted walls at the rib joints are a known hole.** Averaging along the wall found most of them, but joined
  real breaks of 1 to 2 mm too, so it was left out. Test any new try against such breaks first.
- **Not only one person's scan:** the rules were once tuned on too few people. Grade changes on many labelled
  public scans (right, wrong and lost cartilage for each), and look at every loss in pictures before accepting it.
- **Calcium in cartilage** can't be told from bone by any safe rule tried so far (the best one cut real ribs), so
  the app warns (`CALCIFIED_MM2_ML`) and doesn't guess.
- **Contrast dye (`contrast_blood`, `dye_filled_parts`, `loose_organs`):** when in doubt, keep the bone. Bone
  with a hard shell beside bright blood was once taken out with it: whole ribs and vertebrae
  gone without a word. `test_strong_dye_leaves_the_spine_and_ribs` holds that, and the dye
  warning says that a missing bone can be the app's mistake. Solid, even bone (an ivory vertebra, a
  swollen rib) looks just like dye: a part in line with the skeleton is bone (`_in_line`,
  `test_solid_bone_is_no_dye`). Taking dye-lifted organ out of
  the cartilage (`organ_tissue`) can cut real cartilage at rib ends: what goes on from the end of a rib is given
  back (`from_ribs`, `at_ribs`), and the dye warning says that cartilage there can be missing. A free organ
  (`loose_organs`) only goes when the scan shows dye elsewhere too. Organs taken out of the bone still count for the outline in `deep_in_cage`, and a hand
  or arm resting on the body doesn't (`cage_bone`): get either wrong and real cartilage is missed.
- **Changing segmentation defaults:** synthetic phantoms aren't enough. Compare full,
  uncropped runs on real scans locally (never committed) before changing thresholds.
- **NVIDIA graphics card (`accelerate.py`, `filters.cu`, `filters.ptx`):** the card may only
  make the search faster. Its two kernels (smoothing and growing) must give the CPU's
  numbers bit for bit: doubles, SciPy's order of sums, no fused multiply-add (`--fmad=false`).
  `Driver.verify` compares them with the CPU at the start of every search and any failure
  sends the search to the CPU, worded as a slowdown, never as an error. Keep both. A
  card is used without being asked for (`accelerate.DEFAULT_MODE` is `"auto"`, the page
  starts on the same choice, and a test holds the two together), so that check is all
  that stands between a card that answers differently and someone's model. It became
  the default only after the check was seen to pass, and a search to run its card
  steps, on a real card (an RTX 2060, December 2026). A whole model from a real card
  has not been compared with the CPU's voxel for voxel. The README's download links
  give every push to main, so a change to the kernels or to how they are driven reaches
  people's cards at once: run `python tests/test_acceleration.py --require-gpu` on a
  real card first, or set the default back to `"cpu"` until someone has.
  After editing `filters.cu`, rebuild with `packaging/compile_filters.py`
  (`--fetch` first; it also writes `packaging/filters.sha256`; the build recompiles and
  compares). It uses NVIDIA's CUDA 9.0 compiler (2017) for `compute_30` on purpose: a
  driver only loads PTX versions it knows and a compiler can't write older ones, so
  this PTX 6.0 file loads on every driver from late 2017 on and every card from Kepler
  on. Don't move to a newer compiler to get a newer feature; that drops older drivers.
  NVIDIA's assemblers from CUDA 11.8, 12.9 and 13.5 (`ptxas` in PyPI's
  `nvidia-cuda-nvcc` packages) accept the file for every architecture each knows, up
  to sm_121, and the machine code has no fused multiply-add (December 2026).
  `tests/ptx_interpreter.py` runs the compiled file itself in NumPy, and the test
  requires every instruction in it to be reached. A step goes to the card as short
  launches (`Driver.launch`, `keep_pace`): a launch can't be interrupted on older
  cards, the screen waits for it, and Windows resets a card busy for about two
  seconds. Keep each launch to a few milliseconds and wait for it (`cuCtxSynchronize`).
  No CUDA Python package: the driver is called through `ctypes`, and only NVIDIA's own
  library is ever loaded.
- **Vertebrae (`spine.py`):** joints are only drawn where a dark line between end plates
  is seen (`find_joints`); never invent one to make the spacing look regular. Where no
  disc shows, vertebrae stay joined and `_check_spacing` notes it. The spine is its own
  mesh part ("spine", same filament as bone), split at mesh time from the bone mask.
- **Spinal canal (`canal.py`, label 7, part `spinal_canal`):** the space inside the spine's bone, filled in so that a
  slicer builds no supports up it. It is never the cord: a CT can't tell the cord from the fluid and fat round it, and
  every place it is chosen or seen says so in the same words (`viewer.CANAL_NOTE`, held by a test). Filling a wrong
  space (a hollow vertebra, a nerve opening) is worse than leaving a stretch open: where the walls don't settle it, it
  stays open and is named (`canal_info["missing"]`). It is in both models, and is fitted in once the other surfaces
  are finished (`mesh._fit_in`), so that not one point of them moves: smoothed along with them it drew the nerve
  openings in by millimeters. It takes no voxel of another tissue, but for bone that only a fix had put there: now and
  then one (`seal_rib_ends` most of all, in scans of the neck) takes the canal for marrow and fills it up. So
  `find_canal` looks twice, first without what `guessed` names, and what fills up the canal found then (`_plugs`) is no
  bone any more; `viewer.canal_words` says how much it was, and where. What only narrows it stays bone: a broken
  vertebra that bulges into the canal looks the same where its marrow is soft and its back wall faint. Where the two
  touch, or it closes nine tenths of the canal, they can't be told apart, so the app asks to compare with the slices.
  Two rules were tried and left out. Judging a plug level by level, by the wall in front of it, kept more of such a
  vertebra, but left a plate across the canal of a real scan and lost 46 mm below it. And lungs beside the spine as the
  sign that its lowest stretch is a hunched back, not a sacrum: gas in the bowel can look the same, and then a hollow
  sacrum is filled. The rules were worked out on 91 labelled public scans and graded on 24 others. Grade a change on
  scans it wasn't tuned on, and look at the weak ones in pictures.
- **Every kind of tissue is a part of its own** (`viewer.PART_STYLE`), so each can have its own filament. The files
  suggest only four (`viewer.SLOTS`), for a printer that holds four.
- **Mesh joins (`mesh.py`):** touching parts (bone, cartilage and discs) go through
  `joined_meshes`/`smooth_together` (shared vertices, windowed-sinc smoothing), so
  multi-color 3MF parts meet flush without shrinking. A loose piece the smoothing would
  shrink (or grow) by more than 15% (`MAX_PIECE_CHANGE`) is smoothed more lightly
  (`LIGHTER_PASSBANDS`), or as a last resort not at all, and
  loose pieces under the size limit are counted and said (`left_out_note`): either can be
  a detached cartilage tip.
- **Quick preview (`app/session.py`):** `_halve` uses a majority vote but keeps thin
  parts and calcium, so ribs aren't fattened and thin walls don't vanish.
- **One height range per build (`app/session.py`):** the height sliders stay live while a
  preview or an export is built, so `preview()` and `export()` read `z_range` once and pass
  it down. A click on an out-of-date 3D model still has to land on the slice clicked, and
  `slices_kept` has to name the slices the files hold.
- **Stop (`stopping.py`, `Session._run`, `_commit` and `stop`):** Stop frees the app at once
  and the step's thread ends by itself soon after, its work thrown away. Each step has its
  own record and stop flag, so an old thread can't touch a newer step. A step that can be
  stopped stores its result only inside `_commit` (Stop comes wholly before or wholly
  after), with all of it worked out first. Log and report progress through `Session.log`
  and `Session.progress`, never `self.job`, from a step. A new step waits for every older
  thread, so two never fill the memory, and work on the whole scan that a click starts asks
  `Session._room_for_big_work` first. Hold the lock only for a snapshot (`_split`), never for
  sums over the whole scan: Stop waits for it. `App.replace_preview` puts the old 3D model back
  after a Stop. `Stopped` is a `BaseException` so `except Exception` can't swallow it.
  Slow code calls `stopping.check()` often and uses `stopping.ndi`, which is
  scipy.ndimage with a check around each call. Never kill a thread, and never check
  between a graphics card launch and its wait. Exports can't be stopped once begun.
- **The page after a Stop (`web/app.js`):** `showAsBefore` puts back what `start` and
  `openSeries` put away, and names the scan it shows. A height or fix slider moved a moment ago
  is sent first (`sendChanges`), and a 3D model is only shown as up to date through `load3d`,
  which notices a change made while it was fetched. `tests/page_stop.js` runs the real page
  code against a stand-in server (part of `tests/test_app.py`, when Node.js is installed).
- **Sealed hollows in the print files (`mesh.fill_sealed_hollows`):** the hollows still in
  the surfaces, after the search's own recorded fixes, are what the scan showed. Filling
  them is only ever a choice (off by default), only in the one-color file, and only by
  removing walls proven to be sealed inside solid, so the outside never changes.
- **Display stand (`stand.py`):** only made when asked for, and saved last, when all of the model's own files are complete
  and nothing takes them away again (`pipeline._whole_or_nothing`): a Ctrl+C or a full disk while the stand is made must
  not cost the model. The model's files don't change by a byte (`test_model_files_are_the_same_with_a_stand`). It is made
  to touch the bone of the top pair of ribs and nothing else but the spine behind it, whether the print is made from the
  parts or the one-color file: `_held` lays the two surfaces on each other first (each is centered by its own outline, so
  a speck of metal in front of the chest puts them a centimeter apart). The top rib is found with its cartilage (`_first_rib`),
  and only then asked for enough bone: otherwise the next pair passes for the top one. Discs and the filled spinal canal
  are spine, and carry as little as cartilage (`SOFT_PARTS`). The last check (`_rests`) lets each
  of the two prints down on the finished stand by itself, without friction, put on straight and a little turned, and looks
  at whole triangles, not only at their corners. From the fit it takes only which ribs are the top ones: a print that
  slides, tips, never comes to rest, can be pushed off to a side or touches another rib gets no stand, and the reason is
  said (`NoStand`). Don't loosen it to get a stand for some model. The place for the post is looked for from the top of the
  model down, which a neck that leans forward or a voice box can end too early. When no ribs were found from there, it is
  begun lower (`_under_a_neck`), but not when they were found and can't be held: lower down come the next ones. The first
  public scans this was judged on show hardly any neck, so that was missed at first. They were also models from a test
  search that leaves out everything but the skeleton. Of the app's own models of the same 21 scans only 4 get a stand: in most
  of the others large vessels full of dye or the thyroid gland lie in front of the spine (17 to 19 get one with everything but
  the skeleton taken out). Judge it on the app's own models. The pair met first from below is taken
  for the top one, and nothing proves it: under a bent upper back some tries reach a lower pair. On the public scans each
  of those was refused, for too little bone or room, and every stand made holds the top pair that is whole. None of these
  told the top pair from the next one safely: bone right above the held rib, a separate rib higher up, its height, how far
  out it goes, and which ribs an earlier try found. The check doesn't try a print set down with one side low: a rib can
  then come to lie on the raised middle, and a small child's print at life size can slip off on one side (the README says
  how a print sits right). A loose piece doesn't hang on the stand: it is no rib and no spine, only in the way. The words
  on the base are only what was typed, never from the scan, and stay out of the report and the log (`NoStand.typed`). They are
  on the chest side, and the base goes forward from the balance point (`base_y`): with its middle right under it, the chest hung
  out over the words and they looked as if they were on the back. A quarter of the base must stay behind that point. The
  shapes are distance fields. The print is let down on the field, but the files hold a surface cut
  from it, so that is cut finely wherever an edge runs aslant (`farthest_off` in the test: once it was 1.3 mm off). The
  arm must lie flat on the bed (an edge rounded with a field that holds the face's own distance once left its back 0.4 mm
  in the air), and nothing in the field may lean out by more than 45 degrees (`sticks_out`; the surface cut from it has
  specks that are a little steeper). Judge a change on many rib cages, small children, models with shoulders and
  scans that go up into the neck included: the first ribs lie at another place in each.
- **Window icon (`app/__main__.py`):** `window_icon()` stays Linux-only. Passing a
  `.png` icon to pywebview on Windows kills the app with no error.

## Slipping-rib domain notes
- The key area is the front lower costal cartilage (ribs 8 to 10): overlaps, detached
  tips, subluxations.
- Gaps work both ways. Joining tissue across a gap (`repair.bridge_gaps`) can hide a
  real separation, and faint, thin cartilage the rules miss can make a healthy rib look
  detached. So only bone is joined. Cartilage never is: `repair.open_gaps` lists its gaps.
- Don't add silent repairs. Joins are recorded in `repairs` and `report.json`
  (`bone_joins`, next to `cartilage_gaps_open` and `loose_cartilage`), counted in the
  summary after a search, and colored on the slices by **show automatic fixes**. Nothing
  marks them in the 3D view (the user asked for the marker balls to go), so keep all three.
