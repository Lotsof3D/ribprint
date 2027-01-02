### New in this version (since 0.3.34)

**No more winding support up the middle of the spine.** Left empty, the spinal canal is a shaft up the middle of the spine. Slicers build a thin support inside it, all the way up, where you can't reach to take it out. ribprint now finds the canal and fills it in, as a part of its own, in both models. The openings at the sides, where the nerves leave the spine, stay open. To get it, open your scan again in this version and make a new model.

* **It is the space, not the spinal cord.** A CT can't tell the cord from the fluid and fat around it, so this isn't the shape of the cord. It can't show a bulging disc, or a pressed cord or nerve.
* After a search, **Last search** in step 1 says from where to where the canal was filled in. Where ribprint can't follow its walls, it leaves the canal open and names that stretch. Your slicer can still build supports there.
* Now and then an automatic fix used to fill a stretch of the canal with bone by mistake, mostly in scans of the neck. Where ribprint finds the canal, it now undoes that and says how much it was, and where. If a vertebra is broken there, compare with the slices: bone pushed into the canal can look the same.
* Press **Spine** above the 3D model to hide the bone of the spine and see the canal and the discs in it. That only changes what you see.
* Don't want it? Uncheck **Spinal canal, filled in** in step 1 before you press **Find bone and cartilage**, or take it out afterwards with **Delete piece**.

We tried it on 24 public research scans with the spinal cord already marked in them. The canal was found in 23 of them, and no wrong space was filled. In the other one, dye in the canal is as bright as bone and shows as bone. We also sliced a model made from a real scan: the support inside the spine was gone.

**Every kind of tissue is now a part of its own.** The discs and the spinal canal are separate parts in `print_model.3mf`, next to bone, spine, cartilage, calcium and metal, so each can have its own filament. The file still suggests four filaments, for a printer that holds four. The README has [recommended colors](https://github.com/Lotsof3D/ribprint#recommended-colors).

**If you print from the STL files:** the discs are no longer in `cartilage.stl`. Load `discs.stl` and `spinal_canal.stl` as well.

**New: a display stand made to measure.** Check **Also make a display stand for this print** in step 4, and type the words you want on its base. It is a T-shaped stand that goes up inside the rib cage and is made to hold the print by its top pair of ribs only. Set the print size first: the stand fits only that size.

* **Many models can't have one.** Of 60 public research scans, 7 to 9 got a stand, depending on the print size. In 17 of the 60, the top of the scan cuts into the first ribs or leaves them out. When no stand can be made, the message after the export says why, and your model's files are saved as usual.
* So far it has only been fitted and tried on the computer. Check that the print sits firmly before you let go of it.

**New: File and Help menus** at the top of the window. **Save scan copy without patient details…**, **Troubleshooting report…** and **Save log…** are there now, and no longer in step 4.

**New: save your scan as one file.** **File → Save scan as one file (.nrrd)…** saves the open CT scan as one compressed file without patient details, which opens again in ribprint with the same images. It is still your scan: share it only privately with someone you trust, never on a public GitHub issue.

**New: a problem report with your scan, only for when you are asked for it.** In **Help → Troubleshooting report…**, open **The maintainer asked for my scan** to save one ZIP with the report and your scan, with known patient details removed. ribprint doesn't send it anywhere. Share it only privately with someone you trust, never on a public GitHub issue. The ordinary report still has no scan in it.

**Changed:** **Get this printed by Lotsof3D** opens the order form at its new address, [lotsof3d.com/ribprinted](https://lotsof3d.com/ribprinted).

As always, a normal-looking model doesn't rule slipping rib out: a still CT can miss a rib that only slips when the body moves.

### Earlier changes (0.3.34)

**Better rib cartilage, for more people's scans.** The search had been tuned on too few people. In this version:

* Cartilage that is hardly brighter than the muscle around it is now followed from the end of its rib. Before, a whole rib cartilage could be missing even though you could see it on the slices.
* Far less liver, bowel, heart and kidney is taken for cartilage or bone on scans with contrast dye.
* A small ECG clip or wire on the skin is less likely to make the search leave out cartilage near it.

We compared both versions on 27 public research scans with the cartilage already marked. On average 64% of it is found (59% before), with 30 ml of false cartilage (97 ml before). It varies a lot, from 38% to 88% found. Two of the 27 scans came out about 1% worse, and two got 3 to 4 ml more false cartilage. Many of these scans were also used while making the changes, so your scan can do better or worse. These numbers are from before the check for dark spots below was added.

**Fewer gaps closed by mistake.** Cartilage that looks torn on the scan could still come out in one piece. The search now looks for dark spots that split the cartilage, and leaves cartilage out there. We cut 41 made-up gaps of 3 mm or more into the cartilage of public scans: 2 came out closed, where 16 did before this check was added.

* Some of what is left out can be sound cartilage, because noise can look the same. Dark spots the scan doesn't settle are left as they are.
* The message after a search counts both kinds. Check **show automatic fixes** to see them on the slices: left out in white, left as found in black. `report.json` lists where they are.
* Smaller, partial or very faint tears can still be hidden, even where nothing is marked.

**Faster.** On our test computer with an NVIDIA card, a search of a sharp full chest scan takes a bit over half the time it did: about 5 minutes instead of 8.

**New: shrink the print to fit your printer by itself.** Open **Check it fits my printer** in step 4, type your printer's size and check the box. The print size is then set each time the 3D preview is updated, never above life size. It is off unless you check it.

**Best with sharp scans.** The app and README now say so plainly: slices of 1.25 mm or thinner work best, and 2 mm still works.

**New warnings,** shown only when they apply:

* The cartilage is very faint. A gap or tear in it can then be too faint to tell and be shown as cartilage, and a gap in the model can also be cartilage that is just too faint.
* Much of the cartilage has bone color on it. That is most often calcium, which is common with age, and CT can't tell it from bone.
* The slices are thick, so the model shows steps and can miss thin cartilage and small gaps.
* No discs are seen in a long stretch at the top of the spine.
* The metal warning now says which slices the metal is on.

**What it still can't do.** Very thin bone near the joint of a rib and its cartilage can be missed in both models. That looks like a hole or a gap, so check such a place on the slices before you make anything of it. Dye in the bowel or in small blood vessels can still show as bone. Grainy scans still give rougher models. Compare the model with the slices.

As always, a normal-looking model doesn't rule slipping rib out: a still CT can miss a rib that only slips when the body moves.

### Earlier changes (0.3.33)

**If you made a model from a scan with contrast dye, please make it again.** Dye can make blood as bright as bone. When ribprint took that blood out, real bone could go with it, without a warning. In one public test scan with very strong dye, four whole ribs and a large part of the spine were missing. In this version all of them are found. When the app notices dye, it now also says that a missing or cut-off bone can be a mistake of the app and not something in your body. It can miss dye, so compare the model with the slices.

**Better detection of bone, discs and cartilage.** This is about the model **as found**, before the automatic fixes:

* The inside of ribs, vertebrae and other bones is found far more often, so fewer bones look hollow.
* Thin bone walls at the rib ends are followed on the scan.
* More discs are found between the vertebrae, and fewer false ones.
* More of the faint, thin tips of rib cartilage are found, also behind a hand resting on the belly.
* On most scans with dye, less of the heart, blood vessels and kidneys is taken for bone.

We compared both versions on eight public test scans with labeled bones. On average, the share of labeled bone and cartilage that was found went up like this: ribs from 86% to 92%, vertebrae from 77% to 90%, breastbone from 55% to 77%, and rib cartilage from 77% to 79%. Some of these scans were also used while making the changes, so your scan can do better or worse.

**What it still can't do.** Where a scan shows no bone wall, the opening stays open in the model as found. One exception: a passage less than 10 mm wide that runs through every slice you keep looks just like the inside of a bone, so it can be colored in. Keep more of the height if you see that. On scans with dye, part of the liver, the kidneys or other organs can still show as bone or cartilage. Thick slices and grainy scans still give rougher models.

**New: every scan now starts with the model as found.** Before, the app started with the automatic fixes on. The model as found is what was found on the scan, and the program doesn't guess at missing bone. It can have hollow bones, open rib ends, gaps and loose parts, and those can print badly. They are not a sign of an injury by themselves. To switch back, choose **With the automatic fixes** in step 4: the program then also fills and closes what it guesses is bone, which usually prints more reliably. You don't need a new search, but you choose it again for each scan you open. The command line still makes the model with the fixes.

**New: Enlarge.** Press **Enlarge** above a slice view, or double-click its title bar, to make it as big as all four views together. That makes painting easier. Esc goes back.

**Clearer about gaps.** The lowest front ribs often end free in the model, because a CT can't tell the soft tissue that holds ribs together from muscle. A gap in the model is not a sign of an injury by itself. It can also be real, so compare it with the slices and ask your doctor.

**Removed: Lasso delete.** To take something away, use **Click to delete** on the 3D model or **Delete piece** on a slice for a whole bone or piece, **Erase** for part of one, and **Remove loose cartilage specks** for tiny loose bits. Undo works for all of them.

As always, a normal-looking model doesn't rule slipping rib out: a still CT can miss a rib that only slips when the body moves.

### Earlier changes (0.3.32)

**Stop now works right away.** Before, Stop waited for the current part of the work to finish, which could take a minute or more on a big scan. Now the app is ready again within about a second, and everything is as it was before the step you stopped, including your 3D model. The stopped work can take a little longer to end in the background. If you start something new before it has, the box says it is waiting for that first. Making the print files still can't be stopped once it has begun.

**Removed: Join small gaps in cartilage.** Joining a gap could hide a real separation, and it was already off unless you turned it on. The automatic fixes no longer join any gap in cartilage. The command line options `--join-cartilage-gaps` and `--leave-cartilage-gaps` are gone too. If you made a model with joining turned on, open the scan again in this version and make a new one.

**Removed: Spots to check, and the colored balls in 3D.** Gaps are no longer marked in the 3D model: not the short gaps left open in cartilage (pink), and not the gaps joined in bone (green). A model without marks can still have gaps. Here is where to find them now:

* After a search, the message at the bottom and **Last search** in step 1 say how many short cartilage gaps were left open and how many bone gaps were joined.
* Check **show automatic fixes** under the slices to see joined bone in green. The slider **Bone joined across gaps** in step 4 takes those joins out again.
* `report.json`, saved with the print files, lists where every gap and every join is.

A gap can be real, or tissue too faint for the scan to show, so compare the model with the slices.

If you never turned joining on, the search finds the same bone and cartilage as in 0.3.31, and the print files keep the same shapes.

**Fixed:** `report.json` said that joined bone was joined to cartilage. It now says bone.

As always, a normal-looking model doesn't rule slipping rib out: a still CT can miss a rib that only slips when the body moves.

### Earlier changes (0.3.31)

**Simpler tissue search.** The five extra cartilage sliders, experimental tracing and the `--detail-cartilage` command line option are gone. Setting some sliders to zero could make the search miss faint cartilage. Setting **Maximum gap** to zero also turned off the marks for possible cartilage gaps.

If you changed any of those five sliders or used experimental tracing, open the scan again in this version and make a new model. Don’t rely on the old one for thin cartilage or gaps.

The default search stays the same. **Automatic noise compensation** is still on by default, now beside the other checkboxes in step 1.

**Fixed: some thin loose pieces came out blocky.** Version 0.3.30 left a loose piece completely unsmoothed if smoothing would change its size by more than 15%. That kept small loose tips from shrinking, but made larger thin pieces, such as a partly hardened voice box (larynx), look torn and jagged. These pieces now get lighter smoothing, which changes their size by at most 15% compared with no smoothing. The very thinnest ones can still look a little rough. Small loose tips can come out slightly smaller than in 0.3.30: a made-up 5 mm piece keeps 87 to 90% of its volume.

As always, a normal-looking model doesn't rule slipping rib out: a still CT can miss a rib that only slips when the body moves.

### Earlier changes (0.3.30)

**Fixed: small loose pieces could shrink to slivers.** Smoothing the surfaces took most of the size of small pieces that touch nothing else. A made-up 5 mm piece of loose cartilage kept only 15 to 32% of its volume; in 0.3.30 it kept 91 to 95%. A loose piece that smoothing would change by more than 15% keeps its unsmoothed shape, so it can look a little rougher than the rest of the model. If you are looking for a small detached cartilage tip, open the scan again in this version and make a new model.

**New: ribprint says when very small loose pieces are left out.** Loose bone under 0.1 ml (a ball about 6 mm across) and loose cartilage under 0.03 ml (about 4 mm) are still not in the separate parts. The app, viewer.html and report.json now say how many were left out and how big the largest was. Most are specks, but one could be a small broken-off or detached tip, so check the slices.

**New: a warning when a scan was made with the scanner tilted.** In some DICOM scans each slice sits a little to the side of the last. ribprint stacks the slices straight, so the model comes out slanted, and until now nothing said so. It now warns you when you open the scan, in viewer.html and in report.json. It can't straighten these scans yet: choose another series, or ask for one without tilt. If you made a model from a tilted scan with an older version, don't rely on its shapes, angles or gaps.

As always, a normal-looking model doesn't rule slipping rib out: a still CT can miss a rib that only slips when the body moves.

### Earlier changes (0.3.29)

**New: a warning when slices seem to be missing.** If a DICOM scan has missing, doubled or unevenly spaced slices, the model's height and shape can be wrong there. ribprint now says so when you open the scan, in viewer.html and in report.json. It can't notice slices missing at the very top or bottom of the scan, or a scan where exactly every other slice is missing.

**Fixed: a scan split over several folders could open with only some of its slices.** Slices of the same series in neighboring folders are now put back together, and copies of the same slice are used once.

**Fixed: an export that fails part-way no longer leaves files that look finished.** Its new folder is removed, or marked INCOMPLETE if it can't be. The command line also refuses an output folder that already holds a model, so files from two models never mix.

**Safer: patient details.** The copy without patient details now blanks every field in the patient section of each file, including ones such as smoking and pregnancy status. The troubleshooting report now also hides the names of folders and files inside the scan folder; before, a folder named after the patient could show there. If you shared a troubleshooting report or a copy made with an older version, check it for these details.

**Fixed: `--anonymize-to` with a single-file scan** (such as .nrrd) copied nothing. It now handles these files.

### Earlier changes (0.3.28)

**Advanced cartilage settings.** The scanning controls are grouped under **Advanced settings** with clearer explanations, individual reset buttons, a pending-search reminder and saved slider values restored when reopening a scan.

**Automatic noise compensation.** Grain is measured before cartilage detection. Above 10 HU, the cartilage search applies 0.9 mm of additional in-slice smoothing. It keeps the original CT and threshold values, shows the measured noise and advises checking the slices. Turn it off in Advanced settings or with `--no-cartilage-noise-compensation`.

**Better scan recommendations.** When a folder contains comparable series from the same study, ribprint samples a central slice and can recommend a matching reconstruction with substantially less grain. The selection remains changeable.

**More cartilage review tools.** Cyan highlights show detected cartilage whose original CT brightness is below the clear cartilage threshold. Gap review shows endpoint distance and median gap brightness. A cartilage bridge is held open when a continuous dark stretch of at least 1 mm appears between its ends.

**Cartilage search improvements.** A leak into an oversized region no longer discards unrelated faint cartilage tips. Experimental cartilage tracing can also follow faint edges next to clear cartilage when the scan is clean enough.

These changes have passed the full synthetic regression suite and were compared on matching real CT series. The real scans show improved consistency, which does not by itself verify anatomical accuracy.

### Earlier changes (0.3.26)

**Fixed: a rib cut off by the edge of the scan showed as a hollow tube with an oval hole.** Where the scan stops part way along a bone, such as a low rib running on below the last slice, the marrow inside was open at the cut, so the fill for bone insides left it alone and the slanting cut showed as an oval hole with a thin rim. The scan's first and last slices now count as a wall when bone insides are filled, so a cut bone ends in a solid cut face. Real openings in a bone are still left open, and the fill shows under **show automatic fixes** and on its slider as before.

**Fixed: "Check it fits my printer" kept disappearing.** The box was hidden whenever the print size wasn't up to date: before the first 3D preview, and after every paint stroke, delete, undo or change of model. It now stays in step 4 once bone and cartilage are found, so you can always type in your printer's size. When the size is out of date, it says to press **Update 3D preview** instead of vanishing. Also fixed: moving the height sliders while an export or a 3D preview was being made could bring back the size from before the move, and the fit check could say the old size fits. A size is now shown only if nothing has changed since it was worked out. **Shrink every part together** still appears when the model is too big.

**New: skin markers shown in 3D.** Some scans are taken with a marker taped over a sore spot: a small metal bead, a vitamin E or D capsule, or a plastic marker. None of them is ever part of the model, but the 3D preview now shows them where they lay, with a **Skin markers** button to hide them. Metal found at the skin or outside the body (metal markers, ECG leads or pads, cables, jewelry) is purple; it used to be thrown away. Possible markers that aren't metal are teal: small lumps on the skin that read like an oil capsule or a plastic marker and aren't covered by skin, so a nipple, a mole or a skin growth doesn't count. They are picked out by size, shape and brightness only, so check each one on the slices: a lump on the skin can be something else, and a marker can be missed (one flattened against the skin, or one on a thick-slice scan). A lump has to be solid enough to be a marker, so a thin or fuzzy wisp blurred with the air (a nipple, a fold of skin against the table pad, hair, the edge of a gown) isn't flagged. This part is new: it has been checked on made-up scans and on one real scan without markers (where it now flags nothing), not yet on a real scan with one. Markers go into the print files only if you check **Print the markers and metal on the skin** in step 4, which is unchecked to begin with and again for each scan you open. Checked, they are saved as skin_metal.stl and skin_markers.stl, as parts of their own in print_model.3mf (on the metal's gray filament) and in the one-color model, and the print size and fit check include them. Pieces that don't touch the model need supports. A marker shows where it was put on the skin, not what is under it.

**Fixed: after painting, the 3D model had to be rebuilt before you could click to the next spot.** A click on the 3D model takes you to that spot on the slices. That now also works while the model is out of date, so you can paint one rib, click the next rib on the model and keep painting, and press **Update 3D preview** when you want the model to show your changes. Until then the 3D view says it is out of date, and deleting in 3D waits for the update. If the spot you click has since been left out with the height sliders, the app says so instead of jumping somewhere else.

**New: an NVIDIA graphics card can speed up the search.** Two slow steps of finding bone and cartilage, smoothing the scan and growing a margin around what was found, can run on an NVIDIA card. Under **Processing** in step 1, **Automatic** uses a card for the big steps when the computer has one, and **CPU only** never does. Only the speed changes, never the model: the card does the same sums as the processor, and at the start of every search ribprint tries it on a small made-up volume and leaves it alone if a single number differs. If the card fails part-way, that step is done again on the processor. Without an NVIDIA card, and on a Mac, everything runs as before. Most NVIDIA cards from 2012 on can help (a GeForce GTX 650 or newer, including every RTX), with an NVIDIA driver from late 2017 or newer. The card gets its work in pieces of a few milliseconds, so the screen keeps redrawing while it works, and a card that turns out much slower than the processor is left alone. The app and report.json (`processing`) say what each search ran on.

**New: fill the sealed hollows in the one-color model, if you want to.** Sealed hollows are closed pockets inside the model, mostly marrow space, that can't be seen from outside. They are part of what the scan showed, so they stay in unless you check **Fill sealed hollows in the one-color model** above **Export print files** (it is unchecked every time the app starts). all_parts.stl, and the one-color download in viewer.html, are then saved with those hollows filled in solid, which suits printers that can trap liquid resin in them. The outside of the model stays exactly the same, a hollow with a loose piece inside it is left as found, and print_model.3mf and the separate part files keep their hollows. report.json (`hollows_filled`) says how many were filled and how much solid that added. On a 0.8 mm test scan that was 17 hollows and 6 ml in a 1,467 ml model. From the command line: `--fill-hollows`.

**Fixed: moving the height sliders while the print files were being saved** could make report.json name the new height range instead of the one in the files. Each 3D model and each export is now made from the height range it started with, all the way through.

**Less memory for the 3D model and the print files.** Making the surfaces needs less memory at its peak (on a 455-slice test volume, the step that prepares the quick 3D preview went from about 430 MB to about 80 MB).

**Changed: opening a folder with many files** shows a box that counts the time while ribprint looks for the best series, then says how many series it found and how many slices the chosen one has.

### Earlier changes (0.3.26)

**Changed: consistent spelling and wording throughout.** The app, the 3D viewer, the README and these notes now say color, gray, center and millimeters, and checkboxes are "checked" or "unchecked". The print service page is described as printing your model and shipping it to you. Nothing about the model or the print files changes, and report.json keeps the same field names.

### Earlier changes (0.3.25)

**Fixed: bones could be hollow inside the model with the fixes.** Where the marrow inside a rib or a vertebra is dark and fatty (common in older adults), the fixes left it empty, sealed inside the bone. You couldn't see it, but it made the print hollow there, counted as dozens of extra "separate surfaces" in the print warning and made the reported volume too big. Those sealed hollows are now filled at the end of the search, as part of **filled bone insides** (purple under **show automatic fixes**, on its slider, and taken back out in the model as found). Only hollows sealed in by bone on every side are filled. Anything that reaches the outside, even through one corner (the spinal canal, a gap between bones, a hole through a bone), anything next to cartilage, a disc, calcium or metal (a rib end meeting its cartilage), anything holding air, anything flat and dark like a disc walled in by bone, and anything bigger than 60 ml stays open. On a 0.8 mm test scan the one-color file went from 92 separate surfaces to 4 pieces and 16 small hollows. Nothing changes on the outside of the model: these hollows can't be seen from outside.

**Fixed: the print volume counted hollows as solid.** report.json's `volume_ml` and the print warnings now take sealed hollows away instead of adding them, and say how many pieces (`pieces`) and how many sealed hollows (`hollows`) each file has, as separate counts.

### Earlier changes (0.3.24)

**New: a slider for each automatic fix.** In step 4, the model with the fixes now has one slider each for filled bone insides and pinholes, sealed rib ends, bone joined across gaps and cartilage joined across gaps. Each starts where the search set it. Slide one left to take that fix's biggest pieces out first, all the way left to turn it off. The slices change as you slide, and the 3D model rebuilds by itself shortly after you stop (it is shown as out of date until then, never as the finished model). **Put all fixes back as set automatically** returns to where you started. Nothing is searched again, and your hand edits stay on top. A join you turn off shows as an open gap in 3D and in Spots to check. When a fix is turned down, the app, viewer.html and report.json say so, because gaps and hollow spots it would have closed can come from the scan itself, not from an injury.

**New: the vertebrae, and the thin discs between them.** In the upper back a disc is only a few millimeters tall, and a worn or squashed one thinner still, so the spine often came out as one solid column of bone there. ribprint now looks for the thin dark line each disc makes between the bright end plates of two vertebrae, even where it tilts (a curved or hunched spine), and makes that line disc. Where the scan shows no line (vertebrae fused, or a disc too thin to see), nothing is made up: the vertebrae stay joined, and the app and report.json say where to check the slices. The spine is now its own part, **Spine**, in print_model.3mf, spine.stl and the viewer (ivory, filament 1, like the bone), and **Click to delete** takes one vertebra at a time.

**Fixed: some vertebrae were split in two by a made-up disc.** Where the spongy middle of a vertebra was dark (common in older adults), it could be taken for a disc. A disc must now be clearly darker than the bone just above and below it, so those go back to the bone.

**Changed: a tilted thin disc counts as one disc,** not as several pieces.

**New: metal implants as their own part.** Screws, plates, rods, sternal wires and clips are found by how bright they are (far brighter than any bone) and shown in their own color: pink on the slices, gray in 3D. The **Metal** button above the 3D model hides or shows them without changing the print files. They are saved as `metal.stl` and as a fourth part in `print_model.3mf` (filament 4, gray), and report.json says what was found. Before bone and cartilage are looked for, the metal is filled in from the tissue around it, so its glow doesn't turn into a shell of false bone. Metal at the skin (ECG leads, cables) is left out, and so is contrast dye that is as bright as metal where it sits in blood left out for dye. Only metal can be found: plastic implants such as PEEK cages look like soft tissue on CT. Metal makes streaks on CT, so the app asks you to check the bone and cartilage near it. Uncheck **Metal implants** in step 1 to treat metal as bone, as before.

**New: Reveal export folder, and a way to get your model printed.** After an export, a button under **Export print files** opens the new folder (with print_model.3mf picked on Windows and Mac), so the files are easy to find. Under it, for anyone without a 3D printer, an optional **Get this printed by Lotsof3D →** link opens [lotsof3d.com/ribprinted](https://lotsof3d.com/ribprinted) in your web browser. There you choose whether to send print_model.3mf (and, if you like, report.json) to be printed in color and shipped to you. ribprint itself uploads nothing and adds nothing to the link. Only send the exported model files, never the CT scan itself.

### Earlier changes (0.3.23)

**New: see what the automatic fixes did, and the model without them.** To make the model print solid, ribprint fills the soft inside of bones, seals rib ends where they meet their cartilage, and joins short gaps in bone and cartilage. The same search now also keeps track of everything each fix added. Check **show automatic fixes** under the slices to color it (purple: filled, teal: sealed rib end, green: joined across a gap). In step 4, pick **As found, before the fixes** to preview and export the model without them. Switching needs no new search, and your hand edits stay on top of either model. Each model's 3D view is kept, so switching back to one you have already seen is instant, also after deleting bones with a click (they stay hidden). After painting, a lasso, Undo of a paint or a height change it is built again, so it never shows an old model. Deleting a bone in the model as found also deletes what the fixes had added to it, so it doesn't come back in pieces in the model with the fixes. The model with the fixes is still the one you start with and the one meant for printing. Hollow bones, open rib ends and gaps in the model as found often come from the scan itself, not from an injury, and the app, the viewer and report.json say so.

**New: green balls mark where bone was joined across a gap,** next to the blue (cartilage joined) and pink (gap left open) ones. Like them, they are never part of the print files.

**New: Spots to check.** At the top of **Touch up**, step through every place the search joined across a gap, left a gap open or found loose cartilage. The crosshairs land on each one so you can compare it with the scan.

**New: click the 3D model to see that spot on the slices.** The app goes back to the Scan page with the crosshairs there.

**New: the print's size, and a check that it fits your printer.** Once the 3D preview is built, step 4 shows the print's width, depth and height in mm. Open **Check it fits my printer**, type your printer's build space, and it says whether the model fits. If it doesn't, one button shrinks every part together so it does. Your printer's size is remembered.

**Fixed: all_parts.stl, the one-color file, had double walls inside** where bone met cartilage, because the parts were simply put in one file. It is now one merged, closed surface, and so is the one-color download in viewer.html.

**New: print warnings after an export.** The app says if a file isn't watertight, or if the one-color file has separate surfaces (loose pieces, or hollows sealed inside a bone), so you know what to look for in your slicer.

**Fixed: an export that fails no longer leaves an empty folder behind.**

**Fixed: after you open another scan, the troubleshooting report no longer includes the previous scan's export report.**

**Faster: moving through the slices** no longer copies the whole scan for every slice shown.

**Changed: the app now says "possible calcium",** and so does the note in viewer.html, since a CT can't say for sure what a bright spot is. The viewer's note also says that its colors are print materials and can't show an injury or healing.

### Earlier changes (0.3.22)

**Changed: ribprint has a new home on GitHub,** github.com/Lotsof3D/ribprint. The download links, the "newer version" note and the problem-report link now point there. Old links still lead to the right place.

### Earlier changes (0.3.21)

**New: a troubleshooting report you can share.** If something goes wrong, press **Troubleshooting report…** (in step 4, or in the box that says what went wrong). It shows you everything in it first, then you can **Copy** it or **Save** it as a file, and paste or drag it into a problem report on GitHub. ribprint never sends it anywhere. It has no scan, no pictures and no patient details, and folder and file names (which often hold names) are replaced with `<scan>`, `<folder>` and `~`.

**New: a proper troubleshooting log.** ribprint now records, with times: the kind of computer (system, processor, memory), the scan's size and spacing, the settings, how long each step took and how much memory it used, every paint, erase, delete, lasso and undo with how much bone and cartilage it changed, warnings, and errors with their details, including errors inside the app's page. It is kept across restarts and capped at about 6 MB. Before, the log was wiped every time the app started, so the cause of a crash was gone by the time you looked.

**New: crashes outside Python are caught.** If the app closes suddenly (for example in the window or a library), ribprint records what it can, and next time it starts it says so and offers a troubleshooting report.

**Changed: the error box no longer asks for a screenshot,** which could show your scan. It offers the troubleshooting report instead.

**Changed: the "newer version" note only mentions published releases,** not the test builds that change every day.

### Earlier changes (0.3.20)

**New: the app tells you when a newer version is out.** A few seconds after it starts, ribprint asks GitHub for the list of ribprint versions. If there is a newer one, a small note at the bottom right says so, with a button to the download page. It never stops or interrupts anything, and if you're offline it says nothing. Nothing about you, your computer or your scans is sent. Turn it off in the About box ("Check for a newer version when ribprint starts"), or press "Skip this version" to stop hearing about one version.

**Fixed: a delete could take found cartilage you never clicked.** Painting tissue into a gap (say between a rib's cartilage and the breastbone) joined them into one piece, so deleting near there removed the found cartilage too. Painted tissue is now always its own piece. Erasing across a piece also splits it properly now, so a delete takes only the half you click.

**Fixed: "Click to delete" stayed on after going back to the slices,** where it works as Delete piece, so a click meant to move to a spot deleted whatever was under it. Both pages now start in Look mode.

**New: Save a log of what was done** (step 4). A text file listing every step (open, find, paint, erase, delete, undo, preview, export) with sizes and slice numbers, and no patient details. Share it when you report a problem. report.json in each export holds the same list.

**Fixed: the app said finding bone and cartilage takes 1 to 3 minutes, which was too short.** It now works out the usual time from the scan's size (for example about 2 to 5 minutes for a 2 mm chest scan, and 4 to 11 minutes for a thin-slice one), says older or busy computers take longer, and if a step runs past its usual time it says it is still working, so a slow computer doesn't look frozen. This step uses one processor core at a time, so a faster graphics card doesn't speed it up.

### Earlier changes (0.3.18 and before)

**New: the 3D model marks every cartilage gap to check.** Where short gaps in the cartilage were joined, blue balls show the spot. Uncheck **Join small gaps in cartilage** (in step 1) to leave those gaps open instead; pink balls then mark them. A gap can be a real separation (as in slipping rib) or faint cartilage the scan didn't pick up, so check each marked spot against the slices. The **Gap marks** button above the 3D view hides or shows them. The marks are never part of the print files; report.json lists them.

**Fixed: a loose piece of cartilage could be joined to two neighboring ribs at once,** tying them together. It now joins only the nearest one.

**New: a plain warning that a CT scan is a still picture.** A rib that only slips when you move can look normal on a CT, so a normal-looking model does not rule out slipping rib syndrome. This is in the About box, the shared viewer.html and the README.

**Safer: the copy without patient details now removes much more.** It used to clear only the main name, ID and hospital fields. Now it also clears every name, date, time and free-text note anywhere in each file (including ones tucked inside sub-sections), text drawn over the image, and the hospital's ID numbers. It leaves out files that can't be cleaned safely: the CD's index file (it lists the patient's name), and screenshots or dose reports that can show the name in the picture itself. It tells you how many files it left out and why. The series name keeps only known scan words like "CHEST" or "LUNG", so the app's warnings still work on the copy.

**Fixed: an old 3D model could come back after opening a new scan.** If the app's page reloaded after you opened another scan, it could show the previous scan's model. It now never does.

**Fixed: a clear message when there's nothing to show in 3D,** instead of a confusing error, and the old model is cleared.

**Fixed: one damaged file on a scan CD no longer hides the other scans** in the list.

**New: the 3D model gets the whole window.** The app now has two pages. The **Scan** page has the slices and the settings. Once the model is built, the app moves to the **3D model** page by itself, where the model fills the window. Click to delete, Lasso delete, Undo and Export print files all work there. Press **← Back to scan**, the **Scan** tab or Esc for the slices again, and the **3D model** tab or **Full screen** to come back.

**New: each export gets its own folder.** Export print files now makes a new folder inside the folder you pick, named after the title and the date and time (for example `3D model from CT scan 2026-12-13 19-30`), and puts the 3MF, STLs, viewer.html and report in it. Several exports never mix or overwrite each other. The folder name never uses the scan's file or folder name, because that can hold the patient's name.

**Fixed: ribs looked fatter and rounder in the 3D preview than they really are.** The quick preview builds big scans at half detail, and it used to count a block as bone if any tiny part of it was bone, so every surface sat about 0.6 mm too far out. It now goes by what most of the block holds, so the preview matches the scan and the print files (within about 0.2 mm). Very thin walls, thin cartilage and calcium still always show. The exported print files were already the right size and are unchanged.

**New: one 3MF file for color prints.** Export now also saves `print_model.3mf`: bone, cartilage (with the spinal discs) and calcium as three separate, named, colored parts, lined up in place, so Bambu Studio, OrcaSlicer, PrusaSlicer and Cura can give each part its own filament. The shared viewer.html can download it too. In PrusaSlicer, click **Yes** when it asks to load the file as one object with several parts. In Bambu Studio the parts arrive on filament 1: click **Objects**, then pick the filament next to each part. If the model is bigger than your bed, scale the whole model, not single parts, so they stay lined up.

**New: an About box** with the safety note and the licenses of everything packed in.

### Before you print

**Test build.** Checked on fake scans and a handful of real CTs, so check every model before printing. Not a medical device.

### Which file do I need?

| Your computer | Download |
|---|---|
| Windows 10 or 11 | **ribprint-windows.exe** |
| Mac with an Apple chip (M1 or newer), macOS 14 or newer | **ribprint-mac.zip** |
| Linux (64-bit) | **ribprint-linux.tar.gz** |

### Windows
1. Download **ribprint-windows.exe** and double-click it. There is nothing to install.
2. Windows may say "Windows protected your PC", because the app is new and not signed yet. Click **More info**, then **Run anyway**.
3. The window takes 10 to 20 seconds to appear. Double-click only once.

### Mac
1. Download **ribprint-mac.zip**, double-click it, and drag **ribprint** into Applications.
2. The first time you open it, macOS blocks it because it isn't signed yet. Go to System Settings > Privacy & Security, scroll down, and click **Open Anyway**.

### Linux
Run `tar -xzf ribprint-linux.tar.gz && ./ribprint`. It opens in your web browser.

Everything runs on your own computer. Scans are never uploaded.

If the app won't start, the troubleshooting log says why: Windows `%LOCALAPPDATA%\ribprint\ribprint-log.txt`, Mac `~/Library/Logs/ribprint/ribprint-log.txt`, Linux `~/.cache/ribprint/ribprint-log.txt`.
