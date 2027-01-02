<p align="center"><img src="docs/logo.png" alt="ribprint logo" width="128"></p>

# ribprint

Free, open-source tool that turns a chest or abdomen CT scan into 3D-printable
models of the rib cage, made for the slipping rib community. It reads the scan by
fixed rules (no AI), and works best with sharp scans: slices of 1.25 mm or thinner.

**Status: test builds for Windows, Mac and Linux.** Tested on fake scans and on
real CTs of five kinds so far (see [What it has been tested on](#what-it-has-been-tested-on)),
so check every model before printing.

## Why I made this

**I felt the pop before I hit the floor.**

I'd slipped on a wet floor and hurt my lower ribs. It took over a year to get answers. I
had X-rays, a CT and MRIs, five scans in all, and not one report explained the pain. A
nerve block didn't help. Physical therapy didn't help. Every time I went back, my doctor
pointed to the reports that said everything looked fine.

So I got my scans and went through them myself, with Claude's help. The side that hurt
didn't match the other side. It looked like slipping rib syndrome, so I went back and
asked about it by name. My doctor hooked a few fingers under my ribs, pulled, and felt the
rib move. Then a thoracic surgeon looked at an MRI that had been read as fine, and saw
what looked like an abnormal rib.

What still makes me mad is my CT from January 2026. I look at it now and I can see the
injury clearly. But nobody hands your doctor your ribs. They hand over a report. If I'd
walked in with a 3D print of that scan and said "right there," I think it could have saved
me a year of pain and runaround.

I run a 3D printing shop, so printing my ribs should have been the easy part. It wasn't.
People in a slipping rib group on Reddit were making 3D models from their CT scans, but it
took a pile of steps: go here, convert this, download that. When you're hurting, that's
the last thing you need.

So I built ribprint. Open your CT in it and you get a model of your ribs that you can
print, hold and put in your doctor's hands. It's free for anyone.

It doesn't diagnose anything. Only your doctor can do that. And if yours looks normal,
that doesn't rule out a slipping rib: a CT is taken lying still, and a rib that only slips
when you move can look fine on it. But you'll walk in with more than a report.

## Download (nothing else to install)

ribprint is one file you download and double-click. You do **not** need Python or
anything else: everything it needs is packed inside. Click the file for your computer:

| Your computer | Download | How to start it |
|---|---|---|
| Windows 10 or 11 | [**ribprint-windows.exe**](https://github.com/Lotsof3D/ribprint/releases/download/latest-build/ribprint-windows.exe) | Double-click it. If Windows says "Windows protected your PC", click **More info**, then **Run anyway** (the app isn't signed yet). |
| Mac with an Apple chip (M1 or newer), macOS 14 or newer | [**ribprint-mac.zip**](https://github.com/Lotsof3D/ribprint/releases/download/latest-build/ribprint-mac.zip) | Double-click the zip, drag **ribprint** to Applications, open it. The first time, macOS blocks it: go to System Settings > Privacy & Security and click **Open Anyway**. |
| Linux (64-bit) | [**ribprint-linux.tar.gz**](https://github.com/Lotsof3D/ribprint/releases/download/latest-build/ribprint-linux.tar.gz) | `tar -xzf ribprint-linux.tar.gz && ./ribprint` (opens in your web browser) |

These links always give the newest test build (all the files are on the
[latest build page](https://github.com/Lotsof3D/ribprint/releases/tag/latest-build)).

The app takes 10 to 20 seconds to open, because it unpacks itself first. Double-click
it only once. Everything runs on your computer; scans are never uploaded.

If something goes wrong, choose **Help → Troubleshooting report…** (or the button in
the error box) and see [Reporting a problem](#reporting-a-problem). If the app won't
start at all, the troubleshooting log says why:
Windows `%LOCALAPPDATA%\ribprint\ribprint-log.txt`,
Mac `~/Library/Logs/ribprint/ribprint-log.txt`,
Linux `~/.cache/ribprint/ribprint-log.txt`.

## Reporting a problem
Please report crashes, errors and models that disagree with the slices, including
missing or wrong ribs or cartilage. A report cannot fix thick slices, grain or details
the scan did not capture.

ribprint keeps a troubleshooting log on your computer. It records the app version, the
kind of computer (system, processor, memory), the scan's size and spacing, the settings,
how long each step took and how much memory it used, every paint, erase, delete
and undo with how much bone and cartilage it changed, warnings, and errors with their
details. It is capped at about 6 MB (the oldest part is dropped first). If ribprint
crashes in a way Python can't catch, it records what it can and offers a report the next
time it starts.

**Help → Troubleshooting report…** puts that together with the last export's report.json and
shows you **all of it** before anything is copied or saved. ribprint never sends it
anywhere. For a public issue, use only **Copy** or **Save as a file…** and add the text report to a
[new issue](https://github.com/Lotsof3D/ribprint/issues/new/choose).

The log never holds patient names, IDs, dates, scan header details or pictures. Folder
and file names are replaced with `<scan>`, `<folder>`, `~` (your home folder) and
`<path>`, because they often contain names. A test plants a fake patient everywhere a
detail could slip in and fails if any of it shows up. Still, read the report before you
share it: everything posted on GitHub is public.

If the maintainer asks for the scan, expand **The maintainer asked for my scan**
and choose **Save report with my scan…**. The private ZIP includes the edited report,
the open series as one compressed NRRD, and cleaned DICOM files for that series
when available. **This is still your scan. Share it only privately with someone
you trust, never on a public GitHub issue.**

## What you get

Run it on a scan (a DICOM folder, or one `.nrrd`, `.nii.gz` or `.mha` file) and it writes:

| File | What's in it | Suggested print color |
|---|---|---|
| `print_model.3mf` | **everything in one file, as separate parts** (bone, spine, cartilage, discs, spinal canal, calcium, and metal if any), lined up in place and already named and colored, so your slicer can give each part its own filament. The easiest file for a color print. | one filament per part |
| `bone.stl` | ribs, breastbone and any other bone | ivory PLA |
| `spine.stl` | the spine: the vertebrae with their arches and processes | ivory PLA |
| `cartilage.stl` | costal cartilage (the cartilage at the front ends of the ribs) | translucent yellow PLA |
| `discs.stl` | spinal discs | translucent yellow PLA |
| `spinal_canal.stl` | the space the spinal cord and nerves run through, filled in as one solid part. It isn't the shape of the cord (see [The spinal canal is filled in](#the-spinal-canal-is-filled-in)) | translucent yellow PLA, or ivory like the bone |
| `calcium.stl` | possible calcium buildup: spots inside cartilage or discs as bright as calcium | red PLA |
| `metal.stl` | metal implants, only when the scan has any: screws, plates, rods, wires, clips | gray or silver PLA |
| `all_parts.stl` | everything merged into one closed surface, for a one-color print | |
| `viewer.html` | one-file 3D viewer to share: turn, zoom, hide parts, download the 3MF or STLs (slightly simplified copies; the files above have full detail) | |
| `report.json` | what was found and fixed, and places worth checking by hand | |
| `stand.3mf`, `stand_arm.stl`, `stand_base.stl` | a display stand made to measure for this print, if you ask for it and one can be made: see [A stand to show it on](#a-stand-to-show-it-on) | any |

All parts are life size, in millimeters, and lined up with each other, so a
multi-color print lines up in the slicer. Bones you deleted in the app are left out
of every file. After an export the app says if a file isn't watertight, or if
`all_parts.stl` has separate pieces or hollows sealed inside a bone, so you know what
to look for in the slicer preview. `report.json` lists the same for each file
(`pieces`, `hollows`, and a `volume_ml` with the hollows taken away), with the print's
size.

**Sealed hollows** are closed pockets inside the model that can't be seen from
outside, mostly marrow space that wasn't filled. The model as found can have more of
them than the model with the automatic fixes. They
are part of what the scan showed, so ribprint leaves them in. A slicer prints them
as empty spaces, and a resin printer can trap liquid resin in them. If you'd rather
have them solid, check **Fill sealed hollows in the one-color model** before you
export (it is off unless you check it). `all_parts.stl` is then saved with those
hollows filled in. Its outside stays exactly the same, triangle for triangle; a
hollow with a loose piece inside it is left as found; and `print_model.3mf` and the
separate part files keep their hollows. `report.json` (`hollows_filled`) and
viewer.html say what was filled.

### Printing in color with the 3MF

Open `print_model.3mf` in your slicer. It comes in as **one model made of separate parts**,
already in the right place: **Bone**, **Spine**, **Cartilage**, **Spinal discs**,
**Spinal canal (filled in)**, **Calcium buildup**, and **Metal** when the scan has metal
implants in it. Only what was found is there. Each part can be hidden, printed alone or
given its own color. They meet flush, so together they print just as one part would.
The file suggests four filaments, so a printer that holds four can print it as it is: 1 = bone
and spine (ivory), 2 = cartilage, discs and spinal canal (translucent yellow), 3 = calcium (red),
4 = metal (gray). OrcaSlicer, PrusaSlicer and Cura use these.
Bambu Studio starts every part on filament 1, so there you pick them yourself.

**With more filaments, everything can be different.** No two kinds of tissue share a part, so
give each one its own filament in the slicer (see
[Setting the colors in your slicer](#setting-the-colors-in-your-slicer)).

#### Recommended colors

These are only recommendations: any colors work. My own prints use Bambu Lab's ivory PLA for the
bone, translucent yellow PLA for the cartilage and discs, and red for the calcium.

| Part | With 4 filaments (as the file suggests) | With one for every part | Why |
|---|---|---|---|
| Bone (ribs and breastbone) | 1: ivory | ivory, matte | looks like real bone, and matte hides the layer lines |
| Spine | 1: ivory | light tan, matte | still looks like bone, but you can tell it from the ribs |
| Cartilage | 2: translucent yellow | translucent yellow | looks soft, and stands out from the bone |
| Spinal discs | 2: translucent yellow | translucent orange | soft like the cartilage, but easy to tell apart |
| Spinal canal (filled in) | 2: translucent yellow | mint green, not translucent | only shows through small openings, so it needs a bright, solid color |
| Calcium buildup | 3: red | red or dark blue, not translucent | small spots have to stand out. Dark blue stands out more from yellow and ivory, is easier to see if you are color-blind, and doesn't look like blood |
| Metal | 4: gray | silver or gray | looks like metal |

- **Use the same kind of plastic for all of them**, such as all PLA. PLA and PETG don't stick to
  each other, so a print that mixes them can come apart.
- **No metal or no calcium in your scan?** Then filament 4 or 3 is free for the spinal canal or
  the discs.
- **To change colors less often**, give the spinal canal the bone's filament. It is mostly hidden
  inside the spine, and on layers with no cartilage or disc there is then no color to change.

#### Setting the colors in your slicer

- **Bambu Studio**: open the file (double-click it, drag it in, or File > Import). The
  named parts arrive on filament 1, because Bambu Studio ignores filament choices
  saved by other programs. Click **Objects** (next to *Global*, above the settings), open
  the model with its small arrow, then click the filament number next to each part and
  pick its color: ivory for **Bone** and **Spine**, yellow for **Cartilage**, **Spinal discs**
  and **Spinal canal (filled in)**, red for **Calcium buildup** and gray for **Metal**.
- **OrcaSlicer**: open the file (File > Import, or drag it in). Orca adds filaments 1, 2,
  3 (and 4 when there is metal) for you and the parts already use them: set filament 1 to
  ivory, 2 to translucent yellow, 3 to red and 4 to gray. To change a part, click
  **Objects**, then the filament number next to the part.
- **PrusaSlicer**: open the file. When it asks *"load as a single object having multiple
  parts?"*, click **Yes** (No would drop the small parts onto the bed). The parts land on
  extruders 1, 2, 3 and 4.
- **Cura**: open the file. The parts come in as one group, each already set to its
  extruder. A part whose extruder your printer doesn't have (for example metal, 4, on a
  two-nozzle printer) goes to extruder 1, so check the colors before you slice.

If the model is bigger than your bed, scale the whole model (all its parts together),
not one part, so the parts stay lined up.

A printer with a single nozzle and no color changer can still print it in one color,
or print the bone and the cartilage separately from the STLs.

Checked in Bambu Studio 2.9, OrcaSlicer 2.5, PrusaSlicer 2.7 and UltiMaker Cura 5.14
in December 2026, when the discs were still one part with the cartilage and the spinal canal
was left empty. The two new parts are written the same way, but haven't been checked in each of these yet.

### A stand to show it on

Check **Also make a display stand for this print** (step 4) before you export, and type the
words you want on the front of its base, or leave them empty. The stand is a T: an arm that
goes up inside the rib cage from below, and a square base it plugs into. It is made to hold
the print by its **top pair of ribs only**, one on each side. The post stands just in front of
the spine, which can lean on it.

- It fits this one model at the **Print size** you export it with, so set the size first. If
  you resize the print in your slicer, resize the stand by the same percentage. Already
  printed the model? Export it again the same way and at the same size, and print only the stand.
- `stand.3mf` holds the arm lying on its back, the way it prints without supports, and the
  base. The words stand out from the base and are a part of their own on filament 2, so they
  can have another color. Many words on a small print make the base wider, so that they can
  be read. The arm is about as long as the model is tall: on a small bed, lay it corner to
  corner, or cut it in your slicer and glue it.
- Push the arm into the base with its two rounded edges where the hole has its two rounded
  corners: that is the side with the words. Don't force it in the other way round. Then lower the
  print over it with the chest toward that side too. If it catches on the way down, hold it a
  little farther back or to one side. It sits right when both top ribs lie on the arm, beside its raised middle (look
  from above), and the spine is close to the post. If it hangs crooked, a rib can be lying on
  top of the middle: lift the print and move it over a little. Check that it sits firmly before
  you let go: put on crooked, a small child's model can slip off on one side, because its arm
  is small.
- The words are only what you type. They start as the title, and nothing from the scan goes
  into them. They are not in `report.json` or the log, but anyone who sees the stand can read them.
- Many models can't have one: most of the public scans it was [tried on](#what-it-has-been-tested-on)
  got none. ribprint first lets the print down onto the finished stand on
  the computer, without any friction. If it would slide, tip or rest on any rib but the two it
  was made for, no stand is made, and the message after the export says why. That happens when
  the scan or the heights you kept cut off the top ribs, for example, or when there is too
  little clear space in front of the spine: an upper back can lean far forward there, or a voice
  box can hang down to the top ribs. With the head in the model there is mostly none either:
  keep less at the top (step 3), and print that model. With the top ribs cut off it can also
  hold the next ones that are whole. The model's own files are saved as usual, exactly the same
  with or without a stand.
- What is in the way is often not skeleton at all, but something the search left in the model:
  large blood vessels full of dye, or the thyroid gland in front of the windpipe, which is bright
  by itself. Look for it in front of the spine, take it out with *Erase* or *Delete piece* (step 2),
  and export again. Take out only what the slices show to be neither bone nor cartilage.
- Loose crumbs in the model don't stay with the print, so the stand doesn't go round them.
  Take them off the print before you lower it.

### No 3D printer?

ribprint is free and always runs on your own computer. If you don't have a 3D printer,
you can send your `print_model.3mf` (and, if you like, `report.json`) to [Lotsof3D](https://lotsof3d.com/ribprinted) to have
it printed in several colors and shipped to you. After an export, the app shows a
**Reveal export folder** button to find those files, and an optional link that opens
Lotsof3D's print request page in your web browser. Nothing is uploaded by ribprint: you
choose whether to attach the files on that page.

**Only send the exported model files. Never send your CT scan (DICOM files or the
`.nrrd`, `.nii.gz` or `.mha` file).** The model files hold no patient details from the scan
(only the title you typed in the app, so leave your name out of it if you'd rather), but
the scan itself does.

## What it fixes automatically

Bone is only filled, closed and joined like this in the model **with the automatic
fixes**. The app starts with the model **as found**, which leaves out what the fixes
guess (see [See what the fixes did](#see-what-the-fixes-did)). The rest of this list is
about both models.

- **Holes from scan noise** in vertebrae and ribs: the soft inside of bones is
  filled, pinholes are sealed, and real openings are kept (the spinal canal is filled in as a
  part of its own, not as bone: see [The spinal canal is filled in](#the-spinal-canal-is-filled-in)).
- **Thin bone walls**: the breastbone and the front ends of the ribs often have a
  wall only a pixel thick around dark, fatty marrow. Faint wall that joins clear
  bone is kept, and the marrow inside is filled, so they print solid instead of
  turning into cartilage or holes. On scans too noisy for this, the step is skipped.
- **Gaps in ribs and cartilage** are counted after the search. Gaps in cartilage
  always stay open. Short gaps in bone are joined in the model with the automatic
  fixes, and you can undo that in step 4.
- **Smooth joins**: bone and cartilage (and the discs) share the face where they
  touch and are smoothed as one surface, so a rib runs straight into its cartilage
  with no rounded ends or groove, and the parts fit together exactly in a
  multi-color print, with no gap or overlap. The smoothing removes the voxel
  steps without shrinking anything. The spinal canal is fitted in last, flush with the bone
  and discs around it, and doesn't move them.
- **Contrast dye in the blood**: on scans where dye was injected (for example a CT
  angiogram for a blood clot), the heart and big blood vessels are as bright as bone.
  ribprint tells them apart by their insides and leaves them out, so the model isn't
  a solid lump in the middle of the chest.
- **Contrast dye in the bowel** and loose bits deep in the belly are left out, and so
  are the shoulder blades, collar bones and arm bones (unless you ask to keep them).
- **Patient details** (name, birth date, ID, hospital) are never copied into any
  output. `--anonymize-to` (or **File → Save scan copy without patient details…**) makes a cleaned
  copy of a scan for sharing: names, dates, free text, overlays and the hospital's ID
  numbers are removed everywhere in each file, and files that can't be cleaned safely
  (the CD's DICOMDIR index, screenshots and dose reports that can show the name in the
  picture itself) are left out. It tells you how many it left out.
- **File → Save scan as one file (.nrrd)…** saves the open CT pictures without the
  original header. Use **Open scan file…** to reopen them. ribprint treats NRRD as CT,
  so it refuses this export for known non-CT scans. Warnings about missing slices,
  scanner tilt and non-CT scans do not carry over. For trouble reading DICOM files,
  use the cleaned DICOM copy. Share scans only privately with someone you trust,
  never on a public GitHub issue.

### The spinal canal is filled in

Left empty, the spinal canal is a shaft up the middle of the spine. A slicer builds a thin,
winding support inside it, all the way up, where you can't reach to take it out. So ribprint
fills the canal in, as a part of its own, in both models and in every file. The openings at the
sides, where the nerves leave the spine, stay open.

**It is the space, not the cord.** A CT can't tell the cord from the fluid and fat around it,
so this isn't the shape of the cord. It can't show a bulging disc, or a pressed cord or nerve.
The nerves outside the canal aren't in the model.

After a search, **Last search** in step 1 says from where to where the canal was filled in, and
names any stretch that was left open because ribprint couldn't follow its walls there. Where a scan
ends in the middle of a strongly hunched back, the lowest few centimeters can be filled only in part.
To leave it out, uncheck **Spinal canal, filled in** in step 1 before you press **Find bone and
cartilage**, or take it out afterwards with *Delete piece* (Ctrl+Z brings it back). Every other
part is the same with it and without it, with one exception. Now and then an automatic fix fills
a stretch of the canal with bone by mistake, mostly in scans of the neck. Where ribprint finds the
canal, it undoes that, and **Last search** says how much it was, and where. If a vertebra is broken
there, compare with the slices: bone pushed into the canal can look the same to ribprint. With the box
unchecked ribprint doesn't look for the canal, so bone put there by mistake stays in the model with the
automatic fixes.
To see it in the 3D view, press **Spine** above the model: that hides the bone of the spine and
changes only what you see.

### See what the fixes did

One search gives two models, and the app starts every scan with the first one:

- **As found**: what was found on the scan. The program doesn't guess at missing bone.
  This model can have hollow bones, open rib ends, gaps and loose parts, and those can
  print badly. They are not a sign of an injury by themselves.
- **With the automatic fixes**: the program also fills and closes what it guesses is
  bone. That usually prints more reliably, but a guess can be wrong or hide a real gap.

You choose in step 4, and the next scan you open starts as found again. The
[command line](#use-from-the-command-line-developers) always makes the model with the
automatic fixes. In both models, found bone and thin bone walls are followed on the scan, and the marrow
space inside them is colored in by the program. The model as found leaves out bone
insides filled where the found bone is open, rib ends made solid where they meet their
cartilage, and any gap bridges. Fitted disc pads go back to
what they were before, and places where a false disc was turned back into bone are left
open. What was left out (dye, shoulder blades, loose bits in the belly) stays out of both.

In the app, check **show automatic fixes** under the slices to color what the fixes
add (purple: filled, teal: sealed rib end, green: bone joined across a gap). It works with
either model chosen, but only the model with the fixes has those parts in it. Pink (thin
bone wall) and deep blue (marrow space inside found bone) are in both models. To use the
fixes, pick **With the automatic fixes** in step 4, then preview or export as usual; pick
**As found** to go back. Switching needs no new search, and your hand edits stay on top of
either model. Each model's 3D view is kept, so switching back to one you have already
seen is instant, also after deleting bones with a click (they stay hidden). After
painting or a height change it is built again, so it never shows an old model.
Deleting a bone in the model as found also deletes what the fixes had added to it. `report.json` says which model was exported and how much each fix added
(`fixes_ml`, in ml). Hollow bones, open rib ends and gaps in the model as found often
come from the scan itself (faint bone or cartilage, noise), not from an injury, so
compare it with the slices before reading anything into it.

### Turn each fix up or down

When you choose **With the automatic fixes**, step 4 has separate sliders for filled bone
insides and pinholes, sealed rib ends, bone bridges, fitted disc pads and false discs
turned back into bone. The model as found has none of these, so it shows no sliders. Thin bone walls and
the marrow space inside found bone have no slider: they are in both models.
Only fixes found in the scan appear. Bone bridges show how much cartilage they cover. Each starts where the search set it (all of its pieces). Sliding one left
takes that fix's biggest pieces out first, so the small pinholes stay filled longest;
the label says how many pieces are kept, how much they add and the longest one kept.
All the way left is that fix turned off. The slices change as you slide, and the 3D
model rebuilds by itself shortly after you stop; until then it is shown as out of date.
**Put all fixes back as set automatically** undoes all of it. Nothing is searched again,
and hand edits stay on top. A join turned off is an open gap in the model.
`report.json` lists each slider (`fix_sliders`) and which joins were left open,
and the app, the viewer and the report say plainly when a fix was turned down, since
gaps and hollow spots it would have closed can come from the scan, not from an injury.

The list of joins in `report.json` describes the original search. Check
`exported_fix_voxels` and `bridge_materials` for the selected height and edits before
meshing. Bridge warnings appear in the viewer, 3MF metadata and binary STL headers.
Some slicers ignore metadata. Keep the report with the files. Print from the original
`print_model.3mf`, since viewer downloads use reduced detail.

## Use the desktop app

To check an opening, click its **rim** in the 3D preview with **Look**. A click through
the middle can land on a different rib behind it. On the slices, move the crosshairs
to the opening and choose **Inspect at crosshairs** in step 2. It shows the raw scan
value, the selected automatic label, any recorded fix and any hand edit. For an
unlabeled point it checks whether bone surrounds it on each slice. A continuous
rim can leave a window through one connected bone. Gap joining only checks
separate pieces. Blue on a slice shows a bone label, including paint.

In step 1, the three sliders set how bright bone, cartilage and calcium must be.
Use **Reset** beside a changed slider to restore its default. The search counts
short gaps in the cartilage and leaves them open, since joining one could hide a
real separation.
Run **Find bone and cartilage** again to apply changes, including resets.

**Automatic noise compensation** in step 1 is on by default. If the noise estimate
after light smoothing exceeds 10 HU, ribprint applies 0.9 mm of extra smoothing
within each slice before the cartilage search. It leaves the original CT and the
slider values alone. If the estimate is unavailable, it uses the standard search.
**Last search** shows what happened and suggests what to check. Thin tips and
narrow gaps can change. Compare with compensation off if needed. Both the app
and command line record the measured noise and the settings used in `report.json`.

The nonmetal skin marker search is experimental and off by default. Check the
source slices with colors off. The R and L indicators follow the scan's orientation
metadata and refer to the patient's sides.

Double-click the app you downloaded (see [Download](#download-nothing-else-to-install)
above). There is nothing to install first. Then:

1. **Open scan folder** (for example the files copied off the scan CD), or
   **Open scan file** for a one-file scan (`.nrrd`, `.nii` / `.nii.gz`, `.mha`), as
   shared online or saved by 3D Slicer. When a folder has several choices, look for
   **Recommended** in the series menu. Hover over the selection for the reason.
   You can select a different series, which opens it as a new scan.
   The app then finds bone and cartilage and
   builds the 3D model by itself. A box shows each step, how far along it is and
   the time so far, how long that step usually takes for a scan of that size, and a
   **Stop** button. Finding bone and cartilage is the slow step: usually 2 to 5
   minutes for a 2 mm chest scan, and 4 to 11 minutes for a thin-slice one (under
   1 mm), longer on older or busy computers. If a step runs past its usual time, the
   box says so; it is still working.
   **Stop** works right away while a scan is opening, being searched or drawn in 3D, and
   leaves everything as it was before that step. The stopped work can take a little
   longer to end in the background. If you start something new before it has, the box
   says it is waiting for that first, so two big steps never fill the memory at once.
   Making the print files can't be stopped once it has begun.
   **Processing** (above the sliders in step 1): most of the search runs on one
   processor core, but two of its slow steps, smoothing the scan and growing a
   margin around what was found, can run on an NVIDIA graphics card instead.
   **Automatic** uses a card for the big steps when the computer has one, and **CPU
   only** never does. The card only changes how long the search takes, never the
   model: it does the same sums as the processor, and at the start of every search
   ribprint tries it on a small made-up volume and leaves it alone if a single
   number differs. If the card fails part-way, that step is done again on the
   processor. Without an NVIDIA card (and on a Mac) everything runs as before. Most
   NVIDIA cards from 2012 on can help (a GeForce GTX 650 or newer, including every
   RTX), with an NVIDIA driver from late 2017 or newer. The card gets its work in
   pieces of a few milliseconds, so the screen keeps redrawing while it works, and a
   card that turns out much slower than the processor is left alone. The app and
   `report.json` say what each search ran on.
   While bone and cartilage are being found, the top-down view steps up and down
   through the scan and colors in what has been found so far, so you can watch it.
   Those colors are only a preview: the finished result replaces them, and if the
   search is stopped or fails, the slices go back to the last real result. Click or
   scroll a view to look around yourself while it works.
   When the model is ready the app moves to the **3D model** page, where the model
   fills the window. Click to delete, Undo, Remove loose cartilage
   specks and Export print files all work there (from the small card on the right,
   which **Hide panel** tucks away). **← Back to scan**, the **Scan** tab or Esc
   brings back the slices and settings; **Full screen** above the small 3D view, or
   the **3D model** tab, goes back to the model. Click a spot on the model to see it
   on the slices: the app goes back to the **Scan** page with the crosshairs there.
   That also works while the 3D model is out of date, for example after painting:
   click the next rib on the old model to jump to it on the slices and keep
   painting, and press **Update 3D preview** when you want the model to show your
   changes. Until then the 3D view says it is out of date, and deleting in 3D waits
   for the update.
2. **Find bone and cartilage** again only if you want other settings: the sliders
   set how bright bone, cartilage and calcium must be. The shoulder blades, collar
   bones and arm bones are left out, so the model is the rib cage, spine and
   breastbone; check **Shoulder blades, collar bones and arms** to keep them. Uncheck **Spinal
   canal, filled in** to leave that part out. A yellow
   box warns about scans the rules don't suit (a grainy, sharpened "lung" series, or
   a MIP series).
3. **Touch up** on the front, side and top-down slices: *Paint* or *Erase* bone,
   cartilage, disc, calcium, metal or spinal canal, or *Delete piece* to remove one bone. Ctrl+Z undoes.
   Hand edits survive re-running step 2. Press **Enlarge** above a slice view (or
   double-click its title bar) to make it as big as all four views together for finer
   painting. While enlarged, scroll to change slice, use **Front**, **Side** and
   **Top-down** in the bar to switch views, and press **Back to four views** or Esc to
   return.
   **Highlight faint cartilage in cyan** marks automatically detected cartilage
   whose original CT value falls below the clear cartilage threshold used for
   that search. Noise can also cause this. The highlight is a visual check only,
   excludes hand edits, and never prints.
   **Gaps**: after a search, the message at the bottom and **Last search** in step 1 say
   how many short gaps in the cartilage were left open and how many gaps in bone the
   automatic fixes join. A gap can be real, or
   tissue too faint to find, so compare the model with the slices. A CT can't tell the
   soft tissue that holds ribs together from muscle, so the model doesn't show it. The
   lowest front ribs often end free in the model. A gap in the model is not a sign of an
   injury by itself. Uncheck **show
   colors** to see the scan itself. Bone is only joined in the model with the automatic
   fixes; the joins are green with **show automatic fixes** checked. `report.json` lists each one: how long it is (`gap_mm`), and where it starts
   and ends (`from_voxel` and `to_voxel`: slice, row and column, counted from 0). For a
   cartilage gap it also gives the typical brightness in the middle of the gap
   (`median_hu`) and the width of any dark stretch in it (`dark_span_mm`), which makes a
   real separation more likely.
   **Dark spots in the cartilage**: both models leave out cartilage at dark spots that look like gaps. Some may be
   sound cartilage: noise can look the same. Dark spots the scan doesn't settle are left as found, such as
   where two cartilages touch side by side. The message after a search counts both, in the height you keep. Other gaps may still be
   hidden, even outside the marked spots. With **show automatic fixes** checked, the slices show the first in white
   and the second in black, and `report.json` lists both with place and size (`cartilage_cuts`,
   `cartilage_dark_not_cut`).
   **Delete a bone in 3D**: press **Click to delete** above the 3D view, point at a
   bone (it turns red), and click. Only that bone goes: ribprint splits the model into
   each vertebra, each rib, the breastbone and any other loose bones (the skeleton is
   otherwise one joined lump on CT, since each rib touches its vertebra). Two
   vertebrae with no disc seen between them (fused, or a disc too thin for the scan
   to show) go as one piece. Cartilage,
   discs, calcium and the spinal canal go one joined piece at a time. Anything you painted in is its
   own piece, so deleting it never takes the found cartilage or bone it touches.
   Ctrl+Z brings it back. Delete modes switch off when you change page, so a click
   meant to look around never deletes anything.
   **Help → Save log…** writes a text file listing every step
   (open, find, paint, erase, delete, undo) with sizes and slice numbers and no
   patient details. Attach it when you report a problem.
   **Remove loose cartilage specks** clears tiny cartilage bits that touch no bone.
4. **Keep this height**: trim the top and bottom of the print. A whole-body scan
   starts as just the chest; drag the sliders to take in more.
5. **Update 3D preview** to see your touch-ups in 3D (after a speck
   clean-up it updates by itself), then **Export print files**
   (`print_model.3mf` with every part named and colored, the STLs and viewer.html). Each
   export goes into a new folder of its own inside the folder you pick, named after the
   title and the date and time (for example `3D model from CT scan 2026-12-13 19-30`),
   so several exports never mix or overwrite each other. To send someone the scan itself, use
   **File → Save scan copy without patient details…**.
   Above the preview button you choose the model: **As found**, which every scan starts
   with, or **With the automatic fixes**, which usually prints more reliably (see
   [See what the fixes did](#see-what-the-fixes-did)). The export button, the message
   after an export and `report.json` say which one you export.
   Once the 3D preview is built, the print's size shows under **Print size** (width ×
   depth × height in mm). Open **Check it fits my printer** and type your printer's
   build space: it says whether the model fits as it stands, and if it doesn't,
   **Shrink every part together to …%** sets the print size so it does, keeping the
   parts lined up. A [display stand](#a-stand-to-show-it-on) can be made with the print, at the same size. Check **Shrink the print to fit by itself** and it is set each time the
   3D preview is updated, never above life size. Your printer's size and that choice are remembered.

**Dark mode**: the app starts light or dark to match your computer. Press **Dark mode**
(or **Light mode**) at the top right to switch; it remembers your pick next time. The
shared viewer.html has the same choice as a small **Dark** / **Light** button on its panel.

Everything runs on your computer; nothing is uploaded.

**New versions**: a few seconds after it starts, the app makes one plain request to
GitHub for the list of ribprint versions, and if a newer release has been published (test builds don't count) a small note at the
bottom right links to the download page. That request carries nothing about you, your
computer or your scans (not even which version you have), it never interrupts a scan,
and if you're offline you won't notice it. To turn it off, open **About** at the bottom
right and turn off **Check for a newer version when ribprint starts**. There's no
automatic update: you download the new version yourself.

## For developers: run from the source code

You only need this to change ribprint's code. To just use it, take the
[download](#download-nothing-else-to-install) instead. Running from the source code
needs Python 3.10 or newer:

```
pip install -r requirements.txt
python -m ribprint.app
```

Without pywebview (or with `--browser`) the app opens in your web browser instead.
On Linux the app's own window needs GTK and WebKit (`pip install pywebview[gtk]`).

## Use from the command line (developers)

```
python -m ribprint SCAN_FOLDER OUTPUT_FOLDER
```

This makes the model **with the automatic fixes**. For the model as found, which the app
starts with, use the app (see [See what the fixes did](#see-what-the-fixes-did)).

`SCAN_FOLDER` is the folder of DICOM files (for example copied off the scan CD),
or a single `.nrrd`, `.nii.gz` or `.mha` file. If a folder holds several series,
ribprint starts with the plain CT series with the most slices, preferring it to
sharpened lung or bone series. For comparable stacks it checks a central slice
and can recommend a matching view with substantially less grain. This is a
quick comparison and cannot verify the body region. See the choices with `--list`.

`OUTPUT_FOLDER` must not already hold a model: ribprint stops rather than mix two.
If slices are missing or unevenly spaced, it warns that the model's shape can't be relied on.

Useful options:

- `--region whole`: everything scanned (the default, `chest`, keeps the rib cage height,
  which is all of a chest CT); `--region lower-ribs`: only the band around ribs 8 to 12
- `--keep-shoulders`: keep the shoulder blades, collar bones and arm bones
- `--no-cartilage-noise-compensation` turns off the extra smoothing on grainy scans.
- `--calcium-hu 200`: calcium sensitivity. Lower finds fainter calcium but may mark plain cartilage
- `--no-discs`, `--no-calcium`, `--no-metal`, `--no-viewer`
- `--no-canal`: don't look for the spinal canal, and don't fill it in
- `--scale 0.5`: print at half size
- `--fill-hollows`: save `all_parts.stl` with its sealed hollows filled in solid (its
  outside stays the same; the 3MF and the separate parts keep the hollows)
- `--stand "..."`: also save a display stand for the print at this `--scale`, with these words
  on its base (or `--stand` by itself, after the two folders, for none)
- `--title "..."`: title shown in the viewer
- `--nrrd-to FOLDER`: save the selected CT series as one compressed NRRD, then stop
- `--anonymize-to FOLDER`: write a copy of the scan with patient details removed, then stop

## What it has been tested on

None of these scans are in this repository, and no patient details from them are
used anywhere.

| Scan | What it showed |
|---|---|
| Fake CT scans made by the tests (`tests/`) | Every build is checked on them: bone holes, cartilage, discs, calcium, metal implants, thin rib ends, shoulders, bowel dye, joins and patient details. |
| A public research whole-body CT (3.3 mm slices, arms up, dye in the bowel), the one used in the embodi3d "CT to 3D print" tutorial | Ribs and discs come out well; arms, shoulders and bowel dye are left out. The cartilage looks rough: much of it is calcium, which CT can't tell from bone, and the thick slices show as steps. The app warns about both. |
| A volunteer's chest CT, three series from the same scan: thin 0.8 mm, 2 mm, and a sharpened "lung" series | The thin and 2 mm series give nearly the same model (the 2 mm one finds fewer discs). The lung series finds far too much cartilage, so the app warns about it. Vertebrae: the thin series finds the joints between the vertebrae down most of the chest, thin upper-back discs included; the 2 mm series finds most of them and names the stretch where its slices are too thick to see the thinnest discs. |
| A 1 mm chest CT with a sharpened "lung" filter and no dye | Grainy: false cartilage in the side and belly wall muscle. The app warns; clean up with *Remove loose cartilage specks*, *Click to delete* or *Erase*. |
| A 4 mm MIP chest CT with dye in the blood | The dye-filled heart is left out and the spine kept, but some belly organs come out as bone. The app warns about MIP series. |
| A CT angiogram (dye in the blood, checking for a clot), with a side-view copy | The heart, the lung artery and the aorta (about 750 ml of dye-filled blood) are left out; ribs, cartilage and spine kept. |
| 24 public research scans (1.5 mm) with the spinal cord already marked in them, drawn at random. The rules were worked out on other scans | The spinal canal is found in 23 of them. On average 97.3% of the marked cord lies in the filled canal (87% in the worst scan), and no wrong space was filled. Every stretch left open was named; most of them are low in the sacrum. In the scan where no canal is found, dye in the canal is as bright as bone and shows as bone. |
| 27 public research scans (1.5 mm) with rib cartilage already marked in them | Compared with those marks, the model finds 64% of the cartilage on average (59% before), with 30 ml of false cartilage (97 ml before). It varies a lot from scan to scan: 38% to 88% found (measured before the check for dark spots was added). Dye in the bowel or in small blood vessels can still show as bone. |
| 38 public research scans (1.5 mm) with the ribs already marked in them, for the [display stand](#a-stand-to-show-it-on) only (made and tried on the computer, none of them printed) | 21 show the first ribs whole, or nearly. Only 4 of those get a stand, the same ones at 50, 55 and 60% size and at life size, and going by the marks each stand touches the first pair and no other rib. In most of the others, large blood vessels full of dye or the thyroid gland are still in the model in front of the spine. With everything but the skeleton taken out of the same models, 19 of the 21 get one at 50 and 55%, 18 at 60% and 17 at life size. In the other 17 the top of the scan cuts into the first ribs or leaves them out: one of those gets a stand, held by the next pair that is whole. Whenever there is none, the app says why. |
| 22 more public research scans that show the neck too, for the display stand (tried the same way) | Only 4 get one, and not at every size (4 at 50%, 3 at 55%, 2 at 60%, 4 at life size), each held by the first pair and no other rib. In most of the others the upper back leans far forward, large blood vessels full of dye are in front of the spine, or there is no room between the top ribs for the middle of the arm. |

The best scan to use is a plain chest or chest-and-belly CT in the soft-tissue
("standard" or "body") series, with slices of 1.25 mm or thinner. Slices of 2 mm work
too. The thicker the slices, the rougher the model: thin cartilage and small gaps get
missed or joined. A sharp scan doesn't make sure the model is right.

The NVIDIA graphics card option was compared with the processor on all of these scans
and on the fake ones: the same model, voxel for voxel. That comparison ran the card's
kernel code on a processor (a stand-in for the card), cut into small batches and short
launches, and with the card made to fail part-way. The compiled file a card is given is
also run instruction by instruction on an ordinary computer, and gives the processor's
numbers. On a real card, one model has been tried so far (an
RTX 2060): there the check at the start of the search passed, and the card ran its
steps of a search without a failure. A whole model made with a real card has not yet
been compared with the processor's voxel for voxel, which is one reason the app checks
the card itself at the start of every search. On a computer with an NVIDIA card,
`python tests/test_acceleration.py --require-gpu` runs the comparison on that card.

## How it works (no AI needed)

ribprint uses plain rules, no AI model, so the download stays small, it runs on an
ordinary computer with no graphics card, and every step can be checked. (An NVIDIA
graphics card, if there is one, can do two of the steps faster, with the same result.)

CT brightness (Hounsfield units) tells tissues apart: bone is above about 200,
cartilage and discs about 70 to 150, muscle about 40. ribprint smooths the scan to
calm the noise, finds bone, then looks for cartilage-bright tissue touching bone at
the front of the chest, and discs as flat pads sandwiched between vertebrae.
On scans with thick slices a disc is often only one slice tall, so ribprint also
looks up and down the spine for thin layers darker than the bone above and below
them, at the spine's center line.

**Vertebrae** (`ribprint/spine.py`): in the upper back a healthy disc is only a few
millimeters tall, and a worn or squashed disc can be thinner still, so on CT the
bone above and below blur together and the spine looks like one solid column. A
thin disc still shows as a thin dark line across the vertebral body, with the
bright end plates of the two vertebrae right above and below it. ribprint follows
the middle of the spine up the scan (it may curve, as with scoliosis), outlines the
vertebral body, and scores each spot by how much darker it is than the brightest
bone a few millimeters above it and below it. A joint between two vertebrae is a
clearly dark, thin, roughly flat line (it may tilt up to 40°) across most of the
body, with end plates right against it; that line becomes disc. Dark spots inside a
vertebra (veins, fatty marrow) don't count, and a flat dark band of spongy bone in
the middle of a vertebra has only more spongy bone around it, so it doesn't count
either (an older rule took some of those for discs, which split the vertebra in two;
they now go back to the bone). Nothing is made up: where the scan shows no line
(vertebrae fused, or a disc too thin for this scan), the vertebrae stay joined, as
the scan shows them. The report lists every joint found and the places worth a look:
a stretch of spine much longer than the vertebrae nearby with no disc seen, and two
disc lines unusually close together. A model can't show whether a disc is healthy,
worn or injured, or whether vertebrae are fused: compare with the slices and ask a
doctor. Thin dark lines are only looked for on slices 2 mm thick or thinner.

**Spinal canal** (`ribprint/canal.py`): ribprint follows the empty space between the
vertebral bodies in front and the arches behind, slice by slice, along a spine that may be
bent or lie at an angle, and measures from the middle of it to the bone all around. Where
a wall is missing, at the openings for the nerves or between two arches, it carries the
wall on from the levels above and below, so the filling doesn't run out through the
opening. Seen from above, a hollow vertebra, a nerve hole in the sacrum, the skull and a
leg bone look like a canal too. So a stretch only counts as canal where there is a
vertebra around it: a broad body in front and an arch behind. Where the walls don't settle
it, that stretch is left open and named. The filling only takes empty space, never the
place of bone, cartilage, disc, calcium or metal. The one exception is bone that isn't seen on
the scan, but was put in the canal by one of ribprint's own automatic fixes. So ribprint looks
twice: first at the bone the scan shows, and then at all of it but what fills up the canal found
in the first look. That was a mistake of the fix, and it is taken out again. Bone that only makes
the canal narrower stays: it can be a broken vertebra that bulges into it. Where such a vertebra
touches a filling like that, or closes the canal almost completely, the two can't be told apart.

On whole-body scans it finds the lungs and only looks for cartilage from a little
below them to just above them, so arm and thigh bone marrow isn't mistaken for it.
All the front cartilage is usually one joined piece (often 100 to 200 ml), so only
pieces thicker than any cartilage (organs) or bigger than 400 ml are left out.
Thin cartilage blurs fainter, so after finding the clear cartilage (85 HU and up),
ribprint measures the tissue around it on this scan and adds fainter pieces joined
to it, down to halfway between the two (never below 65 HU). A cartilage only a few
mm thick can stay below that on the strong blur all along its length; on clean scans
ribprint also looks for it on a lightly blurred copy, where it is as bright as any
other cartilage (grainy scans skip this, as their noise would look like cartilage).
In some people cartilage is hardly brighter than muscle (65 to 75 HU next to 50), so
no fixed cut-off can tell the two apart. There ribprint goes by shape
(`ribprint/bands.py`): from the front end of a rib it follows, cross-section by
cross-section, a band that goes on in line with that rib and stands out from the
muscle around it. The bar is set from this scan's own muscle and grain. The band stops
where the scan stops showing it, and the unfiltered scan is checked for dark lines
across it, straight or at a slant, to leave a tear open. A tear can be too faint to see
in such cartilage: one about as bright as muscle and only a voxel or two wide, or a
wider one nearly as bright as the cartilage. It is then colored as cartilage. The app
warns when it followed about 2 ml or more this way: check these places on the slices.
The front ends of the ribs are hollow, with a wall that can be a pixel thick and
barely brighter than cartilage, so they used to print as open cups. ribprint keeps
a pixel that is clearly brighter than the tissue on both sides of it (a thin wall),
then (in the model with the automatic fixes) closes and fills each rib end where it meets its cartilage, never making a ring
of bone or joining two bones. Thin walls and thin cartilage only count next to the
skeleton, not next to small loose bright bits such as contrast dye in the bowel.
Calcium is a bright spot inside cartilage or a disc that isn't part of a rib or
vertebra.
Shoulder blades, collar bones and arm bones are told apart by where they sit: ribs
hug the lungs, while a shoulder blade lies outside the ribs behind and to the side,
a collar bone runs out from the top of the breastbone around the top of the lungs,
and the arms are past the sides of the chest. Bone far from the lungs, off to one
side and in the upper chest marks them, and bone right next to the lungs or in the
middle (spine, breastbone) marks what stays; where they touch, the bone is split at
its narrowest point, as at a joint. Anything that reaches the spine is a rib and stays.
Small loose bright pieces deep in the belly, away from the skeleton and not wrapped
in cartilage (contrast dye in the bowel, mostly) are left out too, with the
cartilage-bright bowel wall around them; calcium inside costal cartilage stays.
On scans with dye in the blood (CT angiograms), the heart chambers and big vessels
are as bright as bone. They are told apart by their insides: a bone has a bright
shell and a darker middle, a dye-filled heart chamber is brightest in the middle.
That rule only runs once a heart-sized pool of this kind is found between the lungs,
and the aorta beside the spine is then followed by its smooth, even brightness.
No cartilage is looked for deep inside the rib cage (heart, liver, stomach), and a
piece that lies mostly deep in the belly is taken for bowel or another organ.
An organ that dye made as bright as bone (a kidney, mostly) is left out when it is thick,
deep in the body, free of the skeleton and has nothing as hard as bone in it, and only
when something else in the scan looks like dye too (in the blood or bowel, say).
Metal (screws, plates, rods, sternal wires, clips) is far brighter than any bone:
most scanners store it at their top value, 3071 HU. A piece counts as metal when a
core of a few touching voxels is at least 3000 HU (sharpened series push single
voxels at the edge of dense bone that high, but not a solid core), and it reaches out
from there through voxels of 2500 HU or more, then up to 1.5 mm through voxels of 2000
HU or more. Before bone and cartilage are looked for, the metal is filled in from the
tissue around it, and the voxels next to it keep the lower of their own value and
that, so the metal's glow doesn't become a shell of false bone. Metal at the skin or
outside the body (ECG leads, cables, jewelry) is left out. Contrast dye where it is
injected can be as bright as metal: metal-bright pieces lying in blood left out for
dye are left out with it, and on any scan with dye the app warns that a metal part
near the arm or neck veins may be dye.
Every threshold is a setting in `ribprint/segment.py`.

The surfaces (`ribprint/mesh.py`) come from marching cubes on each part. Where bone
meets cartilage both surfaces cross the same voxel edges, so those points are made
one; the outside of the model is then smoothed as a single surface with the
windowed-sinc filter that VTK and 3D Slicer use, the hidden meeting faces among
themselves, and each part is given back the small volume the smoothing took.

## Known limits

- Only metal implants are found. Plastic ones (PEEK cages and plates, used in some
  spine and rib surgeries) look much like soft tissue on CT, so they are not in the
  model, even when their metal screws are. Metal makes streaks on CT, so bone,
  cartilage and discs within a few centimeters of it can show false holes or extra
  bits. Very small metal can be missed on thick-slice scans and then shows as bone,
  and tooth enamel and fillings show as metal if the scan reaches the mouth.

- Calcium fused onto a rib tip or vertebra edge looks like bone on CT and isn't
  separated automatically. The app's paint tool (step 3) is meant for those.
- On very noisy scans, cartilage comes out lumpier and thin thoracic discs can be
  missed, so check the model before printing.
- On scans with thick slices (3 mm or more), discs are found as thin dark layers
  in the spine, but the top few in the chest and the lowest one can still be missed.
- A disc squashed thinner than about 2 mm can be missed even on a thin-slice scan:
  the two vertebrae then stay joined in the model, and the report names that stretch
  of spine so you can check the slices there.
- The spinal canal part is the filled-in space, not the spinal cord. A CT can't tell the cord from
  the fluid and fat around it, so this isn't the shape of the cord. It can't show a bulging disc,
  or a pressed cord or nerve. Where ribprint can't follow the canal's walls, it leaves the canal open and
  says so: supports can then still go up that stretch.
- A passage through bone less than 10 mm wide that runs through every slice kept looks
  just like the inside of a bone cut off at both ends, so it can be colored in, in the
  model as found too. Keep more of the height, so that its openings show.
- On scans with contrast dye in the blood, real bone beside that blood (ribs, spine,
  breastbone) can be left out with it where both are about as bright, and organs can
  still show as bone or cartilage. The app says so when it notices the dye, but it can
  miss dye, so compare the model with the slices.
- Contrast dye in the bowel is left out when it lies deep in the belly; dye close
  under the skin or right against a bone can stay. Use *Click to delete* or *Erase*
  to remove it.
- If fluid around a lung keeps it away from the ribs, check that no rib piece in the
  upper back went out with the shoulder blades (check the shoulders box to compare).
- Sharpened "lung" series and MIP (maximum intensity) series give too much
  cartilage, and on a MIP the belly organs can come out as bone. The app warns about
  both. Use the plain soft-tissue series when there is one, or clean up with
  *Remove loose cartilage specks*, *Click to delete* or *Erase*.
- Very thin slices (under 1 mm) over the whole chest need a lot of memory: about
  6 GB while bone and cartilage are found, and 4 to 11 minutes. A computer with 8 GB
  may struggle; a 2 mm series of the same scan is quicker and gives nearly the same model.
- **A CT scan is a still picture.** A rib that only slips when you move, breathe or
  twist can look normal on it, so a normal-looking model does not rule out slipping
  rib syndrome. A hands-on exam (such as the "hooking" test) or a moving ultrasound
  can show what a still scan can't.
- **Gaps in the cartilage can go either way.** A gap can be a real separation, and no
  automatic fix joins one. But the search can take what lies in a gap for cartilage when
  it is about as bright, which hides the gap. Faint, thin cartilage can also be missed, which can make a healthy rib
  tip look detached. Gaps are not marked in 3D: the app says how many it found after a
  search, and `report.json` lists where each one is. The program leaves out
  cartilage at dark spots that look like gaps, and some may be sound cartilage: each is counted, listed and shown on the slices. Other
  gaps may still be hidden, even outside the marked spots. The model with the automatic fixes
  joins short gaps in bone, which can hide a real one: they are green on the slices with
  **show automatic fixes** checked. The model as found leaves them open.
  Compare the model with the slices.
- **Ribs that look apart in the model may be held together in the body.** A CT can't tell
  the soft tissue that holds ribs together from muscle, so the model doesn't show it. The
  lowest front ribs often end free in the model. A gap in the model is not a sign of an
  injury by itself.
- The display stand is fitted and tried on the computer only, for a print that comes out in
  its exact shape. Real prints sag and shrink a little, so try the fit with care. The whole
  print hangs on the first ribs, and those can be thin on a small print. The ribs met first from
  below, beside the spine, are taken for the top pair. For every stand made on the public scans
  above they were the top pair that is whole, but check it on yours: look from above.
- MRI is not supported yet.
- Not a medical device. For understanding and education, not diagnosis.

## Tests

```
python tests/test_phantom.py
python tests/test_canal.py
python tests/test_ribtrace.py
python tests/test_threemf.py
python tests/test_stand.py
python tests/test_app.py
python tests/test_acceleration.py
```

Builds fake chest CTs and checks bone holes, cartilage, discs, calcium, watertight
STLs, joins that meet flush, the 3MF file, the app's delete and undo, opening
`.nrrd` files and that no patient details leak. `make_phantom.py` is
a simple cage (normal and very noisy, with faint spots); `make_phantom_real.py` is
shaped like a normal adult rib cage (flat curved ribs, costal margin, breastbone,
spine T1-L3, optional scoliosis), and with `real_problems=True` adds what made a
real scan hard: thin-walled breastbone and rib ends with dark marrow, faint
cartilage joined into one big piece, the liver right behind it, and discs closed
off by bony rims. `thin_problems=True` adds what was still wrong after that: rib
ends that are open, faint-walled cups of fatty marrow where they meet their
cartilage, and a cartilage only 5 mm thick. `shoulders=True` adds shoulder blades
and collar bones (joined to the breastbone, to each other and by a thin link to a
rib) and contrast dye in a cartilage-bright bowel wall, all of which must be left out
without losing any rib. No real patient data is in this repository.

`test_stand.py` makes display stands for a made-up rib cage and measures which ribs they
touch, that the model's own files don't change, and what happens when no stand can hold it.

`test_acceleration.py` checks the NVIDIA graphics card option on any computer, with
a stand-in for the card: batches, short launches that follow the card's speed, low
graphics memory, the check against the processor at the start of a search, and going
back to the processor when the card fails or is too slow. `ribprint/filters.ptx` holds
the two compiled kernels the card runs; their source is `ribprint/filters.cu`. The
tests also run that compiled file instruction by instruction (`tests/ptx_interpreter.py`)
and compare it with the processor. Every build compiles the source again and compares
the result with the shipped file byte for byte (`packaging/compile_filters.py --check`,
which fetches NVIDIA's 2017 compiler with `--fetch` and needs no graphics card). That
old compiler is on purpose: its output loads on the most cards and drivers. `tests/window_navigation.py` is run by hand on a desktop: it opens the real
window and clicks through painting and jumping between ribs.

## How the downloads are made

GitHub builds them automatically (`.github/workflows/build.yml`) on Windows, Mac and
Linux with [PyInstaller](https://pyinstaller.org), which packs Python and every
library into one file. Each download is then started once with `--self-test`: it
converts a small fake scan, removes fake patient details, starts the app's local
server and checks that the graphics card kernels are packed in, and the build fails
if anything is missing. Every push to `main` builds all
three and puts them on the
[latest build page](https://github.com/Lotsof3D/ribprint/releases/tag/latest-build)
(replacing the previous ones), and a tag such as `v0.2.0` also publishes a release. The exact library versions are in
`packaging/constraints.txt`.

To build one yourself on your own computer:

```
pip install -r requirements.txt pyinstaller -c packaging/constraints.txt
pyinstaller packaging/ribprint.spec --noconfirm
dist/ribprint --self-test result.txt      # Windows: dist\ribprint.exe
```

## License

[MIT](LICENSE): free for anyone to use, change and share, as long as the license
notice stays with it. The downloads also contain other open-source software; the app shows
those licenses under **About**.
