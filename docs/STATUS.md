# Status (updated 2026-11-28)

## Experiment design
Runs (same yolo11n.pt init, same hyperparams, SGD lr0=0.01, 640px, fixed epochs, seed 0, evaluated on last.pt):
- yolo11n_pretrained: COCO weights, no fine-tuning (only car/pedestrian comparable)
- sup_day: day_train GT (4000)
- sup_day_x2: day_train + day_extra GT (8000) — controls for data quantity / step count
- pseudo_t30/t50/t70: day_train GT + night_train (4000) teacher pseudo-labels at conf >= 0.3/0.5/0.7
- oracle: day_train GT + night_train human GT — upper bound
- dino_basic: Grounding DINO tiny, prompt "car . pedestrian . cyclist"
Test: 1000 day + 3929 night (all) from official BDD val (official test labels aren't public). Val for training: day_val (500). night_val (300, from train split) only for teacher prompt selection.

## Done
- All pipeline code written: prepare_bdd, predict (teacher + students), build_datasets (pseudo-label conversion + pseudo-label quality vs GT), train, evaluate, benchmark, plot, qualitative, run_all.sh, notebooks/colab_run.ipynb
- Tests: 30 pass + 1 slow teacher test (OD_SLOW=1) passing; fake BDD generator scripts/make_fake_bdd.py
- End-to-end smoke test on fake data (CPU/MPS, 1 epoch) ran every script successfully. Those numbers are meaningless and are not in results/.
- Fixed: teacher returned the same person as both pedestrian and cyclist; added class-agnostic NMS (IoU 0.9)

## Data (real, built locally 2026-11-28)
- Source: bdd100k_images_100k.zip + bdd100k_labels.zip (original 2018 per-image labels; person->pedestrian, rider->cyclist)
- Subset: 17,729 images, 1.0 GB -> ~/Downloads/bdd_subset.zip (upload to MyDrive/obstacle-distill/)
- night_test = all 3,929 night val images (cyclist is rare: only 125 night-test cyclist boxes)
- night_val has only 3 cyclist boxes, so prompt selection says little about the cyclist class

## Blocked on user
- Upload bdd_subset.zip to Drive; run the Colab notebook on a GPU runtime

## Results
None yet. No GPU experiments have been run.
