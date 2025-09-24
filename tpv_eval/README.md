# Total Perspective Vortex - Evaluation

This folder contains the minimal code required for evaluation per subject & marking sheet.

## Install
pip install -r requirements.txt

## Datasets
- PhysioNet EEGBCI will be downloaded by MNE on demand.

## CLI
python mybci.py [subject:int] [experiment_id:0-5] [mode:train|predict] [--pipeline ...] [--visualize] [--realtime]

- --aggregate6: aggregate over six official experiments
- --aggregate4: aggregate over four experiment types (marking sheet)

## Experiments (IDs)
0: left_vs_right__action
1: left_vs_right__imagery
2: hands_vs_feet__action
3: hands_vs_feet__imagery
4: imagery_vs_action__hands
5: imagery_vs_action__feet
