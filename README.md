# From Proving Ground to Simulation: A Two-Dimensional Behavior Model of an Automated Shuttle

Low-speed automated shuttles are increasingly deployed in mixed traffic, where they share space with other vehicles and vulnerable road users (VRUs). Their independent safety assessment still mostly relies on costly physical tests, and can therefore only cover a limited number of scenarios. Simulation-based assessment could extend this coverage, but requires a shuttle model validated against the real vehicle's behavior. 

This repository contains a two-dimensional microsimulation model of an automated shuttle. Built on the existing interaction framework of [AV-Simulation-at-Intersections](https://github.com/SaeedRahmani/AV-Simulation-at-Intersections).

<img src="assets/ez10.jpg" alt="EasyMile EZ10 shuttle" width="480">

*EasyMile EZ10 shuttle in Bern. Photo: Hadi, 2021, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Bern_-_selbstfahrender_Bus.jpg), CC0.*

The model is calibrated on proving-ground runs of an EasyMile EZ10 shuttle from an open dataset collected by the European Commission's Joint Research Centre (JRC) at the ZalaZONE proving ground in Hungary, and validated on unseen runs, including VRU-dummy scenarios. Given the map and the recorded start and goal poses, the model plans its path and responds to the recorded road users.

<img src="assets/site_overview.png" alt="Test site with the recorded runs" width="420">

*The Smart City module of the ZalaZONE proving ground with the 72 recorded runs used (`python -m figures.appendix.site_overview`).*

| calibration (vehicles) | runs | validation (vehicles) | runs | validation (VRUs) | runs |
|---|---|---|---|---|---|
| cut-in | 14 | bus stop | 5 | pedestrian crossing | 17 |
| junction yield | 9 | oscillating leader | 4 | cyclist crossing | 2 |
| car following | 6 | static vehicle | 1 | cyclist following | 4 |
| lane change | 3 | | | cyclist oncoming | 4 |
| beside shuttle | 3 | | | | |
| **total** | **35** | | **10** | | **27** |

![Live view of recording 73](assets/live_view_073.gif)

*Live view of recording 73 (played at three times real time speed).*

## Setup

### 1. Workspace

Create a folder that will hold the repository and the data, for example `workspace/`, and clone the repository into it (or download it as a ZIP from GitHub, extract it there and rename the folder to `From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle`):

```bash
mkdir workspace
cd workspace
git clone https://github.com/Laurensvanschreven/From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle.git
```

### 2. Data

The model requires scenario data, defining the start and goal locations and the interacting road users, and a map, defining the lanes and static obstacles. Put both in `workspace/`, next to the repository:

1. Download the zip file of the [JRC shuttle dataset](https://data.jrc.ec.europa.eu/dataset/670fbd31-27c9-461b-a500-101021360702) and extract it as `workspace/JRC_shuttle_scenario_v2/`.
2. Download the OpenDRIVE map package from [BME](https://auto.bme.hu/en/downloads/). Copy its whole `SmartCity_SC/` folder to `workspace/`, or only the map files the model uses (`UTM33N_EPSG_25833/SC_ODR14-250225_V01.geojson` and `.xodr`).

The workspace then looks like this:

```text
workspace/
├── From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle/   # this repository
├── JRC_shuttle_scenario_v2/              # recordings
│   ├── cut_in/
│   │   ├── cut_in_054.csv
│   │   └── ...
│   └── ...
└── SmartCity_SC/                         # map
    └── UTM33N_EPSG_25833/
        ├── SC_ODR14-250225_V01.geojson
        └── SC_ODR14-250225_V01.xodr
```

To use a different structure, change the paths in `common/paths.py` accordingly.

### 3. Install

With [uv](https://docs.astral.sh/uv/). Install it first:

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then, from `workspace/`:

```bash
cd From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle
uv venv --python 3.11
source .venv/bin/activate          # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

Or with pip and Python 3.11, from `workspace/`:

```bash
cd From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle
python3.11 -m venv .venv           # Windows: py -3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 4. Build the caches

From `workspace/From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle/`, with the environment active:

```bash
python -m preprocessing
```

### 5. Check

Run one scenario with the live view:

```bash
python -m shuttle_sim 54 --live
```

## Running the simulation

```bash
python -m shuttle_sim --live
```

Without defining a scenario, the recordings are listed with their numbers. The splits are `calibration` and `validation`; `--split` picks the list (default `calibration`). A recording number or a full scenario name can also be given directly:

```bash
python -m shuttle_sim 107 --live
python -m shuttle_sim --split validation --live
```

| option | effect |
|---|---|
| `--live` | show the live view (without it, only the summary is printed) |
| `--speed 2` | live view at twice real time (`0`: as fast as possible) |
| `--off emergency slowdown following junction` | switch interaction modules off (`areas`: both safety areas, `all`: every module) |
| `--start 12.5` | start rolling at this time of the recording [s] |

## Project structure


Code:

```text
From-Proving-Ground-to-Simulation-A-Two-Dimensional-Behavior-Model-of-an-Automated-Shuttle/
├── common/          paths, cache handling, parameter loading, scenario and map formats
├── preprocessing/   raw data → cache/
├── shuttle_sim/     the simulation
├── fitting/         fits the parameters, writes them to params/
├── evaluation/      simulated drive vs recorded drive → results/evaluation/
├── figures/         paper/ and appendix/ figures → results/figures/; readme/ → assets/
├── assets/          images in this README
└── tests/
```

### Reproducing the results

```bash
python -m preprocessing
python -m evaluation
python -m figures.paper.results_table
```

### Refitting the parameters

```bash
python -m fitting
python -m evaluation
```

Or a part of the stages, e.g. `python -m fitting --from safety_corridor`.
