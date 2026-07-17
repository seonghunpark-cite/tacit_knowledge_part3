# Hemisphere load-cell simulation

## Model

- Plywood: 800 x 800 x 18 mm
- Plywood mass: 9 kg
- Hemisphere radius: 300 mm
- Load cells: 5 vertical support points
- Sensor coordinates:
  - S1: (0, 0) mm
  - S2: (-300, -300) mm
  - S3: (300, -300) mm
  - S4: (300, 300) mm
  - S5: (-300, 300) mm

The hemisphere is currently a transparent full sphere used only for visualization.
Its lower half overlaps the plywood, so only the upper hemisphere is visible.
It has no independent mass; the rigid body's mass and inertia correspond to the
9 kg plywood only.

The five TAL220 units are simplified as fixed contact pads. MuJoCo touch sensors
sum the normal contact force around each pad. This first model does not simulate
the detailed aluminum beam deformation of each TAL220.

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python run_simulation.py
```

The simulation first settles for 3 seconds, measures a baseline, and then applies
a 50 N moving load around the hemisphere at a 45-degree polar angle.

Output:

```text
hemisphere_loadcell_log.csv
```

Plot the result:

```bash
python plot_results.py
```

## Important configuration

In `run_simulation.py`:

```python
FORCE_DIRECTION = "normal"
```

Available modes:

- `"vertical"`: force is always vertically downward. The load-cell center of
  pressure should approximately follow the horizontal contact coordinates.
- `"normal"`: force is directed along the hemisphere surface normal toward the
  sphere center. The vertical load-cell center of pressure generally does not
  equal the contact point.

This distinction is physically important. For a perfect hemisphere, all normal
force lines pass through the sphere center. Five single-axis load cells measure
only vertical reactions, so normal pressing location is weakly observable from
their outputs. The simulation is intended to quantify that limitation before
building the hardware.

## Current simplifications

- Plywood and hemisphere are one rigid body.
- Plywood bending is not included.
- Hemisphere mass is not included.
- Prepreg deformation, friction, adhesion, and viscoelasticity are not included.
- TAL220 geometry and strain are replaced by contact-force sensors.
- The applied force is an ideal external force rather than a robot fingertip.

The next stage can replace the ideal external force with a robot or press tool,
then add plywood flexibility and experimentally calibrated sensor response.
=======
# tacit_knowledge_part3
