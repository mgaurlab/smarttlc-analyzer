# Test data

`uv254_two_lane_plate.jpeg` is a UV 254 nm photograph of a silica plate (ethyl acetate + hexane) with two lanes.
`uv254_plate.tlcproj` holds a ready analysis of it: four plate corners, origin and front lines, two lanes
(Std-1, Sample-1) and the spots detected on the green channel.

Expected results (tolerance about 0.02 Rf):

| Lane | Main spot Rf | Other spots |
|---|---|---|
| Std-1 | 0.09 | faint spot near 0.55 (below the default threshold) |
| Sample-1 | 0.09 | 0.57 |

Open it with `python run_smarttlc.py test_data/uv254_plate.tlcproj`. The red channel carries almost no signal
on this plate, so spot detection on it should find nothing.
