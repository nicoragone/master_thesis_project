
"""
Configuration parameters for the spinal kinematic model.

This module contains static parameters describing the model,
including rotation weights, joint associations and joint poses.
"""

# Scale factor used for mesh positioning
SCALE = 680

# Flexion-extension rotation weights
ROTATION_WEIGHTS_FE = {
    "L5": 0.125,
    "L4": 0.185,
    "L3": 0.204,
    "L2": 0.231,
    "L1": 0.255,
    "Torso": 0.0,
}

# Lateral bending rotation weights
ROTATION_WEIGHTS_LB = {
    "L5": 0.1356,
    "L4": 0.1812,
    "L3": 0.2452,
    "L2": 0.25,
    "L1": 0.188,
    "Torso": 0.0,
}

# Axial rotation weights
ROTATION_WEIGHTS_AR = {
    "L5": 0.355556,
    "L4": 0.037778,
    "L3": 0.037778,
    "L2": 0.0311111,
    "L1": 0.0288889,
    "Torso": 0.0,
}

# Association between each body and its corresponding joint
JOINTS = {
    "L5": "L5_S1_IVDjnt",
    "L4": "L4_L5_IVDjnt",
    "L3": "L3_L4_IVDjnt",
    "L2": "L2_L3_IVDjnt",
    "L1": "L1_L2_IVDjnt",
    "Torso": "torsojnt",
}

# Relative position of each joint
JOINT_LOCATIONS = {
    "gndpelvis": [0.0, 0.0, 0.0],
    "gndsacrum": [0.0, 0.0, 0.0],
    "L5_S1_IVDjnt": [0.0, 0.0, 0.0],
    "L4_L5_IVDjnt": [0.001, -0.0025, 0.0],
    "L3_L4_IVDjnt": [-0.0006, -0.0012, 0.0],
    "L2_L3_IVDjnt": [-0.0013, -0.0039, 0.0],
    "L1_L2_IVDjnt": [0.0014, -0.0038, 0.0],
    "torsojnt": [0.0, 0.0, 0.0],
}

# Relative orientation of each joint
JOINT_ORIENTATIONS = {
    "gndpelvis": [0.0, 0.0, 0.0],
    "gndsacrum": [0.0, 0.0, 0.0],
    "L5_S1_IVDjnt": [0.0, 0.0, 0.0],
    "L4_L5_IVDjnt": [0.0, 0.0, 0.0],
    "L3_L4_IVDjnt": [0.0, 0.0, 0.0],
    "L2_L3_IVDjnt": [0.0, 0.0, 0.0],
    "L1_L2_IVDjnt": [0.0, 0.0, 0.0],
    "torsojnt": [0.0, 0.0, 0.0],
}
