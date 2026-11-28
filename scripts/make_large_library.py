"""Build data/skills_large.yaml: the 32 tabletop skills plus 88 skills from other work cells.

Real skill libraries grow with every station a robot is deployed to. The extra
skills are valid but belong to other cells (conveyor, CNC tending, lab
automation, kitting, screwdriving ...). Many share verbs with the tabletop
skills, so they are hard negatives for retrieval and noise for the planner.
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
base = yaml.safe_load((ROOT / "data/skills.yaml").read_text())

# (name, description, params, pre, add, del)
G = "?o: graspable"
extra = [
    ("pick_from_conveyor", "Track an object moving on the conveyor belt and grasp it on the fly.", [G], ["on_conveyor(?o)", "handempty()"], ["holding(?o)"], ["on_conveyor(?o)", "handempty()"]),
    ("place_on_conveyor", "Set the held object down on the running conveyor belt.", [G], ["holding(?o)"], ["on_conveyor(?o)", "handempty()"], ["holding(?o)"]),
    ("pick_from_tray", "Pick a part out of a kitting tray slot.", [G, "?t: tray"], ["in_slot(?o, ?t)", "handempty()"], ["holding(?o)"], ["in_slot(?o, ?t)", "handempty()"]),
    ("place_in_tray", "Drop the held part into a free slot of a kitting tray.", [G, "?t: tray"], ["holding(?o)"], ["in_slot(?o, ?t)", "handempty()"], ["holding(?o)"]),
    ("pick_from_pallet", "Depalletise: grasp the top item of a pallet stack.", [G, "?p: pallet"], ["on_pallet(?o, ?p)", "handempty()"], ["holding(?o)"], ["on_pallet(?o, ?p)", "handempty()"]),
    ("place_on_pallet", "Palletise: put the held carton on the pallet in the stacking pattern.", [G, "?p: pallet"], ["holding(?o)"], ["on_pallet(?o, ?p)", "handempty()"], ["holding(?o)"]),
    ("pick_from_rack", "Take a tool off the tool rack.", ["?t: tool", "?r: rack"], ["on_rack(?t, ?r)", "handempty()"], ["holding(?t)"], ["on_rack(?t, ?r)", "handempty()"]),
    ("return_tool_to_rack", "Hang the held tool back on its rack hook.", ["?t: tool", "?r: rack"], ["holding(?t)"], ["on_rack(?t, ?r)", "handempty()"], ["holding(?t)"]),
    ("pick_from_feeder", "Grasp the next part presented by the vibratory bowl feeder.", [G, "?f: feeder"], ["presented(?o, ?f)", "handempty()"], ["holding(?o)"], ["presented(?o, ?f)", "handempty()"]),
    ("bin_pick_cluttered", "Pick one item from a cluttered bin using a learned grasp detector.", [G, "?c: tote"], ["in_tote(?o, ?c)", "handempty()"], ["holding(?o)"], ["in_tote(?o, ?c)", "handempty()"]),
    ("suction_pick", "Pick a flat object with the vacuum suction cup instead of fingers.", [G], ["flat(?o)", "suction_tool()"], ["holding(?o)"], []),
    ("open_cabinet_door", "Swing a hinged cabinet door open by its handle.", ["?c: cabinet"], ["not door_open(?c)", "handempty()"], ["door_open(?c)"], []),
    ("close_cabinet_door", "Push a cabinet door closed.", ["?c: cabinet"], ["door_open(?c)", "handempty()"], [], ["door_open(?c)"]),
    ("open_fridge", "Pull the fridge door open.", ["?f: fridge"], ["not door_open(?f)", "handempty()"], ["door_open(?f)"], []),
    ("close_fridge", "Shut the fridge door.", ["?f: fridge"], ["door_open(?f)", "handempty()"], [], ["door_open(?f)"]),
    ("open_machine_door", "Open the sliding safety door of the CNC machine.", ["?m: machine"], ["not door_open(?m)", "handempty()"], ["door_open(?m)"], []),
    ("close_machine_door", "Close the CNC machine door so the cycle can start.", ["?m: machine"], ["door_open(?m)", "handempty()"], [], ["door_open(?m)"]),
    ("load_cnc_vise", "Place the held raw blank into the CNC vise and clamp it.", [G, "?m: machine"], ["holding(?o)", "door_open(?m)"], ["clamped(?o, ?m)", "handempty()"], ["holding(?o)"]),
    ("unload_cnc_vise", "Unclamp the finished part from the CNC vise and lift it out.", [G, "?m: machine"], ["clamped(?o, ?m)", "door_open(?m)", "handempty()"], ["holding(?o)"], ["clamped(?o, ?m)", "handempty()"]),
    ("start_machine_cycle", "Send the start signal to the machine controller over the fieldbus.", ["?m: machine"], ["not door_open(?m)"], ["cycle_running(?m)"], []),
    ("open_valve", "Turn a valve handle counter-clockwise to open it.", ["?v: valve"], ["handempty()", "not valve_open(?v)"], ["valve_open(?v)"], []),
    ("close_valve", "Turn a valve handle clockwise until it is shut.", ["?v: valve"], ["handempty()", "valve_open(?v)"], [], ["valve_open(?v)"]),
    ("flip_switch", "Toggle a wall switch with the fingertip.", ["?s: switch"], ["handempty()"], ["switched(?s)"], []),
    ("turn_knob", "Rotate a knob on a control panel to a set position.", ["?k: knob"], ["handempty()"], ["turned(?k)"], []),
    ("type_on_keypad", "Press a sequence of keys on a keypad.", ["?k: keypad"], ["handempty()"], ["code_entered(?k)"], []),
    ("pull_lever", "Grip a lever and pull it down.", ["?l: lever"], ["handempty()"], ["pulled(?l)"], []),
    ("screw_bolt", "Drive the held bolt into a threaded hole with the electric screwdriver.", ["?b: bolt", "?h: threaded_hole"], ["holding(?b)", "screwdriver_mounted()"], ["fastened(?b, ?h)", "handempty()"], ["holding(?b)"]),
    ("unscrew_bolt", "Loosen and remove a bolt with the screwdriver.", ["?b: bolt", "?h: threaded_hole"], ["fastened(?b, ?h)", "screwdriver_mounted()"], ["holding(?b)"], ["fastened(?b, ?h)"]),
    ("mount_screwdriver", "Attach the electric screwdriver to the tool flange via the tool changer.", [], ["handempty()"], ["screwdriver_mounted()"], []),
    ("unmount_screwdriver", "Detach the screwdriver and park it in the tool changer.", [], ["screwdriver_mounted()"], [], ["screwdriver_mounted()"]),
    ("mount_suction_cup", "Change the end effector to the vacuum suction cup.", [], ["handempty()"], ["suction_tool()"], []),
    ("snap_fit_clip", "Press a plastic clip into its housing until it clicks.", ["?c: clip", "?h: housing"], ["holding(?c)"], ["snapped(?c, ?h)", "handempty()"], ["holding(?c)"]),
    ("route_cable", "Lay the held cable along a cable channel.", ["?c: cable"], ["holding(?c)"], ["routed(?c)"], []),
    ("plug_connector", "Push the held connector into its socket with force control.", ["?c: connector", "?s: socket"], ["holding(?c)"], ["plugged(?c, ?s)", "handempty()"], ["holding(?c)"]),
    ("unplug_connector", "Pull a connector out of its socket.", ["?c: connector", "?s: socket"], ["plugged(?c, ?s)", "handempty()"], ["holding(?c)"], ["plugged(?c, ?s)", "handempty()"]),
    ("apply_glue", "Dispense a bead of glue along the edge of the held part.", [G], ["holding(?o)"], ["glued(?o)"], []),
    ("press_fit_bearing", "Press a bearing into its seat using the arm's force limit.", ["?b: bearing", "?s: seat"], ["holding(?b)"], ["pressed_in(?b, ?s)", "handempty()"], ["holding(?b)"]),
    ("weld_seam", "Run the welding torch along a seam between two plates.", ["?p: plate"], ["torch_mounted()"], ["welded(?p)"], []),
    ("sand_surface", "Sand a surface with the orbital sander attachment.", ["?p: plate"], ["sander_mounted()"], ["sanded(?p)"], []),
    ("spray_paint", "Spray paint the part with even overlapping passes.", ["?p: plate"], ["spray_gun_mounted()"], ["painted(?p)"], []),
    ("deburr_edge", "Remove burrs from a machined edge with a deburring tool.", [G], ["deburr_tool_mounted()"], ["deburred(?o)"], []),
    ("polish_part", "Polish the held part against the buffing wheel.", [G], ["holding(?o)"], ["polished(?o)"], []),
    ("pipette_liquid", "Aspirate liquid with the pipette and dispense it into a well plate.", ["?w: well_plate"], ["pipette_mounted()"], ["dispensed(?w)"], []),
    ("pour_into_beaker", "Pour the held flask into a beaker in the fume hood.", ["?f: flask", "?b: beaker"], ["holding(?f)", "full(?f)"], ["full(?b)"], ["full(?f)"]),
    ("stir_beaker", "Stir the contents of a beaker with a glass rod.", ["?b: beaker"], ["holding_rod()"], ["stirred(?b)"], []),
    ("load_centrifuge", "Place a sample tube into the centrifuge rotor.", ["?t: tube", "?c: centrifuge"], ["holding(?t)"], ["loaded(?t, ?c)", "handempty()"], ["holding(?t)"]),
    ("uncap_tube", "Twist the cap off a sample tube.", ["?t: tube"], ["holding(?t)", "capped(?t)"], [], ["capped(?t)"]),
    ("cap_tube", "Screw the cap back on a sample tube.", ["?t: tube"], ["holding(?t)", "not capped(?t)"], ["capped(?t)"], []),
    ("shake_flask", "Swirl a flask to mix the solution.", ["?f: flask"], ["holding(?f)"], ["mixed(?f)"], []),
    ("weigh_object", "Place the held object on the scale and read its weight.", [G], ["holding(?o)"], ["weighed(?o)"], []),
    ("measure_with_probe", "Touch the part with the measuring probe to record its dimensions.", [G], ["probe_mounted()"], ["measured(?o)"], []),
    ("take_photo", "Capture an image of the scene with the overhead camera.", [], [], ["photo_taken()"], []),
    ("localize_object", "Estimate the 6D pose of an object with the depth camera.", [G], [], ["localized(?o)"], []),
    ("read_qr_code", "Read the QR code printed on a carton with the wrist camera.", [G], [], ["qr_read(?o)"], []),
    ("calibrate_camera", "Run hand-eye calibration with a checkerboard target.", [], ["handempty()"], ["calibrated()"], []),
    ("detect_anomaly", "Compare a part image against the golden sample to detect anomalies.", [G], ["photo_taken()"], ["checked(?o)"], []),
    ("fold_towel", "Fold a towel in half twice on the table.", ["?t: cloth"], ["handempty()"], ["folded(?t)"], []),
    ("hang_cloth", "Hang a cloth over a rail.", ["?t: cloth"], ["holding(?t)"], ["hung(?t)"], ["holding(?t)"]),
    ("open_bag", "Hold a plastic bag open for packing.", ["?b: bag"], ["handempty()"], ["bag_open(?b)"], []),
    ("seal_bag", "Seal a bag with the heat sealer.", ["?b: bag"], ["bag_open(?b)"], ["sealed(?b)"], ["bag_open(?b)"]),
    ("tape_carton", "Run the tape dispenser along the top seam of a carton.", ["?c: carton"], ["folded_flaps(?c)"], ["taped(?c)"], []),
    ("fold_carton_flaps", "Fold the four top flaps of a carton closed.", ["?c: carton"], ["handempty()"], ["folded_flaps(?c)"], []),
    ("erect_carton", "Unfold a flat carton blank into a box shape.", ["?c: carton"], ["handempty()"], ["erected(?c)"], []),
    ("apply_label", "Stick a shipping label on a carton.", ["?c: carton"], ["handempty()"], ["labelled(?c)"], []),
    ("open_door", "Push down a door handle and pull the room door open.", ["?d: door"], ["handempty()"], ["door_open(?d)"], []),
    ("press_elevator_button", "Press the call button of the elevator.", ["?b: elevator"], ["handempty()"], ["called(?b)"], []),
    ("water_plant", "Tilt the held watering can over a plant pot.", ["?p: plant"], ["holding_can()"], ["watered(?p)"], []),
    ("load_dishwasher", "Place the held dish into the dishwasher rack.", ["?d: dish"], ["holding(?d)"], ["in_dishwasher(?d)", "handempty()"], ["holding(?d)"]),
    ("unload_dishwasher", "Take a clean dish out of the dishwasher.", ["?d: dish"], ["in_dishwasher(?d)", "handempty()"], ["holding(?d)"], ["in_dishwasher(?d)", "handempty()"]),
    ("stir_pot", "Stir a cooking pot with the held spoon.", ["?p: pot"], ["holding_spoon()"], ["stirred(?p)"], []),
    ("flip_pancake", "Flip food in a pan with a spatula.", ["?p: pan"], ["holding_spatula()"], ["flipped(?p)"], []),
    ("slice_vegetable", "Cut a vegetable into slices with the knife tool.", ["?v: vegetable"], ["knife_mounted()"], ["sliced(?v)"], []),
    ("rotate_object", "Rotate the held object by 90 degrees about the gripper axis.", [G], ["holding(?o)"], ["rotated(?o)"], []),
    ("regrasp_object", "Put the object down and grasp it again with a better grip.", [G], ["holding(?o)"], ["regrasped(?o)"], []),
    ("push_object", "Push an object across the table with the closed gripper without lifting it.", [G], ["handempty()"], ["pushed(?o)"], []),
    ("slide_to_edge", "Slide a thin object to the table edge so it can be grasped.", [G], ["handempty()"], ["at_edge(?o)"], []),
    ("throw_object", "Throw the held object into a target zone.", [G], ["holding(?o)"], ["thrown(?o)", "handempty()"], ["holding(?o)"]),
    ("hand_tool_to_worker", "Pass a tool from the rack to the worker at the assembly station.", ["?t: tool"], ["holding(?t)"], ["worker_has(?t)", "handempty()"], ["holding(?t)"]),
    ("follow_person", "Follow a person with the mobile base.", [], [], ["following()"], []),
    ("move_to_station", "Drive the mobile base to another work station.", ["?s: station"], [], ["at_station(?s)"], []),
    ("dock_charger", "Drive the mobile base onto the charging dock.", [], [], ["charging()"], []),
    ("emergency_stop", "Stop all motion immediately and engage the brakes.", [], [], ["stopped()"], []),
    ("enable_freedrive", "Switch the arm to hand-guiding mode so a person can move it.", [], [], ["freedrive()"], []),
    ("record_waypoint", "Store the current tool pose as a teach-in waypoint.", [], ["freedrive()"], ["waypoint_saved()"], []),
    ("open_gripper", "Open the gripper fingers fully.", [], [], ["fingers_open()"], []),
    ("close_gripper", "Close the gripper fingers.", [], [], [], ["fingers_open()"]),
    ("move_to_pregrasp", "Move above an object to a pre-grasp pose without grasping it.", [G], [], ["above(?o)"], []),
    ("retract_arm", "Retract the arm upward away from the work surface.", [], [], ["retracted()"], []),
]
assert len(extra) == 88, len(extra)
for n, d, p, pre, add, dele in extra:
    base["skills"].append({"name": n, "description": d, "params": p, "pre": pre, "add": add, "del": dele, "tags": ["other_cell"]})
names = [s["name"] for s in base["skills"]]
assert len(names) == len(set(names))
(ROOT / "data/skills_large.yaml").write_text(
    "# Generated by scripts/make_large_library.py: 32 tabletop skills + 88 skills from other cells.\n"
    + yaml.safe_dump(base, sort_keys=False, width=200))
print(len(names), "skills")
