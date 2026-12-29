# Rover integration checklist

The first demonstration is supervised manual driving with live video, real telemetry and the extraction tool disconnected. Keep simulation as the default. Complete each acceptance check before progressing. These are proposed engineering requirements. Hardware ratings, operating limits and field acceptance thresholds require the actual rover specifications and measurements.

## 1. Record the hardware interface before writing the driver

- [ ] Identify chassis model, steering type, wheel diameter, track width, payload and braking method. Define what left and right mean on this chassis. The simulator moves sideways.
- [ ] Obtain the motor controller model, firmware, driver ratings, motor voltage and peak current, encoder type and counts per wheel revolution. If the rover has a built-in controller, obtain its SDK or protocol and supported stop functions.
- [ ] Record battery chemistry, voltage range, BMS limits, motor and computer power requirements. Have the hardware team verify power distribution, protection, isolation and emergency stopping under load.
- [ ] Choose where Python runs. Record computer, OS, camera interface and controller link. For serial record port and baud rate, for CAN record IDs and bitrate, for network record endpoint and access controls. Document message layout, units, acknowledgments, heartbeat, expiry and fault codes.
- [ ] Specify tool type, travel, working width, safe position, feedback, cycle time and number of independently controlled zones before starting phase 5.

**Acceptance** — A wiring diagram, component specifications and example command and telemetry messages are available. Every motion command has a defined stop and failure response.

## 2. Establish safe controller behavior before driving

- [ ] Implement disarmed boot, explicit arm, normal stop, latched fault, physical emergency stop independent of Python, and deliberate reset followed by separate arming. Reset and reconnection must leave outputs inactive.
- [ ] Enforce command expiry on the rover controller even if Python freezes. Reject invalid, stale and replayed commands. Enforce measured speed, acceleration and battery limits. Select timeout from the allowed stopping distance and measured response, including braking.
- [ ] Return timestamped controller state, last accepted command ID, armed state, mode, emergency state, fault reason, battery reading with validity and measured wheel speeds where available. Report unavailable data as unknown.
- [ ] With the chassis secured and tool disconnected, test boot, emergency stop, host shutdown, cable loss, stale commands, controller reboot and simulated battery faults. Log stop times and verify no automatic restart.

**Acceptance** — The hardware team verifies each fault response independently of the web console. For emergency reset design see [machinery safety principles, Annex I §1.2.4.3](https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:32006L0042).

## 3. Connect the operations console

- [ ] In `rover/control.py`, reconcile `RoverController` with the simulator. The API uses `command/status` while the protocol defines `move/stop/set_mode/emergency_stop/telemetry`. Add lifecycle, arm, reset and fault handling. Implement the selected transport in a separate adapter.
- [ ] In `rover/api.py`, inject the selected backend. Route status, commands and event logging through it. Reject simulator fault injection, artificial route steps and unsupported modes on hardware. A failed connection must show offline and inhibit motion.
- [ ] Map normalized speed to bounded physical units. Confirm steering sign, wheel polarity and feedback direction. Keep stop handling independent of image processing and database writes.
- [ ] In `rover/web/operations.js` and `operations.html`, replace click-to-move on hardware with hold-to-drive and expiring commands. Stop on release, lost focus or operator disconnect. Show hardware identity, arm state, telemetry age, actual speed, battery and fault reason. Allow one controlling operator.
- [ ] Keep loopback access for local operation. If remote operation is needed, add authenticated, protected access and operator ownership before exposing controls.
- [ ] Add fake-controller tests for missing acknowledgments, delayed packets, malformed telemetry, lost connection, duplicate commands, stop priority and simulation isolation. Retain the existing simulator tests.

**Acceptance** — Verify direction with wheels raised, then drive in a controlled clear area at low speed. Log requested versus measured speed and stopping distance under expected load and terrain. Reject operation outside the tested envelope.

## 4. Add live rover vision

- [ ] Mount the camera rigidly. For a browser on the rover computer, test existing capture. A remote browser captures its own camera. For onboard capture independent of the browser, add a camera service on the rover and stream previews to the console.
- [ ] Timestamp frames at capture using a monotonic clock. Measure capture-to-decision latency, frame drops and inference speed on the deployment computer. Reject stale, frozen or invalid frames. Require rearming after vision loss in autonomous mode.
- [ ] Separate trusted live capture from uploads, recordings and samples. Currently only synthetic frames update `sim.camera_at`. Never use this flag as hardware readiness.
- [ ] Log a supervised drive with synchronized frames, controller feedback, model version and faults. Confirm inference load does not delay stop handling.

**Acceptance** — The operator can drive manually, watch the rover camera, stop and review the recorded run. This completes the first prototype milestone.

## 5. Validate targeting with the tool disabled

- [ ] Calibrate lens distortion, camera pose, ground projection, camera-to-tool offset and actual tool footprints. Measure position errors across the image and expected terrain. Use timestamped odometry for motion compensation.
- [ ] In `rover/vision.py`, distinguish crop-only models from the soil/onion/weed U-Net. Pass aligned probability maps and validity flags into `ai_validation/weed_targeting.py`. Keep unknown, unfamiliar, crop-only and failed predictions on hold. Never infer weeds from empty crop space.
- [ ] Match the four default image zones to the real mechanism. Replace pixel margins with physical clearance accounting for tool size, localization error and motion delay. Reject targets outside reach or too close to crops.
- [ ] Adapt `ai_validation/extraction_controller.py` for measured travel and actuator latency. Its 0.5 mm/pixel, 200 mm/s and 300 mm offset are simulation assumptions. Cancel pending targets on stop, reversal, stale positioning, override or fault. Prevent repeat treatment.
- [ ] Label rover footage and hold out entire fields and runs. Agree on limits for missed crops, weed precision, placement error, minimum clearance and false activations before testing. Compare predicted contact points with inert marker locations.

**Acceptance** — Recorded results meet the agreed limits. Fault tests produce no unintended tool requests. Keep the existing hold decision until a separate authorization layer is validated.

## 6. Qualify autonomy and powered extraction separately

- [ ] Implement row tracking, speed control, operating boundaries, obstacle and person protection, row-end stop and manual takeover. Select sensors according to field conditions and risk assessment. The current autonomous step only requests forward movement.
- [ ] Test a single supervised row with the tool disconnected. Verify stopping before boundaries and obstacles, on lost guidance and on manual takeover. Defer automatic turns until separately tested.
- [ ] Add an independently enabled tool controller with guarding, safe-state feedback, travel limits, jam and timeout handling. Recheck target validity, clearance and rover state at actuation. Test with an inert mechanism first.
- [ ] Obtain hardware safety review before powered trials. Record actual contact position, crop damage, weed removal, stop distances and recovery for each supervised trial.

**Acceptance** — Both subsystems pass separate tests and combined fault tests before field release. A successful software test run alone cannot establish hardware readiness.
