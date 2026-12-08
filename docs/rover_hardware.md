# Rover hardware integration

The console uses a browser camera and a discrete rover simulator. Physical
movement and cutting have no implementation. The simulation E-stop is a software
latch used for demonstration.

## Camera and edge computer

Choose a camera with suitable exposure, field of view, frame rate, and mounting
rigidity. Verify capture latency and dropped frames on the chosen edge computer.
The console requests resolution and FPS through browser MediaDevices and shows
the actual frame size. A future native camera adapter should provide open,
configure, capture, disconnect, error, and reconnect operations, and attach a
monotonic capture timestamp to every frame. After a camera failure, keep
autonomous motion inhibited until the camera is healthy and an operator rearms.

Calibrate intrinsic parameters, camera height and pose, and the projection from
image space to ground coordinates. Measure offsets and delay from camera to
vehicle and tool. Survey the camera footprint before computing physical area
covered. Add odometry or GPS with timestamps, coordinate frame, and validity.

## Controller and telemetry

Implement the `RoverController` protocol in `rover/control.py` after selecting
the controller. Supply its documented transport, endpoint, command encoding,
units, acknowledgments, heartbeat interval, timeout, and telemetry schema. The
configuration notes in the console record these choices. They do not open a
transport. Telemetry should expose connection freshness, battery validity,
motion state, and emergency-stop state.

Boot stopped and require explicit arming. Put command expiry and stop behavior
on the controller, where they still run if the host loses power or the transport
drops. Use an independent physical E-stop and test it with the rover immobilized.
Require a deliberate reset after a stop fault. Manual override must cancel an
autonomous command. Use controller-side velocity limits and battery safeguards.
Measure stopping distance at the eventual operating speeds, payload, and surface.

## Weeding decisions

The operations pipeline loads onion foliage masks and dilates them into
image-space protection zones. The displayed 16-pixel margin is for inspection.
A future `WeedDetector` supplies positive weed identifications. A separate
target validator must check classification confidence, ground-plane location,
crop clearance, camera-to-tool alignment, valid positioning and controller
health. Keep release of movement and tool commands behind independent safety
checks. An unclassified region is unknown.

Collect and independently annotate ground-level rover footage with crop and
weed instances, growth stages, lighting, motion blur, occlusions and negative
scenes. Split by field and recording run. Validate missed crop rate, weed
precision, crop clearance, stopping behavior and failure recovery on held-out
fields before any tool is enabled. Start with an inert tool and supervised
trials before evaluating a powered mechanism.
