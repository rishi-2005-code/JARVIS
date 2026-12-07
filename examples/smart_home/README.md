# Reproducible smart-home demo

Run this on a disposable Home Assistant instance, not an active household installation. Install JARVIS per the repository README and configure a supported LLM. Copy `jarvis_demo.yaml` to `/config/packages/jarvis_demo.yaml` and enable packages under the existing `homeassistant:` block with `packages: !include_dir_named packages`. Do not duplicate an existing homeassistant block. Check configuration and restart.

The package creates a template lamp backed by an input boolean and a virtual occupancy sensor. It does not control real hardware. In Settings > Devices & services, check the generated entity IDs; if a name collision changes the IDs, use the displayed IDs. Expose only the demo lamp to Assist and keep autonomous actions disabled. In Developer Tools confirm the lamp is off, then ask JARVIS via its conversation agent: "Turn on JARVIS Demo Lamp." Verify the light state becomes on, then ask it to turn the lamp off. Toggle the virtual occupancy helper manually to show the occupancy sensor. Use the reset script to restore the demo. Review JARVIS's event log and capture the observed states in your demo recording.

For physical demonstration, first test the virtual case, then explicitly expose a single ordinary smart lamp that you own. Do not expose security devices or appliances. Keep manual control available and record before/after states; a voice acknowledgement alone is not proof of successful actuation.

The regression test runs the actual JARVIS control-device path against fake Home Assistant services. It verifies both transitions and that a missing entity does not actuate anything. It is not evidence of a physical hardware run.

```sh
python -m pytest tests/unit/test_smart_home_demo.py -q
```
