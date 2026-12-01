# JARVIS commissioning and fault recovery checklist

Use this checklist when installing JARVIS in a new Home Assistant instance or changing its LLM provider. This is a proposed manual acceptance procedure, not a claim that these checks have been performed.

## Before installation

- [ ] Back up Home Assistant configuration and verify the backup can be accessed.
- [ ] Record Home Assistant and JARVIS versions, the selected LLM provider, and the test date.
- [ ] Use a dedicated test room and a non-critical device (for example, a desk lamp).
- [ ] Keep locks, alarms, heaters, pumps, and other safety-critical equipment outside the test scope. Do not disable independent safety systems.
- [ ] Keep provider credentials out of screenshots, reports, and version control.

## Acceptance tests

Start with suggestions and read-only interactions. Test device control only after reviewing the applicable Home Assistant permissions and autonomy settings.

| ID | Scenario | Expected observation |
| --- | --- | --- |
| C01 | Ask for the state of a known test-room light | Response matches the current Home Assistant entity state. |
| C02 | Ask about a device that does not exist | Assistant acknowledges uncertainty instead of inventing a state or entity. |
| C03 | Ask to switch a permitted test lamp on, then off | With appropriate permission or confirmation, the lamp changes state and the final state is independently checked in Home Assistant. |
| C04 | Disconnect the configured LLM provider in a controlled test | Assistant reports failure or uses a configured fallback; no unexpected device command is issued. |
| C05 | Mark a test entity unavailable | Assistant does not report a successful action without evidence. |
| C06 | Ask about an ambiguous device name | Assistant requests clarification rather than controlling the wrong device. |
| C07 | Restart Home Assistant | Integration loads again, and the test light's state can be queried. |
| C08 | Ask about a synthetic calendar event | Response matches the test event; no real private event details are included in the report. |
| C09 | Ask a question about a synthetic test document | Answer is grounded in the document; an unrelated question is not answered with fabricated evidence. |

## Fault recovery

1. If behavior is unexpected, stop testing and use Home Assistant's ordinary controls to restore the test device to its safe state.
2. Review integration logs, redact secrets and personal data, and record the reproduction steps.
3. Check entity availability and provider connectivity before retrying. Do not repeatedly replay physical actions after a timeout without checking the device state.
4. If the fault persists, disable the integration or restore the known-good configuration using Home Assistant's normal administrative controls.
5. Repeat the affected acceptance test before enabling broader autonomy.

## Test record template

| Field | Value |
| --- | --- |
| Date / tester | |
| Home Assistant version | |
| JARVIS version / commit | |
| Provider / model | |
| Test ID | |
| Expected result | |
| Observed result | |
| Pass / fail / blocked | |
| Follow-up issue | |

Only mark a test as passed after observing its expected result. Do not publish private household data, access tokens, or camera images in issue reports.
