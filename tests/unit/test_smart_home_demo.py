"""Exercise actual JARVIS control-device code using a virtual light."""
import json
import pytest

@pytest.fixture
def agent(load, monkeypatch):
    module = load("agent")
    async def no_sleep(_):
        return None
    monkeypatch.setattr(module, "_VERIFY_SLEEP", no_sleep)
    return module

async def test_demo_light_round_trip(agent, fake_hass):
    entity = "light.jarvis_demo_lamp"
    fake_hass.states.set(entity, "off")
    async def switch(domain, service, data=None, **kwargs):
        assert domain == "light"
        assert data["entity_id"] == entity
        assert service in ("turn_on", "turn_off")
        fake_hass.service_calls.append((domain, service, dict(data)))
        fake_hass.states.set(entity, "on" if service == "turn_on" else "off")
    fake_hass.services.async_call = switch
    for action, before, after in (("turn_on","off","on"),("turn_off","on","off")):
        result = json.loads(await agent._exec_control_device(fake_hass, {"entity_id":entity,"action":action}))
        await fake_hass.drain()
        assert result["success"] is True
        assert result["previous_state"] == before
        assert fake_hass.states.get(entity).state == after
    assert [c[1] for c in fake_hass.service_calls] == ["turn_on","turn_off"]

async def test_demo_missing_light_never_calls_service(agent, fake_hass):
    result = await agent._exec_control_device(fake_hass, {"entity_id":"light.jarvis_demo_lamp","action":"turn_on"})
    assert "not found" in result
    assert fake_hass.service_calls == []
