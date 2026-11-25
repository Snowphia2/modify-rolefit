"""Event/Playbook Spec 构建测试"""

from dataclasses import dataclass
import pytest

from mmarl.framework.core.env.plugins.core.events import EventSpec, EVENT_REGISTRY
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec, PLAYBOOK_REGISTRY
from mmarl.framework.core.env.plugins.core.events.base_event import BaseEvent, BaseEventParams
from mmarl.framework.core.env.plugins.core.playbooks.base_playbook import BasePlaybook, BasePlaybookParams


@dataclass
class DummyEventParams(BaseEventParams):
    value: int = 1


class DummyEvent(BaseEvent):
    def on_reset(self, env, ctx):
        return None

    def before_step(self, env, actions, ctx):
        return None

    def after_step(self, env, transition, ctx):
        return None


@dataclass
class DummyPlaybookParams(BasePlaybookParams):
    pass


class DummyPlaybook(BasePlaybook):
    def get_events(self):
        return []


def test_event_spec_build_with_params():
    EVENT_REGISTRY["dummy_event"] = DummyEvent

    spec = EventSpec(name="e", impl_id="dummy_event", params=DummyEventParams(value=7))
    event = spec.build()

    assert isinstance(event, DummyEvent)
    assert isinstance(event.params, DummyEventParams)
    assert event.params.value == 7

    EVENT_REGISTRY.pop("dummy_event")


def test_event_spec_unknown_raises():
    with pytest.raises(ValueError):
        EventSpec(name="e", impl_id="not_found").build()


def test_playbook_spec_build():
    PLAYBOOK_REGISTRY["dummy_playbook"] = DummyPlaybook

    spec = PlaybookSpec(name="pb", impl_id="dummy_playbook", params=DummyPlaybookParams())
    playbook = spec.build()

    assert isinstance(playbook, DummyPlaybook)
    assert playbook.name == "pb"

    PLAYBOOK_REGISTRY.pop("dummy_playbook")


def test_playbook_spec_unknown_raises():
    with pytest.raises(ValueError):
        PlaybookSpec(name="pb", impl_id="not_found").build()
