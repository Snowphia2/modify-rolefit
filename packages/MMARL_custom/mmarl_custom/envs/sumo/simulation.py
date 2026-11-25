"""为SUMO单秒步进提供只读订阅，避免诊断模块替换私有方法。"""

from collections.abc import Callable
from sumo_rl import SumoEnvironment


class ObservableSumoEnvironment(SumoEnvironment):
    def __init__(self, **kwargs):
        self._substep_listeners: list[Callable[[], None]] = []
        super().__init__(**kwargs)

    def subscribe_substeps(self, callback: Callable[[], None]) -> None:
        self._substep_listeners.append(callback)

    def unsubscribe_substeps(self, callback: Callable[[], None]) -> None:
        self._substep_listeners.remove(callback)

    def _sumo_step(self) -> None:
        super()._sumo_step()
        for callback in tuple(self._substep_listeners):
            callback()
