"""Optional recording views. Removing a recording does not remove assistant context."""

from .state.base import StateStore
from .state.records import RecordedTurn, Recording


class Recorder:
    def __init__(self, store: StateStore):
        self.store = store

    def create(self, assistant_id: str, title: str) -> Recording:
        return self.store.create_recording(assistant_id, title)

    def recordings(self, assistant_id: str) -> list[Recording]:
        return self.store.recordings(assistant_id)

    def turns(self, assistant_id: str, recording_id: str) -> list[RecordedTurn]:
        return self.store.recorded_turns(assistant_id, recording_id)

    def delete(self, assistant_id: str, recording_id: str) -> bool:
        return self.store.delete_recording(assistant_id, recording_id)
