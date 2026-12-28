import threading
import time
from collections import OrderedDict
from concurrent.futures import Future
from typing import Protocol

from chaos_to_model.adapters.generator import ChatReply, ChatRequest, Generator
from chaos_to_model.config import CompletionConfig, CompletionIdentity
from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.core.lineage import Lineage
from chaos_to_model.store.rows import GenerationRow, make_object
from chaos_to_model.store.tables import TableStore, quote

_RECENT = 256


def generation_key(identity: CompletionIdentity, request: ChatRequest) -> Digest:
    payload: dict[str, object] = {
        "generator": identity,
        "messages": [list(message) for message in request.messages],
        "schema": None if request.schema is None else dict(request.schema),
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "seed": request.seed,
    }
    if request.images:
        payload["images"] = [image.sha256 for image in request.images]
    return digest_of(payload)


class Named(Protocol):
    @property
    def identity(self) -> CompletionIdentity: ...

    @property
    def label(self) -> str: ...


class Asks(Protocol):
    @property
    def model(self) -> Named: ...

    def complete(self, key: str, request: ChatRequest, /) -> ChatReply: ...


class ReplyStore(Protocol):
    def memo(self, tables: TableStore, lineage: Lineage) -> "Memo": ...
    def close(self) -> None: ...


class Replies:
    def __init__(self, model: CompletionConfig) -> None:
        self.model = model
        self._client: Generator | None = None
        self._lock = threading.Lock()
        self._inflight: dict[str, Future[ChatReply]] = {}
        self._recent: OrderedDict[str, ChatReply] = OrderedDict()

    def memo(self, tables: TableStore, lineage: Lineage) -> "Memo":
        return Memo(self, tables, lineage)

    def complete(self, key: str, request: ChatRequest) -> ChatReply:
        with self._lock:
            if key in self._recent:
                return self._recent[key]
            future = self._inflight.get(key)
            asks = future is None
            if future is None:
                future = self._inflight[key] = Future[ChatReply]()
        if not asks:
            return future.result()
        try:
            reply = self._connected().complete(request)
        except BaseException as error:
            with self._lock:
                del self._inflight[key]
            future.set_exception(error)
            raise
        with self._lock:
            del self._inflight[key]
            self._recent[key] = reply
            while len(self._recent) > _RECENT:
                self._recent.popitem(last=False)
        future.set_result(reply)
        return reply

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def _connected(self) -> Generator:
        with self._lock:
            if self._client is None:
                self._client = Generator(self.model)
            return self._client


class Memo:
    def __init__(self, replies: Asks, tables: TableStore, lineage: Lineage) -> None:
        self._replies = replies
        self._tables = tables
        self._lineage = lineage
        self.made: list[GenerationRow] = []

    def reply(self, request: ChatRequest, prompt_id: str) -> GenerationRow:
        model = self._replies.model
        key = generation_key(model.identity, request)
        made = next((row for row in self.made if row.producer == key), None)
        if made is not None:
            return made
        stored = self._tables.rows("generations", GenerationRow, filter=f"producer = {quote(key)}")
        if stored:
            return min(stored, key=lambda found: (found.created_at, found.id))
        started = time.perf_counter()
        reply = self._replies.complete(key, request)
        row = make_object(
            GenerationRow,
            producer=key,
            lineage=self._lineage,
            model=model.label,
            prompt_id=prompt_id,
            seed=request.seed,
            content=reply.content,
            reasoning=reply.reasoning,
            finish_reason=reply.finish_reason,
            prompt_tokens=reply.prompt_tokens,
            completion_tokens=reply.completion_tokens,
            duration_s=round(time.perf_counter() - started, 3),
        )
        self.made.append(row)
        return row
