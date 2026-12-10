import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

from chaos_to_model.config import ClusterConfig
from chaos_to_model.core.digest import Digest, digest_of
from chaos_to_model.core.lineage import Lineage, SourceRef
from chaos_to_model.core.visual_dedup import visual_document_links
from chaos_to_model.minhash import EMPTY, DisjointSet, bands_for, candidate_pairs, containment, similarity
from chaos_to_model.pipeline.stage import ExecutorSpec, HeadUpdate, Output, StageContext, Unit
from chaos_to_model.stages.common import step
from chaos_to_model.store.rows import DuplicateRow, WorkRow, make_object

CORPUS = "corpus"
_AGREEING = 8

type Reason = Literal["exact", "near", "isbn", "visual_exact", "visual_near"]


@dataclass(frozen=True, slots=True)
class Link:
    doc_a: str
    doc_b: str
    reason: Reason
    similarity: float


def split_of(work_id: str, seed: int, splits: Sequence[tuple[str, float]]) -> str:
    digest = hashlib.sha256(f"{seed}:{work_id}".encode()).digest()
    point = int.from_bytes(digest[:8], "big") / 2**64
    cumulative = 0.0
    for name, share in splits:
        cumulative += share
        if point < cumulative:
            return name
    return splits[-1][0]


def cluster_documents(  # noqa: PLR0913
    sketches: Mapping[str, Sequence[int]],
    text_digests: Mapping[str, str],
    isbns: Mapping[str, Sequence[str]],
    threshold: float,
    shingles: Mapping[str, int],
    *,
    visual_assets: Mapping[str, Sequence[tuple[str, str]]] | None = None,
    boilerplate_works: int = 3,
) -> tuple[DisjointSet, list[Link]]:
    lengths = {len(signature) for signature in sketches.values()}
    if len(lengths) > 1:
        raise ValueError(f"signatures have different numbers of permutations: {sorted(lengths)}")
    linker = _Linker(sketches)
    texts = {
        doc: signature for doc, signature in sketches.items() if any(value != EMPTY for value in signature)
    }
    for first, other in _sharing(texts, lambda doc: [text_digests[doc]]):
        linker.link(first, other, "exact", 1.0)
    if texts:
        bands, rows = bands_for(threshold, lengths.pop())
        for a, b in candidate_pairs(texts, bands, rows):
            if (estimate := similarity(texts[a], texts[b])) >= threshold:
                linker.link(a, b, "near", estimate)
    for first, other in _sharing(sketches, lambda doc: isbns.get(doc, ())):
        estimate = similarity(sketches[first], sketches[other])
        agreeing = estimate * len(sketches[first])
        within = containment(estimate, shingles[first], shingles[other]) if agreeing >= _AGREEING else 0.0
        if estimate >= threshold / 2 or within >= threshold or first not in texts or other not in texts:
            linker.link(first, other, "isbn", estimate)
    if visual_assets:
        scoped = {doc: visual_assets.get(doc, ()) for doc in sketches}
        preliminary = {doc: linker.groups.find(doc) for doc in sketches}
        for doc_a, doc_b, reason, sim in visual_document_links(
            scoped, boilerplate_works=boilerplate_works, work_of=preliminary
        ):
            linker.link(doc_a, doc_b, reason, sim)
    return linker.groups, linker.links


def near_members(documents: Iterable[str], links: Iterable[Link]) -> dict[str, int]:
    near = DisjointSet(documents)
    for link in links:
        if link.reason != "isbn":
            near.union(link.doc_a, link.doc_b)
    return {doc: len(group) for group in near.groups() for doc in group}


class _Linker:
    def __init__(self, documents: Iterable[str]) -> None:
        self.groups = DisjointSet(documents)
        self.links: list[Link] = []

    def link(self, a: str, b: str, reason: Reason, score: float) -> None:
        if self.groups.find(a) != self.groups.find(b):
            self.groups.union(a, b)
            self.links.append(Link(a, b, reason, round(score, 6)))


def _sharing(documents: Iterable[str], keys: Callable[[str], Iterable[str]]) -> Iterator[tuple[str, str]]:
    holders: defaultdict[str, list[str]] = defaultdict(list)
    for doc in sorted(documents):
        for key in keys(doc):
            holders[key].append(doc)
    for _, (first, *rest) in sorted(holders.items()):
        for other in rest:
            yield first, other


_SKETCHES = (
    "select s.doc_sha256, c.producer, s.signature, c.text_sha256, s.shingles from current_sketches s "
    "join current_compositions c using (doc_sha256) order by s.doc_sha256"
)
_VISUAL_ASSETS = (
    "select doc_sha256, asset_sha256, phash64 from current_assets where role <> 'page' order by doc_sha256"
)


class ClusterStage:
    name: ClassVar[str] = "cluster"
    version: ClassVar[int] = 5
    fingerprint_keys: ClassVar[tuple[str, ...]] = ()
    owns: ClassVar[tuple[str, ...]] = ("works",)

    def __init__(self, config: ClusterConfig) -> None:
        self.config = config
        self.executor = ExecutorSpec()

    def pending(self, ctx: StageContext) -> Iterator[Unit]:
        connection = ctx.sql()

        def heads(query: str) -> list[str]:
            return [f"{doc}:{producer}" for doc, producer in connection.execute(query).fetchall()]

        sketches = heads("select doc_sha256, producer from current_sketches order by 1")
        if not sketches:
            return
        catalogs = heads("select doc_sha256, producer from current_catalog order by 1")
        assets = heads("select distinct doc_sha256, producer from current_assets order by 1")
        yield Unit(
            key=CORPUS,
            inputs={
                "sketches": digest_of(sketches),
                "catalogs": digest_of(catalogs),
                "assets": digest_of(assets),
            },
        )

    def run(self, unit: Unit, key: Digest, ctx: StageContext) -> Output:
        del unit
        connection = ctx.sql()
        rows = connection.execute(_SKETCHES).fetchall()
        sketches = {doc: tuple(signature) for doc, _, signature, _, _ in rows}
        compositions = {doc: composition for doc, composition, _, _, _ in rows}
        digests = {doc: text_sha256 for doc, _, _, text_sha256, _ in rows}
        shingles = {doc: count for doc, _, _, _, count in rows}
        isbns = dict(connection.execute("select doc_sha256, isbns from current_catalog").fetchall())
        visual: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
        for doc, asset_sha256, phash64 in connection.execute(_VISUAL_ASSETS).fetchall():
            visual[str(doc)].append((str(asset_sha256), str(phash64)))
        documents = connection.execute("select doc_sha256, lineage from current_documents").fetchall()
        lineages = {doc: Lineage.model_validate(lineage) for doc, lineage in documents}
        groups, links = cluster_documents(
            sketches, digests, isbns, self.config.near_threshold, shingles, visual_assets=visual
        )
        near = near_members(sketches, links)
        cluster_step = step(ctx, self, tool="chaos-to-model")
        works = [
            make_object(
                WorkRow,
                producer=key,
                lineage=lineages[doc].extend(cluster_step),
                doc_sha256=doc,
                work_id=members[0],
                members=len(members),
                split=split_of(members[0], self.config.split_seed, self.config.ordered_splits),
                near_members=near[doc],
                composition=compositions[doc],
            )
            for members in groups.groups()
            for doc in members
        ]
        duplicates = [
            make_object(
                DuplicateRow,
                producer=key,
                lineage=Lineage(
                    sources=(SourceRef(doc_sha256=link.doc_a), SourceRef(doc_sha256=link.doc_b)),
                    steps=(cluster_step,),
                ),
                doc_a=link.doc_a,
                doc_b=link.doc_b,
                reason=link.reason,
                similarity=link.similarity,
            )
            for link in links
        ]
        return Output(
            rows={"works": works, "duplicates": duplicates},
            heads=[HeadUpdate(entity="works", key=CORPUS, producer=key)],
            label=CORPUS,
        )
