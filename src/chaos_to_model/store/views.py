import unicodedata
from collections.abc import Iterable
from functools import cache
from typing import cast, override

import duckdb
import lance
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pads

from chaos_to_model.core.metadata import (
    BIDI_CONTROLS,
    INVISIBLE,
    LINE_SPACE,
    MIN_YEAR,
    PLACEHOLDER_NAMES,
    PLACEHOLDER_TITLES,
    TITLE_EXTENSIONS,
    TITLE_PREFIXES,
    MetadataField,
)
from chaos_to_model.store.rows import TABLES
from chaos_to_model.store.tables import TableStore, quote

_NESTED_REFERENCE = "FieldRef.Nested"


class _SqlDataset(pads.Dataset):
    def __init__(self, path: str) -> None:
        self._inner = lance.LanceDataset(path)

    @property
    @override
    def schema(self) -> pa.Schema:
        return self._inner.schema

    @override
    def scanner(
        self,
        columns: list[str] | None = None,
        filter: pc.Expression | None = None,
        batch_size: int = 131072,
        batch_readahead: int = 16,
        fragment_readahead: int = 4,
        fragment_scan_options: pads.FragmentScanOptions | None = None,
        use_threads: bool = True,
        cache_metadata: bool = True,
        memory_pool: pa.MemoryPool | None = None,
    ) -> pads.Scanner:
        del fragment_scan_options, use_threads, cache_metadata, memory_pool
        if filter is None or _NESTED_REFERENCE not in str(filter):
            return cast(
                "pads.Scanner",
                self._inner.scanner(
                    columns=columns,
                    filter=filter,
                    batch_size=batch_size,
                    batch_readahead=batch_readahead,
                    fragment_readahead=fragment_readahead,
                ),
            )
        batches = self._inner.scanner(
            columns=columns,
            batch_size=batch_size,
            batch_readahead=batch_readahead,
            fragment_readahead=fragment_readahead,
        ).to_reader()
        return pads.Scanner.from_batches(batches, filter=filter)


_OF_CURRENT_COMPOSITION = (
    "join t_heads c on c.entity = 'composition' and c.key = t.doc_sha256 and c.producer = t.composition"
)
_OF_CURRENT_PARSES = "where t.parse_id in (select id from current_parses)"


def _current(view: str, table: str, entity: str, key: str = "t.doc_sha256", then: str = "") -> str:
    return (
        f"create temp view {view} as select t.* from t_{table} t "  # noqa: S608
        f"join t_heads h on h.entity = '{entity}' and h.key = {key} and h.producer = t.producer {then}"
    )


_VIEWS = (
    f"""
    {_current("current_documents", "documents", "document")}
    qualify row_number() over (
        partition by t.doc_sha256 order by t.triage.verdict = 'accepted' desc, t.id
    ) = 1
    """,
    _current("current_pages", "pages", "pages"),
    _current("current_screens", "screens", "screen", "t.doc_sha256 || ':' || t.page_no"),
    _current("current_resolutions", "resolutions", "resolution", "t.doc_sha256 || ':' || t.page_no"),
    _current("base_parses", "parses", "parse"),
    """
    create temp view current_parses as
    select * from base_parses
    union all
    select p.* from t_parses p
    where p.id in (select unnest(candidates).parse_id from current_resolutions)
      and p.id not in (select id from base_parses)
    """,
    _current("current_elements", "elements", "elements", "t.parse_id", _OF_CURRENT_PARSES),
    _current("current_assets", "assets", "asset"),
    _current("current_asset_owners", "asset_owners", "asset"),
    _current(
        "current_figures",
        "figures",
        "figure",
        "t.doc_sha256 || ':' || t.parse_id || ':' || t.anchor",
        _OF_CURRENT_PARSES,
    ),
    """
    create temp view current_rights as
    select * replace (
        case when status = 'purchased-copy' then 'unknown' else status end as status,
        coalesce(
            acquisition_method,
            case when status = 'purchased-copy' then 'purchase' when acquisition is not null then 'other' end
        ) as acquisition_method,
        max(destroyed_at) over (partition by doc_sha256) as destroyed_at
    ) from t_rights
    qualify row_number() over (partition by doc_sha256 order by asserted_at desc, created_at desc, id) = 1
    """,
    """
    create temp view page_base as
    select
        pg.doc_sha256,
        pg.page_no,
        coalesce(
            (select f.id from base_parses f
             where f.doc_sha256 = pg.doc_sha256 and f.route = 'standard_force_ocr'
               and pg.page_no between f.page_range.first and f.page_range.last
             order by f.id limit 1),
            (select m.id from base_parses m
             where m.doc_sha256 = pg.doc_sha256 and m.page_range is null
             order by m.id limit 1)
        ) as base_parse_id
    from current_pages pg
    """,
    """
    create temp view page_selection as
    with latest_review as (
        select * from t_reviews
        qualify row_number() over (partition by resolution_id order by decided_at desc, id) = 1
    )
    select
        b.doc_sha256,
        b.page_no,
        coalesce(v.picked_parse_id, r.selected_parse_id, b.base_parse_id) as parse_id,
        coalesce(v.picked_reader, r.selected_reader, 'base') as reader,
        case when v.id is not null then 'review' when r.id is not null then 'resolution' else 'base' end
            as selected_by,
        coalesce(r.needs_review and v.id is null, false) as needs_review
    from page_base b
    left join current_resolutions r on r.doc_sha256 = b.doc_sha256 and r.page_no = b.page_no
    left join latest_review v on v.resolution_id = r.id
    """,
    """
    create temp view ledger_latest as
    select * from t_ledger
    qualify row_number() over (partition by stage, unit_key order by started_at desc, id) = 1
    """,
    """
    create temp view resolved_elements as
    select e.* from current_elements e
    join page_selection s on e.parse_id = s.parse_id and e.page_no = s.page_no and e.doc_sha256 = s.doc_sha256
    union all
    select e.* from current_elements e
    join base_parses p on e.parse_id = p.id and e.doc_sha256 = p.doc_sha256
    where p.route = 'native'
    """,
)

_CURATION_VIEWS = (
    _current("current_compositions", "compositions", "composition"),
    _current("current_blocks", "blocks", "composition"),
    _current("current_sections", "sections", "composition"),
    _current("current_chunks", "chunks", "composition"),
    _current("current_languages", "languages", "language", then=_OF_CURRENT_COMPOSITION),
    _current("current_pii", "pii", "pii", then=_OF_CURRENT_COMPOSITION),
    _current("current_sensitivity", "sensitivity", "pii", then=_OF_CURRENT_COMPOSITION),
    _current("current_quality", "quality", "quality", then=_OF_CURRENT_COMPOSITION),
    _current("current_quality_scores", "quality_scores", "quality_score", then=_OF_CURRENT_COMPOSITION),
    _current("current_sketches", "sketches", "sketch", then=_OF_CURRENT_COMPOSITION),
    _current("current_catalog", "catalog", "catalog", then=_OF_CURRENT_COMPOSITION),
    _current("current_works", "works", "works", "'corpus'", _OF_CURRENT_COMPOSITION),
    _current("current_duplicates", "duplicates", "works", "'corpus'"),
    """
    create temp view document_capture as
    select doc_sha256, path, mtime_ns::bigint as mtime_ns from t_files
    where edition_sha256 is null
    qualify row_number() over (partition by doc_sha256 order by mtime_ns::bigint, path) = 1
    """,
    """
    create temp view document_sensitivity as
    with decided as (
        select * from t_sensitivity_decisions
        qualify row_number() over (partition by doc_sha256 order by decided_at desc, created_at desc, id) = 1
    )
    select
        s.doc_sha256,
        coalesce(d.level, s.level) as level,
        coalesce(d.decided_by, 'pii') as decided_by,
        coalesce(d.note, s.reason) as reason
    from current_sensitivity s
    left join decided d on d.doc_sha256 = s.doc_sha256
    where s.doc_sha256 in (select doc_sha256 from current_documents)
    """,
    """
    create temp view document_languages as
    with per_language as (
        select l.doc_sha256, l.language, sum(length(c.text)) as chars
        from current_languages l join current_chunks c on c.id = l.chunk_id and c.doc_sha256 = l.doc_sha256
        group by 1, 2
    ), ranked as (
        select *,
            chars / sum(chars) over (partition by doc_sha256) as share,
            row_number() over (
                partition by doc_sha256 order by language = 'und', chars desc, language
            ) as rank
        from per_language
    )
    select doc_sha256, language, share from ranked where rank = 1 and language <> 'und'
    """,
    """
    create temp view block_spread as
    select b.norm_sha256, count(distinct coalesce(w.work_id, b.doc_sha256)) as works
    from current_blocks b left join current_works w using (doc_sha256)
    group by 1
    """,
    """
    create temp view rights_hints as
    select doc_sha256, status, signals from (
        select c.doc_sha256, r.status,
            list_filter(c.signals, lambda s: s.kind in ('license', 'public_domain')) as signals
        from current_catalog c join current_rights r using (doc_sha256)
    ) where status = 'unknown' and len(signals) > 0
    """,
    """
    create temp view corpus_chunks as
    select
        c.id as chunk_id,
        c.doc_sha256,
        c.chunk_no,
        c.section_no,
        s.kind as section_kind,
        s.path as section_path,
        c.pages,
        c.text,
        l.language,
        l.confidence as language_confidence,
        q.signals as quality,
        (select count(*) from current_pii p
         where p.doc_sha256 = c.doc_sha256 and p.block_no between c.first_block and c.last_block)
            as pii_findings,
        r.status as rights_status,
        r.license,
        ds.level as sensitivity,
        coalesce(k.opted_out, false) as opted_out,
        w.work_id,
        w.split,
        coalesce(
            (select bool_or(ps.needs_review) from page_selection ps
             where ps.doc_sha256 = c.doc_sha256 and list_contains(c.pages, ps.page_no)),
            false
        ) as needs_review,
        c.lineage
    from current_chunks c
    join current_sections s on s.doc_sha256 = c.doc_sha256 and s.section_no = c.section_no
    left join current_languages l on l.chunk_id = c.id
    left join current_quality q on q.chunk_id = c.id
    left join current_rights r on r.doc_sha256 = c.doc_sha256
    left join document_sensitivity ds on ds.doc_sha256 = c.doc_sha256
    left join current_catalog k on k.doc_sha256 = c.doc_sha256
    left join current_works w on w.doc_sha256 = c.doc_sha256
    """,
)


def _candidates(table: str) -> str:
    return (
        f"create temp view current_{table} as select t.* from t_{table} t "  # noqa: S608
        "join t_heads h on h.entity in ('synthesis', 'questions') "
        "and h.key = t.recipe || ':' || t.context_id "
        "and h.producer = t.producer where t.context_id in (select id from current_contexts)"
    )


_CONTEXTS = (
    "create temp view current_contexts as select t.* from t_contexts t "  # noqa: S608
    "join t_heads h on h.entity = 'contexts' and h.key = t.profile || ':' || t.doc_sha256 "
    f"and h.producer = t.producer {_OF_CURRENT_COMPOSITION} "
    + " ".join(
        f"join t_heads {name} on {name}.entity = '{name}' and {name}.key = t.doc_sha256 "
        f"and {name}.producer = t.annotations.{name}"
        for name in ("language", "pii", "quality")
    )
)
_SYNTHESIS_VIEWS = (_CONTEXTS, _candidates("synthetic_texts"), _candidates("qa_pairs"))

_COUNTS = """
    count(*) as verdicts,
    count(*) filter (where j.verdict.passed and l.supported) as true_pass,
    count(*) filter (where j.verdict.passed and not l.supported) as false_pass,
    count(*) filter (where not j.verdict.passed and l.supported) as false_fail,
    count(*) filter (where not j.verdict.passed and not l.supported) as true_fail,
    count(*) filter (where j.correct.passed and l.correct) as correct_true_pass,
    count(*) filter (where j.correct.passed and not l.correct) as correct_false_pass,
    count(*) filter (where not j.correct.passed and l.correct) as correct_false_fail,
    count(*) filter (where not j.correct.passed and not l.correct) as correct_true_fail,
    count(*) filter (where (p.quotes > 1 or p.images > 1) and len(j.votes) > 1) as ordered,
    count(*) filter (
        where (p.quotes > 1 or p.images > 1) and j.votes[1].passed and not j.votes[2].passed
    ) as first_only,
    count(*) filter (
        where (p.quotes > 1 or p.images > 1) and not j.votes[1].passed and j.votes[2].passed
    ) as second_only
"""


def _agreement(view: str, *columns: str) -> str:
    keys = ", ".join(("j.judge", "j.judge_id", *columns))
    return (
        f"create temp view {view} as select {keys}, {_COUNTS} "  # noqa: S608
        "from current_judgments j join pair_facts p using (pair_id) "
        f"left join current_labels l on l.pair_id = j.pair_id group by {keys}"
    )


_JUDGING_VIEWS = (
    _current("current_judgments", "judgments", "judgment", "t.pair_id"),
    """
    create temp view current_labels as
    select * from t_labels
    qualify row_number() over (partition by pair_id order by labelled_at desc, created_at desc, id) = 1
    """,
    """
    create temp view pair_facts as
    select
        p.id as pair_id,
        any_value(p.language) as language,
        any_value(p.generator_model) as generator_model,
        any_value(len(p.evidence) + coalesce(len(p.partner_evidence), 0)) as quotes,
        any_value(
            len(list_distinct(list_concat(coalesce(c1.asset_ids, []), coalesce(c2.asset_ids, []))))
        ) as images
    from t_qa_pairs p
    left join (select id, any_value(asset_ids) as asset_ids from t_contexts group by id) c1
        on c1.id = p.context_id
    left join (select id, any_value(asset_ids) as asset_ids from t_contexts group by id) c2
        on c2.id = p.partner_context_id
    group by p.id
    """,
    _agreement("judge_agreement"),
    _agreement("judge_agreement_by_language", "p.language"),
    _agreement("judge_agreement_by_generator", "p.generator_model"),
    """
    create temp view current_vettings as
    select t.* from t_vettings t
    join t_heads h on h.entity = 'vetting' and h.key = t."check".name || ':' || t.candidate_id
        and h.producer = t.producer
    """,
    _current("current_quality_labels", "quality_labels", "quality_label", "t.chunk_id"),
)

_BMP = 0x10000


def _re2(text: str) -> str:
    return "".join(char if char.isalnum() else f"\\x{{{ord(char):X}}}" for char in text)


def _one_of(chars: Iterable[str]) -> str:
    return "[" + "".join(map(_re2, sorted(chars))) + "]"


def _any_of(words: Iterable[str]) -> str:
    return "(?:" + "|".join(map(_re2, words)) + ")"


def _list(words: Iterable[str]) -> str:
    return "[" + ", ".join(map(quote, sorted(words))) + "]"


_ISO_DATE_PREFIX = r"^([0-9]{4}-[0-9]{2}-[0-9]{2}|[0-9]{4}-[0-9]{2}|[0-9]{4})(?:[^0-9]|$)"


@cache
def _metadata_macros() -> tuple[str, ...]:
    bmp = [chr(code) for code in range(_BMP)]
    controls = [char for char in bmp if unicodedata.category(char) == "Cc" and char not in LINE_SPACE]
    spaces = [char for char in bmp if char.isspace()]
    folds = {
        char: char.casefold()
        for char in bmp
        if not char.isascii() and any(part.isascii() for part in char.casefold())
    }
    cleaned = (
        f"trim(regexp_replace(nfc_normalize(regexp_replace(v, {quote(_one_of(INVISIBLE))}, '', 'g')), "
        f"{quote(_one_of(spaces) + '+')}, ' ', 'g'))"
    )
    for char, folded in folds.items():
        cleaned = f"replace({cleaned}, {quote(char)}, {quote(folded)})"
    return (
        f"""
        create temp macro placeholder_key(v) as
        case when not regexp_matches(v, {quote(_one_of([*controls, *BIDI_CONTROLS]))})
            then nullif(lower({cleaned}), '') end
        """,
        f"""
        create temp macro is_placeholder_title(v) as
        case when v is not null then coalesce(
            list_contains({_list(PLACEHOLDER_TITLES)}, placeholder_key(v))
                or regexp_matches(placeholder_key(v), {quote(_any_of(TITLE_EXTENSIONS) + "$")})
                or regexp_matches(placeholder_key(v) || ' ', {quote("^" + _any_of(TITLE_PREFIXES))}),
            true
        ) end
        """,
        f"""
        create temp macro is_placeholder_name(v) as
        case when v is not null then coalesce(
            list_contains({_list(PLACEHOLDER_NAMES)}, placeholder_key(v))
                or regexp_full_match(placeholder_key(v), '[0-9]+'),
            true
        ) end
        """,
        f"""
        create temp macro iso_date_prefix(v) as
        nullif(regexp_extract(v, {quote(_ISO_DATE_PREFIX)}, 1), '')
        """,
        f"""
        create temp macro embedded_issued(v) as
        case when try_cast(left(iso_date_prefix(v) || '-01-01', 10) as date) >= date '{MIN_YEAR:04d}-01-01'
            then iso_date_prefix(v) end
        """,
    )


_LANGUAGE_TAG = r"[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*"


def _decided(field: MetadataField) -> str:
    about = f"{field} is not null or list_contains(cleared, '{field}')"
    return (
        f"first({field} order by decided_at desc, created_at desc, id) filter (where {about}) as {field}, "
        f"count(*) filter (where {about}) > 0 as {field}_decided"
    )


_EFFECTIVE = ", ".join(
    f"{field}_pick.value as {field}, {field}_pick.source as {field}_source"
    for field in (*MetadataField, "language")
)

_METADATA_VIEWS = (
    """
    create temp view current_descriptions as
    select t.* from t_descriptions t
    join t_heads h on h.entity = 'describe' and h.key = t.doc_sha256 and h.producer = t.producer
    join current_compositions c on c.doc_sha256 = t.doc_sha256 and c.text_sha256 = t.text_sha256
    """,
    f"""
    create temp view document_metadata as
    with decided as (
        select doc_sha256, {", ".join(map(_decided, MetadataField))}
        from t_metadata_decisions group by doc_sha256
    ), embedded as (
        select
            doc_sha256,
            case when coalesce(title_source, 'embedded') = 'embedded' and not is_placeholder_title(title)
                then title end as title,
            case when title_source = 'heading' then title end as heading,
            list_transform(
                list_filter(authors, lambda a: not is_placeholder_name(a)),
                lambda a: struct_pack(name := a, kind := null::varchar, role := 'author')
            ) as creators,
            case when not is_placeholder_name(publisher) then publisher end as publisher,
            embedded_issued(issued) as issued,
            case when regexp_full_match(language, {quote(_LANGUAGE_TAG)}) then language end as language
        from current_catalog
    ), picked as (
        select
            c.doc_sha256,
            case
                when d.title_decided then struct_pack(value := d.title, source := 'human')
                when x.title is not null then struct_pack(value := x.title, source := 'model')
                when e.title is not null then struct_pack(value := e.title, source := 'embedded')
                when e.heading is not null then struct_pack(value := e.heading, source := 'heading')
            end as title_pick,
            case
                when d.creators_decided then struct_pack(
                    value := case when len(d.creators) > 0 then d.creators end, source := 'human'
                )
                when len(x.creators) > 0 then struct_pack(value := x.creators, source := 'model')
                when len(e.creators) > 0 then struct_pack(value := e.creators, source := 'embedded')
            end as creators_pick,
            case
                when d.publisher_decided then struct_pack(value := d.publisher, source := 'human')
                when x.publisher is not null then struct_pack(value := x.publisher, source := 'model')
                when e.publisher is not null then struct_pack(value := e.publisher, source := 'embedded')
            end as publisher_pick,
            case
                when d.issued_decided then struct_pack(value := d.issued, source := 'human')
                when x.issued is not null then struct_pack(value := x.issued, source := 'model')
                when e.issued is not null then struct_pack(value := e.issued, source := 'embedded')
            end as issued_pick,
            case
                when e.language is not null then struct_pack(value := e.language, source := 'embedded')
                when l.language is not null then struct_pack(value := l.language, source := 'detected')
            end as language_pick,
            x.model as described_by
        from current_compositions c
        join current_documents doc on doc.doc_sha256 = c.doc_sha256 and doc.triage.verdict = 'accepted'
        left join decided d on d.doc_sha256 = c.doc_sha256
        left join current_descriptions x on x.doc_sha256 = c.doc_sha256
        left join embedded e on e.doc_sha256 = c.doc_sha256
        left join document_languages l on l.doc_sha256 = c.doc_sha256
    )
    select doc_sha256, {_EFFECTIVE}, described_by from picked
    """,  # noqa: S608
)


def connect(store: TableStore) -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect()
    for name in TABLES:
        connection.register(f"t_{name}", _SqlDataset(str(store.path(name))))
    views = (*_VIEWS, *_CURATION_VIEWS, *_METADATA_VIEWS, *_SYNTHESIS_VIEWS, *_JUDGING_VIEWS)
    for statement in (*_metadata_macros(), *views):
        connection.execute(statement)
    return connection
