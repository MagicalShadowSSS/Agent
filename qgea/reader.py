"""Materialize only the requested operation from the seven prepared evidence channels."""
import json
import re
import sqlite3
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from functools import cached_property, lru_cache
from urllib.parse import unquote

from .assets import DOCUMENT_DIRS
from .protocol import HANDLES, LABELS, NAMES, read

DATE_ROLE = re.compile("birth|born|death|died|date|year|found|release|establish|creat|active start|active end|air date", re.I)
ISO = re.compile(r"^(\d{4})-(\d{1,2})(?:-(?:\d{1,2}|##))?$")


def attribute_text(raw, source):
    key, _, value = raw.partition(": ")
    value = value.partition("^^")[0]
    if value.startswith('"'):
        value = value[1:value.rfind('"')]
    value = value.strip()
    fallback = raw.split("^^")[0].replace('"', "")
    if not DATE_ROLE.search(key):
        return fallback
    match = ISO.fullmatch(value)
    month = None
    if match:
        year, candidate = map(int, match.groups())
        if 1 <= candidate <= 12:
            month = candidate
    else:
        try:
            numeric = Decimal(value)
        except InvalidOperation:
            return fallback
        if not numeric.is_finite() or not 500 <= float(numeric) < 3000:
            return fallback
        year = int(numeric)
        if numeric != year and source:
            months = (numeric - year) * 12
            nearest = round(months)
            if 1 <= nearest <= 12 and abs(months - nearest) < Decimal("0.000002"):
                month = nearest
        elif numeric != year:
            digits = value.partition(".")[2]
            if 1 <= len(digits) <= 4 and digits.isdigit():
                compact = digits.ljust(4, "0")
                if 1 <= int(compact[:2]) <= 12 and 1 <= int(compact[2:]) <= 31:
                    month = int(compact[:2])
    return f"{key} {year}" + (f"-{month}" if month else "")


class Reader:
    def __init__(self, assets, records, triples):
        self.assets = assets
        self.db = sqlite3.connect(records.resolve().as_uri() + "?mode=ro", uri=True)
        self.triples = triples

    @cached_property
    def edges(self):
        anchors = dict(read(self.assets.root / f"{self.assets.dataset}_landmarks.json")["training"])
        sources = {row["source"] for row in self.assets.panel.values()}
        pages = defaultdict(list)
        seen = defaultdict(set)
        with self.triples.open() as stream:
            for line, text in enumerate(stream, 1):
                head, predicate, tail = text.split()[:3]
                if head == tail:
                    continue
                for src, target, direction in ((head, tail, "out"), (tail, head, "in")):
                    if src not in sources or target not in anchors or target in seen[src] or len(pages[src]) == 2:
                        continue
                    seen[src].add(target)
                    title = unquote(anchors[target].rsplit("/", 1)[-1]).replace("_", " ")
                    role = predicate.strip("/").replace("/", " ").replace("_", " ")
                    pages[src].append([line, f"{direction} {role} {title}"])
        return pages

    @cached_property
    def neighbors(self):
        return read(self.assets.root / "neighbor_context" / f"{self.assets.dataset}_inputs.json")

    @cached_property
    def documents(self):
        return [read(self.assets.root / folder / "manifest.json")["rows"] for folder in DOCUMENT_DIRS]

    @lru_cache(maxsize=4096)
    def page(self, uri, source, modality):
        if source and modality == "relation":
            return self.edges[uri]
        raw = self.db.execute("select data from record where uri=?", (uri,)).fetchone()
        if raw is None:
            raise KeyError(uri)
        record = json.loads(raw[0])
        if record["uri"] != uri:
            raise ValueError("Record owner mismatch")
        return [[i, attribute_text(text, source) if modality == "attribute" else text]
                for i, text in enumerate(record[modality][:2])]

    def relations(self, row, op, index):
        case, uri = row["case"], row["rank"][index]
        exact = self.assets.links[case]["groups"].get(op)
        group = self.assets.context[case]["groups"].get(op)
        if not (exact or group):
            return {}
        extra = {}
        if exact and exact["citations"][index]:
            extra["shared_endpoints"] = exact["citations"][index]
        source = self.neighbors["rows"][case]["groups"].get(op)
        if source:
            if index == 0:
                fields = ("predicate", "direction", "endpoint", "source_line", "dictionary_line")
                extra["source_relations"] = [[fact[k] for k in fields] for fact in source["facts"]]
            extra["target_relations"] = self.neighbors["docs"][uri]["references"]
            extra["relative_similarity"] = group["scores"][index]
        return extra

    def reveal(self, row, q):
        case, op = row["case"], NAMES[q]
        item = read(self.assets.live / "reader" / case / f"{q}.json")
        receipt = item["receipt"]
        modality = receipt["modality"]
        for i, (h, uri) in enumerate(zip(HANDLES, row["rank"])):
            obs = receipt["observations"][h]
            if obs["observation"] != LABELS[item["labels"][i]] or obs["evidence"]["observed_contrast"] != item["measurement"][i]:
                raise ValueError(f"Inconsistent observation for {case}/{op}/{h}")
            extra = {}
            refs = obs["references"]
            if q in (0, 1):
                extra["source_records"] = self.page(row["source"], True, modality)
                extra["candidate_records"] = self.page(uri, False, modality)
            if q == 0 and case in self.assets.dates:
                data = self.assets.dates[case]
                cites = data["citations"][data["rank"].index(uri)]
                if cites:
                    facts = list({(c["source_line"], c["target_article"], c["target_row"], *c["offset"]): c
                                  for c in cites}.values())
                    extra["encyclopedia_date_citations"] = facts
                    refs.extend(f"DBpedia14.{c['target_article']}.{c['target_row']}.{c['offset'][0]}" for c in facts)
            if q != 0:
                named = self.relations(row, op, i)
                if named:
                    extra["named_relations"] = named
                    refs.append(f"{row['dataset']}.{case}.{op}.{h}.named_relations")
            if q in (0, 1) and case in self.assets.documents[q]:
                doc = self.documents[q][case]
                meas = self.assets.documents[q][case]
                if not meas["rank"] == doc["rank"] == row["rank"]:
                    raise ValueError("Document owner mismatch")
                facts = {}
                if i == 0:
                    facts = (dict(statement=doc["dates"][0]) if q == 0 else
                             dict(role_terms=doc["roles"], mentioned_entities=doc["related"], years=doc["dates"]))
                extra["document_measurement"] = dict(facts, row=doc["source_line"],
                                                     candidate_contrast=float(meas["values"][i]))
                refs.append(f"KG-BERT.FB15K.entity2textlong.{doc['source_line']}")
            obs["evidence"].update(extra)
            owner = receipt["raw_reader_output"]["cited_records"]["owners"][h]
            owner.update(extra)
            owner["references"] = refs
        return item
