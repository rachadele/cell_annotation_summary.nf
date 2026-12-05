#!/usr/bin/env python3
"""Build the sc-manuscript supplementary tables (S1 to S4) as markdown from on-disk sources.

Tables S1/S2 (references) read the benchmark reference files
(<refs>/sub_*/refs/*.obs.tsv and *.ref_counts.tsv): Census collection and dataset title,
tissue, assay and suspension type, and the number of subclass labels. Regions,
assays and suspensions are the union over all reference subsample sizes.

Tables S3/S4 (queries) read the paper run (<run>/aggregated_results/files/):
per-sample covariates from sample_results.tsv.gz, and the number of distinct
author labels with support > 0 at key "subclass" from label_results.tsv.gz.
Brain region comes from get_gemma_data.nf study_lists/query_datasets_table.tsv.
Human developmental stage is derived from age (the runs carry no dev_stage).

Display text comes from two TSVs kept with the manuscript, never from code:
--labels (field, organism, study, raw, display) and --citekeys (kind, name, citekey).
--overrides (table, study, column, value, citekey, note) replaces whole cells
for which the run metadata lack a value the source paper reports; each row
names the paper's citekey. The diff marks cells set this way.

Writes <outdir>/S1.md ... S4.md (heading-free markdown tables) and, with
--compare, a cell-by-cell diff against the tables currently in that markdown file.
"""

import argparse
import glob
import os
import re
import sys

import pandas as pd

NA = "NA"
TABLES = {
    "S1": ("homo_sapiens", "ref"), "S2": ("mus_musculus", "ref"),
    "S3": ("homo_sapiens", "query"), "S4": ("mus_musculus", "query"),
}
REF_COLS = ["Collection", "Dataset", "Regions", "Assay", "Suspension", "Subclasses"]
QUERY_COLS = {
    "homo_sapiens": ["Study", "Disease", "Sex", "Developmental stage", "Region", "Subclasses"],
    "mus_musculus": ["Study", "Treatment", "Genotype", "Strain", "Sex", "Age", "Region", "Subclasses"],
}
QUERY_FIELDS = {  # table column -> sample_results column
    "Disease": "disease", "Sex": "sex", "Treatment": "treatment", "Genotype": "genotype",
    "Strain": "strain", "Age": "age",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hs_run", required=True, help="human run dir (.../gap_false)")
    p.add_argument("--mm_run", required=True, help="mouse run dir (.../gap_false)")
    p.add_argument("--hs_refs", required=True, help="human reference dir holding sub_*/refs")
    p.add_argument("--mm_refs", required=True, help="mouse reference dir holding sub_*/refs")
    p.add_argument("--query_table", required=True, help="get_gemma_data.nf study_lists/query_datasets_table.tsv")
    p.add_argument("--labels", required=True)
    p.add_argument("--citekeys", required=True)
    p.add_argument("--overrides", help="TSV of paper-sourced cells (table, study, column, value, citekey, note)")
    p.add_argument("--late_adult_age", type=float, default=45,
                   help="age (years) from which a human donor counts as late adult")
    p.add_argument("--outdir", required=True)
    p.add_argument("--compare", help="markdown file whose current tables to diff against")
    p.add_argument("--diff_out", help="TSV of changed cells (with --compare)")
    p.add_argument("--list_inputs", action="store_true", help="print every input path and exit")
    return p.parse_args()


# ---- display maps --------------------------------------------------------------

class Labels:
    def __init__(self, path):
        self.df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        self.unused = set(self.df.index)

    def get(self, field, organism, raw, study=""):
        d = self.df
        hit = d[(d.field == field) & (d.organism == organism) & (d.raw == raw) & (d.study == study)]
        if hit.empty and study:
            hit = d[(d.field == field) & (d.organism == organism) & (d.raw == raw) & (d.study == "")]
        if hit.empty:
            return None
        self.unused.discard(hit.index[0])
        return hit.display.iloc[0]

    def order(self, field, organism):
        d = self.df
        return d[(d.field == field) & (d.organism == organism)].raw.tolist()


def is_null(v):
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip() in ("", "None", "nan", "NaN", "NA")


def show(labels, field, organism, raw, study=""):
    """Display text for one stored value: mapped text, else the value itself; nulls -> NA."""
    if raw is not None and not (isinstance(raw, float) and pd.isna(raw)):
        m = labels.get(field, organism, str(raw), study)
        if m is not None:
            return m
    return NA if is_null(raw) else str(raw)


def join_unique(values):
    out = []
    for v in values:
        if v not in out:
            out.append(v)
    return ", ".join(out)


def md_escape(s):
    # Obsidian and pandoc both read bare <...> as HTML; pipes would split the cell.
    return str(s).replace("|", "\\|").replace("<", "&lt;").replace(">", "&gt;")


# ---- reference tables (S1, S2) ---------------------------------------------------

def ref_files(refs_dir):
    obs = sorted(glob.glob(os.path.join(refs_dir, "sub_*", "refs", "*.obs.tsv")))
    counts = sorted(glob.glob(os.path.join(refs_dir, "sub_*", "refs", "*.ref_counts.tsv")))
    if not obs:
        sys.exit(f"no reference obs files under {refs_dir}/sub_*/refs")
    return obs, counts


def ref_table(organism, refs_dir, labels, cites):
    obs, counts = ref_files(refs_dir)
    cols = ["assay", "tissue", "suspension_type", "collection_name", "dataset_title", "subclass"]
    per = {}  # file stem -> dict of sets
    for f in obs:
        stem = os.path.basename(f)[: -len(".obs.tsv")]
        d = pd.read_csv(f, sep="\t", usecols=cols, dtype=str)
        e = per.setdefault(stem, {c: set() for c in cols})
        for c in cols:
            e[c].update(d[c].dropna().unique())
    for f in counts:
        stem = os.path.basename(f)[: -len(".ref_counts.tsv")]
        d = pd.read_csv(f, sep="\t", dtype=str)
        per.setdefault(stem, {c: set() for c in cols}).setdefault("count_labels", set()).update(
            d.loc[d.key == "subclass", "label"])

    rows = []
    for stem, e in per.items():
        whole = stem == "whole_cortex"
        titles = ["whole_cortex"] if whole else sorted(e["dataset_title"])
        if len(titles) != 1:
            sys.exit(f"{stem}: expected one dataset title, got {titles}")
        title = titles[0]
        colls = ["whole_cortex"] if whole else sorted(e["collection_name"])
        coll = show(labels, "collection", organism, colls[0])
        for kind, name in (("collection", colls[0]),):
            key = cites[(cites.kind == kind) & (cites.name == name)].citekey
            if len(key):
                coll += f" [@{key.iloc[0]}]"
        tissues = sorted(e["tissue"])
        if len(tissues) == 1:
            regions = tissues[0]
        else:
            ab = [show(labels, "region_abbrev", organism, t) for t in tissues]
            regions = join_unique(ab)
            if len(set(ab)) < len(tissues):
                regions += f" ({len(tissues)} regions)"
        sub = e.get("count_labels") or e["subclass"]
        rows.append({
            "_order": title, "Collection": coll, "Dataset": show(labels, "dataset", organism, title),
            "Regions": regions, "Assay": ", ".join(sorted(e["assay"])),
            "Suspension": ", ".join(sorted(e["suspension_type"])), "Subclasses": str(len(sub)),
        })
    order = labels.order("dataset", organism)
    df = pd.DataFrame(rows)
    df["_rank"] = df["_order"].map(lambda t: order.index(t) if t in order else len(order))
    missing = df.loc[df._rank == len(order), "_order"].tolist()
    if missing:
        print(f"warning: no 'dataset' label for {missing}", file=sys.stderr)
    return df.sort_values(["_rank", "_order"])[REF_COLS]


# ---- query tables (S3, S4) --------------------------------------------------------

def parse_age_years(v):
    """'62', '62.0', '89+', '(80,85]' -> lower bound in years; None if missing."""
    if is_null(v):
        return None
    m = re.search(r"\d+(\.\d+)?", str(v))
    return float(m.group()) if m else None


def dev_stage(age, late_adult):
    a = parse_age_years(age)
    if a is None:
        return NA
    if a < 13:
        return "child"
    if a < 19:
        return "adolescent"
    return "late adult" if a >= late_adult else "adult"


def run_files(run):
    base = os.path.join(run, "aggregated_results", "files")
    return os.path.join(base, "sample_results.tsv.gz"), os.path.join(base, "label_results.tsv.gz")


def query_table(organism, run, qtable, labels, cites, late_adult):
    sr_path, lr_path = run_files(run)
    fields = [QUERY_FIELDS[c] for c in QUERY_COLS[organism] if c in QUERY_FIELDS]
    if organism == "homo_sapiens":
        fields.append("age")
    sr = pd.read_csv(sr_path, sep="\t", usecols=["study", "query"] + sorted(set(fields)),
                     dtype=str, keep_default_na=False)
    sr = sr.drop_duplicates(["study", "query"]).sort_values(["study", "query"], kind="stable")
    lr = pd.read_csv(lr_path, sep="\t", usecols=["study", "label", "support", "key"])
    nsub = lr[(lr.key == "subclass") & (lr.support > 0)].groupby("study").label.nunique()
    qt = pd.read_csv(qtable, sep="\t", dtype=str)
    region = dict(zip(qt.Dataset, qt["Brain Region"].str.lower()))

    rows = []
    for study, g in sr.groupby("study", sort=False):
        study_cell = study
        key = cites[(cites.kind == "study") & (cites.name == study)].citekey
        if len(key):
            study_cell += f" [@{key.iloc[0]}]"
        row = {"Study": study_cell}
        for col in QUERY_COLS[organism]:
            if col in QUERY_FIELDS:
                f = QUERY_FIELDS[col]
                row[col] = join_unique(show(labels, f, organism, v, study) for v in g[f])
        if organism == "homo_sapiens":
            row["Developmental stage"] = join_unique(dev_stage(v, late_adult) for v in g["age"])
        row["Region"] = region.get(study, NA)
        row["Subclasses"] = str(int(nsub.get(study, 0)))
        rows.append(row)
    return pd.DataFrame(rows)[QUERY_COLS[organism]]


def query_study_order(compare_tables, tab, df):
    """Keep the study order of the current table when it lists the same studies."""
    cur = compare_tables.get(tab)
    if cur is None:
        return df
    key = df.columns[0]
    strip = lambda s: re.sub(r"\s*\[@[^\]]+\]", "", s)
    order = [strip(r[key]) for r in cur]
    rank = df[key].map(lambda s: order.index(strip(s)) if strip(s) in order else len(order))
    return df.assign(_r=rank).sort_values(["_r", key]).drop(columns="_r")


# ---- markdown in/out ----------------------------------------------------------------

def to_markdown(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(md_escape(r[c]) for c in df.columns) + " |")
    return "\n".join(lines) + "\n"


def read_md_tables(path):
    """{'S1': [ {col: cell} ... ], ...} from '### Table Sx' headings in a markdown file."""
    out, cur, header = {}, None, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"#+\s*Table (S\d+)", line)
        if m:
            cur, header = m.group(1), None
            out[cur] = []
            continue
        if cur and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if header is None:
                header = cells
            elif not set("".join(cells)) <= set("-: "):
                out[cur].append(dict(zip(header, cells)))
        elif cur and line.startswith("#"):
            cur = None
    return out


def diff_tables(cur, new, tab):
    """Changed cells; list-valued cells that differ only in order are flagged 'order'."""
    out = []
    key = new.columns[1] if tab in ("S1", "S2") else new.columns[0]
    strip = lambda s: re.sub(r"\s*\[@[^\]]+\]", "", s)
    old = {strip(r[key]): r for r in cur}
    for _, r in new.iterrows():
        k = strip(r[key])
        o = old.pop(k, None)
        if o is None:
            out.append((tab, k, "(row)", "", "added", "value"))
            continue
        for c in new.columns:
            a, b = o.get(c, ""), md_escape(r[c])
            if a != b:
                same = sorted(x.strip() for x in a.split(",")) == sorted(x.strip() for x in b.split(","))
                out.append((tab, k, c, a, b, "order" if same else "value"))
    for k in old:
        out.append((tab, k, "(row)", "present", "removed", "value"))
    return out


def main():
    a = parse_args()
    if a.list_inputs:
        for org, run, refs in (("homo_sapiens", a.hs_run, a.hs_refs), ("mus_musculus", a.mm_run, a.mm_refs)):
            obs, counts = ref_files(refs)
            print("\n".join(obs + counts + list(run_files(run))))
        print("\n".join([a.query_table, a.labels, a.citekeys] + ([a.overrides] if a.overrides else [])))
        return
    labels = Labels(a.labels)
    cites = pd.read_csv(a.citekeys, sep="\t", dtype=str, keep_default_na=False)
    current = read_md_tables(a.compare) if a.compare else {}
    ov = (pd.read_csv(a.overrides, sep="\t", dtype=str, keep_default_na=False) if a.overrides
          else pd.DataFrame(columns=["table", "study", "column", "value", "citekey", "note"]))
    overridden = set()
    os.makedirs(a.outdir, exist_ok=True)
    diffs = []
    for tab, (org, kind) in TABLES.items():
        if kind == "ref":
            df = ref_table(org, a.hs_refs if org == "homo_sapiens" else a.mm_refs, labels, cites)
        else:
            run = a.hs_run if org == "homo_sapiens" else a.mm_run
            df = query_table(org, run, a.query_table, labels, cites, a.late_adult_age)
            df = query_study_order(current, tab, df)
            for _, o in ov[ov.table == tab].iterrows():
                hit = df.index[df[df.columns[0]] == o.study]
                if len(hit) != 1 or o.column not in df.columns:
                    sys.exit(f"override {tab}/{o.study}/{o.column}: no such cell")
                df.loc[hit[0], o.column] = o.value
                overridden.add((tab, o.study, o.column))
        md = to_markdown(df)
        if "<" in md or ">" in md:
            sys.exit(f"{tab}: bare angle bracket in output")
        with open(os.path.join(a.outdir, f"{tab}.md"), "w", encoding="utf-8") as fh:
            fh.write(md)
        if tab in current:
            diffs += [d + (("override" if (d[0], d[1], d[2]) in overridden else ""),)
                      for d in diff_tables(current[tab], df, tab)]
    if a.compare:
        d = pd.DataFrame(diffs, columns=["table", "row", "column", "current", "generated", "kind", "source"])
        if a.diff_out:
            d.to_csv(a.diff_out, sep="\t", index=False)
        n_val = (d.kind == "value").sum()
        print(f"{len(d)} changed cells ({n_val} value, {len(d) - n_val} order only)", file=sys.stderr)
    unused = labels.df.loc[sorted(labels.unused)]
    if len(unused):
        print(f"note: {len(unused)} label rows unused:\n{unused.to_string()}", file=sys.stderr)


if __name__ == "__main__":
    main()
