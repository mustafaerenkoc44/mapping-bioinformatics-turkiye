# OpenAlex topic -> area table (BIB revision, editor's comment 3)

Used by `mbt.oa_areas` ("mapped" labelling). One JSON file per labeller, `<labeller>.json`:

    {"labeller": "...", "model": "...", "date": "YYYY-MM-DD", "topics": {"T10887": ["Systems biology & Network biology"], "T10044": ["Structural bioinformatics"], "T11234": ["none"]}}

The three labellers (the authors' LLM assistant, Codex and Grok) label independently, without seeing each other's
files, with the same instruction:

> For each OpenAlex topic (id, name, OpenAlex subfield and field), choose at most two of the 21 research areas
> below that the topic's papers belong to. Answer "none" if no area fits (for example a clinical, agricultural
> or engineering topic with no bioinformatics area). Judge the topic itself, not who publishes in it.

Areas: Multi-omics integration; Systems biology & Network biology; Pharmacogenomics & Drug discovery; Structural
bioinformatics; Cancer genomics / bioinformatics; Biological databases & Data standards; Functional genomics;
Sequence analysis; Precision / translational medicine; Population genetics; Comparative genomics; Transcriptomics;
Proteomics; Immunoinformatics; Metagenomics & Microbiome analysis; Bioimage informatics; Single-cell genomics;
Metabolomics; Genome assembly; Epigenomics; Phylogenetics.

An area is kept for a topic when a majority of the labellers chose it. The topic list is
`results/<LABEL>/oa_areas/topics_to_map.csv` (public topic names; no personal data).
