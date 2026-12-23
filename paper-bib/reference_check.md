# Reference check (2026-11-01)

Every entry of `paper-bib/refs.bib` (shared by both papers and the supplement) was checked
against an external source. No reference was kept on memory alone.

## Journal articles, proceedings and preprints (31)

- All 31 now carry a DOI. Each DOI was resolved through the Crossref API. Title, first author,
  year, volume and pages were compared with the bib entry.
- 30 match Crossref. The preprint by Priem et al. (OpenAlex) has an arXiv (DataCite) DOI and
  was checked through the arXiv API instead: title, three authors and the date
  (2022-05-04) match.
- Remaining differences are diacritics only (Özdemir, Önder).
- **Fixed:** Özdemir et al. appeared online in 2025-09 and in print in 2026, vol. 51(2),
  pp. 351–362. The year is now 2026, the year of the cited issue.
- **Added DOIs:** 13 classic entries had no DOI, and a title search there returned book
  reprints, so the DOI of the original article was added and verified:
  - Watts & Strogatz 1998
  - Barabási & Albert 1999
  - Newman 2001
  - Serrano et al. 2009
  - Santos Silva & Tenreyro 2006
  - Liben-Nowell & Kleinberg 2007
  - Adamic & Adar 2003
  - Colizza et al. 2006
  - Blondel et al. 2008
  - Zhou et al. 2009
  - Balassa 1965
  - Hagberg et al. 2008
  - Priem et al. 2022

## Web sources (27)

Each URL was opened. The statement it supports in the text was found on the page:

| Source | Statement checked |
|---|---|
| METU Graduate School of Informatics | established in 1996 |
| METU bioinformatics programme page | first students accepted in 2009 |
| Kadir Has University | graduate programme opened in 2009 |
| HIBIT'07 preface | first HIBIT in November 2005 |
| HIBIT 2025 | 18th symposium |
| TÜBİTAK 1001 | at most 36 months |
| TÜBİTAK 1002-A | short-term, small-budget rapid support |
| TÜBİTAK 3501 | within 7 years of the doctorate |
| BAP regulation | Resmî Gazete 29900 of 26 Nov 2016, amended in 2020 |
| European Commission | participation since 2003, associated to Horizon Europe in January 2021 |
| Directorate for EU Affairs | 812 Horizon 2020 projects |
| TÜBİTAK news (TRUBA) | free service to more than 6,000 registered users |
| OECD.AI (TRUBA) | high-performance computing started in 2003 |
| Ministry of Health | 557 individuals |
| Resmî Gazete (laws 5467, 5662, 5765) | 15, 17 and 9 universities founded |
| Eurydice | 129 state and 75 foundation universities in January 2025 |
| OpenAlex help | CC0 data, API with a free daily budget |
| ELIXIR who-we-are, Nodes and observers pages | 23 members and four observers (Cyprus, Austria, Romania, Croatia); Türkiye is not listed. Opened in a browser because the site blocks scripted requests |

Corrections:

- **TÜBİTAK 1002:** the old URL now led to the general programme list. It now points to the
  1002-A page.
- **Page titles:** the bib titles of four pages were made to match what the pages are:
  - METU programme page
  - Kadir Has history page
  - Directorate for EU Affairs page
  - the 2020 amending BAP regulation
- **ELIXIR:** the Nodes page was added to the entry.

## Process note

The checks were run with scripts against Crossref, arXiv and the cited pages. The source of
each claim is recorded in this file and in the git history.

## Added on 2026-11-02 (Step 59)

Both checked through the Crossref API by DOI (title, authors, journal, volume, issue, pages, year):

- Borgatti SP, Everett MG. Models of core/periphery structures. Social Networks 21(4):375–395,
  2000. doi:10.1016/S0378-8733(99)00019-2.
- Jumper J, Evans R, Pritzel A, Green T et al. (34 authors). Highly accurate protein structure
  prediction with AlphaFold. Nature 596(7873):583–589, 2021. doi:10.1038/s41586-021-03819-2.

## Review round of 2026-11-10 (Step 67): correctness, relevance and indexing

The professor asked for every reference to be checked for correctness, relevance and presence
in major databases. All entries cited by either paper were checked again on 2026-11-10 with a
script (Crossref, OpenAlex and NCBI E-utilities, without any personal data in the requests):

- **Correctness.** Every DOI resolves in Crossref, and title, first author and year match the bib
  entry (Balassa 1965 differs only by the quotation marks around "revealed"). The OpenAlex
  preprint has an arXiv DOI (DataCite) and was checked through arXiv and OpenAlex.
- **Indexing.** Every journal or proceedings reference is indexed in OpenAlex. All biomedical
  ones are also in PubMed. Network-science, economics and scientometrics journals are outside
  PubMed's scope (Nature Physics, J Stat Mech, Social Networks, Scientometrics and others).
  Scopus and Web of Science could not be queried from here: no API access is used for them.
- **Relevance.** The table lists where each reference is cited and the statement it supports.
  None is cited only for padding. Balassa (1965) is the original source of the revealed
  comparative advantage index used in Section 8, so it stays. The RCA paragraph now compares
  only core bioinformatics topics.
- **Correction.** The introduction cited the two thesis-based studies right after a sentence on
  studies that miss theses. It now says what they found: only 4 of 29 Turkish retinoblastoma
  theses were published, and 5,543 biochemistry theses diverge from PubMed trends.
- **Added.** The five works the professor asked for: Gupta et al. 2015 (India), Tastan Bishop
  et al. 2015 (Africa), Tibiri et al. 2025 (BurkinaBioinfo), Tian et al. 2026 (25 years of BIB)
  and Armenta-Medina et al. 2020 (Mexico, PLoS One). Each was read in its abstract before citing.
  Eight web sources were also added (below).
- **Removed.** HIBIT 2025, replaced by HIBIT 2026, and Eurydice (January 2025 counts), replaced
  by the November 2026 YÖK lists.

| Reference | Paper | Supports | Crossref | OpenAlex | PubMed |
|---|---|---|---|---|---|
| priem2022openalex — OpenAlex: A fully-open index of scholarly works, authors, venues, inst | BIB + Database | OpenAlex, the global index linked to the YÖK records | arXiv DOI | yes | no |
| hagberg2008networkx — Exploring network structure, dynamics, and function using NetworkX | BIB | NetworkX, the network library used | match | yes | no |
| watts1998smallworld — Collective dynamics of small-world networks | BIB | small-world statistics | match | yes | yes |
| colizza2006richclub — Detecting rich-club ordering in complex networks | BIB | normalised rich-club coefficient | match | yes | no |
| serrano2009backbone — Extracting the multiscale backbone of complex weighted networks | BIB | disparity-filter backbone (Figure 3, Supplementary Figure S2) | match | yes | yes |
| santossilva2006ppml — The log of gravity | BIB | Poisson pseudo-maximum-likelihood gravity model | match | yes | no |
| blondel2008louvain — Fast unfolding of communities in large networks | BIB | Louvain communities | match | yes | no |
| libennowell2007linkprediction — The link-prediction problem for social networks | Database | link-prediction methods (resource paper, recommender evaluation) | match | yes | no |
| borgatti2000coreperiphery — Models of core/periphery structures | BIB | core–periphery model | match | yes | no |
| jumper2021alphafold — Highly accurate protein structure prediction with AlphaFold | BIB | release of AlphaFold 2 (2021) for the structural-biology comparison | match | yes | yes |
| barabasi1999scaling — Emergence of scaling in random networks | BIB | preferential attachment | match | yes | yes |
| newman2001coauthorship — The structure of scientific collaboration networks | BIB | co-authorship network definitions | match | yes | yes |
| balassa1965rca — Trade liberalisation and revealed comparative advantage | BIB | revealed comparative advantage, the index used for topic specialisation (Section 8) | match | yes | no |
| trbio — TRBio: bioinformatics researchers in Turkiye | BIB | the portal trbio.info itself | — | — | — |
| ozdemir2025biochemistry — A bibliometric analysis of biochemistry theses in Turkiye: comparison  | BIB | thesis-based bibliometrics in Türkiye (5,543 biochemistry theses against PubMed trends) | match | yes | no |
| aykut2024retinoblastoma — Turkish Retinoblastoma Research: A Bibliometric Analysis (1966–2024) | BIB | thesis-based bibliometrics in Türkiye (only 4 of 29 retinoblastoma theses published) | match | yes | yes |
| kaya2022rsgturkey — Lessons from a ten-year-long journey: building a student-driven comput | BIB | RSG-Turkey, the only earlier account of the community; graduate programmes by 2022 | match | yes | yes |
| nawaz2024russia — Bioinformatics in Russia: history and present-day landscape | BIB | national portrait (Russia); comparison in Section 13 | match | yes | yes |
| gupta2015india — Bio/chemoinformatics in India: an outlook | BIB | national portrait (India); comparison in Section 13 | match | yes | yes |
| tastanbishop2015africa — Bioinformatics education—perspectives and challenges out of Africa | BIB | bioinformatics education in Africa | match | yes | yes |
| tibiri2025burkina — Challenges and opportunities of developing bioinformatics platforms in | BIB | BurkinaBioinfo, a national platform in Burkina Faso | match | yes | yes |
| tian2026bib25 — Celebrating 25 years of Briefings in Bioinformatics: a comprehensive b | BIB | 25 years of this journal: shift to multi-omics and AI-driven research | match | yes | yes |
| armentamedina2020mexico — Bioinformatics in Mexico: a diagnostic from the academic perspective a | BIB | national diagnostic (Mexico); call for a national network | match | yes | yes |
| molatudi2009southafrica — A bibliometric study of bioinformatics research in South Africa | BIB | bibliometric study of bioinformatics in South Africa | match | yes | no |
| mulder2016h3abionet — H3ABioNet, a sustainable pan-African bioinformatics network for human  | BIB | H3ABioNet, a deliberately built network | match | yes | yes |
| wei2008china — Bioinformatics in China: A Personal Perspective | BIB | national portrait (China); returnees and domestic doctorates | match | yes | yes |
| danchin2000france — A brief history of genome research and bioinformatics in France | BIB | national portrait (France) | match | yes | yes |
| tonta2018monetary — Does Monetary Support Increase the Number of Scientific Papers? An Int | BIB | publication incentives in Türkiye | match | yes | no |
| onder2008institutional — Institutional change and scientific research: A preliminary bibliometr | BIB | institutional influences on Turkish research output | match | yes | no |
| garousi2015turkishse — A bibliometric analysis of the Turkish software engineering research c | BIB | bibliometric study of another Turkish research community | match | yes | no |
| crosswell2012elixir — ELIXIR: a distributed infrastructure for European biological data | BIB | ELIXIR, the European life-science data infrastructure | match | yes | yes |
| nielsen2017scholia — Scholia, Scientometrics and Wikidata | Database | related system compared in the resource paper (Scholia) | match | yes | no |
| wan2019aminer — AMiner: Search and Mining of Academic Social Networks | Database | related system compared in the resource paper (AMiner) | match | yes | no |
| herzog2020dimensions — Dimensions: Bringing down barriers between scientometricians and data | Database | related system compared in the resource paper (Dimensions) | match | yes | no |
| haak2012orcid — ORCID: a system to uniquely identify researchers | Database | ORCID identifiers used for identity matching | match | yes | yes |
| conlon2019vivo — VIVO: a system for research discovery | Database | related system compared in the resource paper (VIVO) | match | yes | no |

New web sources (each page opened on 2026-11-10; the statement was found on the page):

| Source | Statement checked |
|---|---|
| HIBIT 2026 (Acıbadem University) | 19th symposium, 13–15 November 2026 |
| UHeM, Istanbul Technical University | national HPC centre serving academic and industrial users since 2006 |
| YÖK university lists | 128 state (127 universities and İYTE) and 74 foundation universities; National Defence University and the Turkish-Japanese University listed separately |
| Akademik Teşvik Ödeneği Yönetmeliği (mevzuat.gov.tr) | indexed article k×p×60 or k×p×80 with p = 1, 0.8, 0.5, 0.25 for Q1–Q4; full international conference paper k×15 |
| ÜAK associate-professorship criteria, engineering | Q1 article 30 points; 40 points from Q1–Q3 articles required; at most 10 points from scientific meetings |
| TÜSEB 2025 annual report | Law 6569 of 19 November 2014; 1,940 projects with TRY 1.978 billion; whole genomes of 2,500 healthy individuals in the National Genome and Bioinformatics Project |
| TÜSEB project-support page | first call in 2019, first supports in 2020; vaccines, drugs, devices, biomaterials and diagnostic kits |
| OpenAlex help, work attributes | FWCI = citations received / citations expected for works of the same type, year and subfield; 1.0 is the world average |

## Review round of 2026-11-11 (Step 76): Database paper, new references

The advisor asked for work on author name disambiguation, expertise finding, link prediction and
LLM-assisted curation, and for TÜBİTAK ARBİS and the YÖK National Thesis Centre in Table 1. Each DOI
was resolved through the Crossref API on 2026-11-11 (title, authors, year, volume and pages compared);
the abstract was read from Crossref, or from OpenAlex where Crossref has none. Adamic & Adar (2003) and
Zhou et al. (2009) were already in the list.

| Key — title | Paper | Claim it supports | Crossref |
|---|---|---|---|
| smalheiser2009and — Author name disambiguation | Database | review of author name disambiguation | match |
| torvik2009medline — Author name disambiguation in MEDLINE | Database | name-based model (Author-ity) for MEDLINE | match |
| ferreira2012survey — A brief survey of automatic methods for author name disambiguation | Database | survey of disambiguation methods | match |
| sanyal2021pubmed — A review of author name disambiguation techniques for the PubMed bibliographic database | Database | later methods for PubMed | match |
| balog2012expertise — Expertise retrieval | Database | expertise retrieval as a research field | match |
| husain2019expert — Expert finding systems: a systematic review | Database | expert finding systems | match |
| tang2008arnetminer — ArnetMiner: extraction and mining of academic social networks | Database | researcher profiles and networks extracted from the web | match |
| lu2011linkprediction — Link prediction in complex networks: a survey | Database | link-prediction methods and baselines | match |
| newman2001clustering — Clustering and preferential attachment in growing networks | Database | common neighbours and preferential attachment in collaboration networks | match |
| kong2016collaborator — Exploiting publication contents and collaboration networks for collaborator recommendation | Database | collaborator recommendation from network and content | match |
| howe2008biocuration — The future of biocuration | Database | biocuration | match |
| isb2018biocuration — Biocuration: distilling data into knowledge | Database | biocuration (International Society for Biocuration) | match |
| lock2020pombase — Community curation in PomBase | Database | community curation by experts | match |
| caufield2024spires — SPIRES: populating knowledge bases using zero-shot learning | Database | LLM-assisted knowledge-base curation | match |
| gilardi2023chatgpt — ChatGPT outperforms crowd workers for text-annotation tasks | Database | LLM annotation | match |

New web sources (opened on 2026-11-11):

| Source | Statement checked |
|---|---|
| arbis.tubitak.gov.tr | ARBİS, TÜBİTAK's researcher information system since 2004; researchers register and enter their CV and publications; needed for TÜBİTAK applications and for serving as a reviewer; login to enter records; no public search, API or network feature stated |
| tez.yok.gov.tr/UlusalTezMerkezi | search by title, author, advisor, subject, keyword, abstract and thesis number; full text open when the author permits; no API or network feature stated |
| akademik.yok.gov.tr (home page and robots.txt) | robots.txt: `User-Agent: *`, `Allow: /`; the home page links no terms-of-use page |

## Added on 2026-12-08 (Step 159): agreement statistics of the human panel

Two references for the BIB paper's "Validation and Reproducibility". Each DOI was resolved through the
Crossref API on 2026-12-07 and again on 2026-12-08 (title, authors, journal, volume, issue, pages and year
compared). The abstracts were read from PubMed (Feinstein and Cicchetti; Crossref and OpenAlex have none)
and from Crossref (Gwet). The journal abbreviations are the NLM Catalog's, looked up by ISSN on 2026-12-08.

| Key — reference | Paper | Claim it supports | Crossref |
|---|---|---|---|
| feinstein1990paradox — Feinstein AR, Cicchetti DV. High agreement but low kappa: I. The problems of two paradoxes. J Clin Epidemiol 43(6):543–549, 1990 | BIB | kappa can be low despite high observed agreement when the marginal totals are strongly imbalanced (one label prevails) | match |
| gwet2008ac1 — Gwet KL. Computing inter-rater reliability and its variance in the presence of high agreement. Br J Math Stat Psychol 61(1):29–48, 2008 | BIB | AC1 as an agreement coefficient that stays stable where kappa shows these paradoxes | match |

## Added on 2026-12-12 (Step 172): three Discussion references re-checked

Codex (gpt-6.3-astra) asked for a source check of three references cited in the BIB paper's Discussion. Each DOI
was resolved through the Crossref API on 2026-12-12 (title, authors, journal, volume, issue, pages and year match
`refs.bib`). The claims were read in the sources below.

| Key — reference | Claim in the text | Source read | Result |
|---|---|---|---|
| cavusoglu2013turkey — Çavuşoğlu A, Türker İ. Scientific collaboration network of Turkey. Chaos Solitons Fractals 57:9–18, 2013 | Web of Science, 1980–2010; small world; mean separation about four; clustering about 0.75; growth shaped by higher-education policy | Journal abstract as reproduced by OSTI ETDEWEB record 22231677 (the publisher page is paywalled) | match: "node separation ... converges about 4", clustering "about 0.75", growth "governed by the national policies aiming to develop a competitive higher education system" |
| gossart2009turkey — Gossart C, Özman M. Co-authorship networks in social sciences: the case of Turkey. Scientometrics 78(2):323–345, 2009 | largely isolated groups and little collaboration between universities in the Turkish social sciences | Abstract of the authors' 2007 working paper (METU open repository, handle 11511/93134); the journal abstract is paywalled | match: networks "composed largely of isolated groups"; "very little collaboration" among universities |
| armentamedina2022mexico — Armenta-Medina D, et al. A bibliometric analysis of Mexican bioinformatics. Biology 11(1):131, 2022 | two institutions based mainly in the capital lead production; the United States is the main foreign collaborator | Full text (open access, mdpi.com) | match after rewording: UNAM and IPN have the highest output and are "mainly centralized in Mexico City"; the United States is the principal collaborating country. The earlier wording ("production concentrated in two institutions and in the capital") was stronger than the paper, which gives no city-level shares, so the sentence was reworded |

