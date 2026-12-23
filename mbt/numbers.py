"""Turn ``results/<label>/summary.json`` into LaTeX macros for the manuscripts.

    python -m mbt.numbers --results results/<label> --out paper-bib/numbers.tex

Every number in the text is one of these macros, so a new snapshot updates the paper by
re-running the pipeline. A missing path is an error, never a silent blank.
"""
from __future__ import annotations

import argparse
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# (macro name, path in summary.json, format). Paths use "/" (no spaces) between keys; "[i]" indexes lists.
MACROS: List[Tuple[str, str, str]] = [
    ("SnapshotLabel", "provenance/label", "s"),
    ("CodeCommit", "provenance/code_commit", "short"),
    ("NMembers", "census/n_catalogue", "d"),
    ("NRecords", "census/n_records", ",d"),
    ("NUniversities", "census/n_universities", "d"),
    ("NCities", "census/n_cities", "d"),
    ("GiniUniversities", "census/gini_universities", ".2f"),
    ("GiniCities", "census/gini_cities", ".2f"),
    ("TopTenUniShare", "census/top10_universities_share_pct", ".0f"),
    ("BigThreeShare", "census/big_three_cities_share_pct", ".0f"),
    ("IstanbulShare", "census/istanbul_share_pct", ".0f"),
    ("FoundationShare", "census/foundation_share_pct", ".0f"),
    ("NewUniShare", "census/post2006_universities_share_pct", ".0f"),
    ("ComputationalShare", "census/computational_share_pct", ".0f"),
    ("LifeScienceShare", "census/life_science_share_pct", ".0f"),
    ("HybridShare", "census/hybrid_share_pct", ".0f"),
    ("MedianEntryYear", "census/median_entry_year", "d"),
    ("EntrantsSinceTwentySixteen", "census/entrants_since_2016_pct", ".0f"),
    ("PhdAbroadShare", "census/phd_abroad_pct", ".0f"),
    ("UniqueBioWorks", "census/unique_bio_works", ",d"),
    ("NetEdges", "network/core/edges", "d"),
    ("NetIsolates", "network/core/isolates", "d"),
    ("NetComponents", "network/core/components", "d"),
    ("NetComponentsTwoPlus", "network/core/components_size2plus", "d"),
    ("NetLccNodes", "network/core/lcc_nodes", "d"),
    ("NetLccShare", "network/core/lcc_share_pct", ".0f"),
    ("NetMeanDegree", "network/core/mean_degree", ".1f"),
    ("NetMaxDegree", "network/core/max_degree", "d"),
    ("NetClustering", "network/small_world/clustering", ".2f"),
    ("NetClusteringRewired", "network/small_world/clustering_rewired", ".2f"),
    ("NetPathLength", "network/small_world/path_length", ".1f"),
    ("NetPathLengthRewired", "network/small_world/path_length_rewired", ".1f"),
    ("NetSigma", "network/small_world/sigma", ".1f"),
    ("NetMaxKcore", "network/max_kcore", "d"),
    ("NetKcoreSize", "network/kcore_max_size", "d"),
    ("NBrokers", "network/brokers/n_brokers", "d"),
    ("BrokerBetweennessShare", "network/brokers/betweenness_share_of_brokers_pct", ".0f"),
    ("LccAfterBrokers", "network/brokers/lcc_after_removing_brokers_pct_of_before", ".0f"),
    ("BridgeFive", "network/bridging/lcc_share_after_5_links_pct", ".0f"),
    ("BridgeTen", "network/bridging/lcc_share_after_10_links_pct", ".0f"),
    ("SameUniObserved", "network/homophily/university/observed_same_pct", ".0f"),
    ("SameUniExpected", "network/homophily/university/expected_same_pct", ".0f"),
    ("SameRegionObserved", "network/homophily/region/observed_same_pct", ".0f"),
    ("SameRegionExpected", "network/homophily/region/expected_same_pct", ".0f"),
    ("SameCultureObserved", "network/homophily/culture/observed_same_pct", ".0f"),
    ("SameCultureExpected", "network/homophily/culture/expected_same_pct", ".0f"),
    ("RankAssortativity", "network/homophily/rank/assortativity", ".2f"),
    ("CultureAssortativity", "network/homophily/culture/assortativity", ".2f"),
    ("LouvainCommunities", "network/louvain/communities", "d"),
    ("LouvainModularity", "network/louvain/modularity", ".2f"),
    ("LayerCoreShare", "network/layers[0]/core_share_in_largest_pct", ".0f"),
    ("LayerTrShare", "network/layers[1]/core_share_in_largest_pct", ".0f"),
    ("LayerAllShare", "network/layers[2]/core_share_in_largest_pct", ".0f"),
    ("LayerTrComponents", "network/layers[1]/components_with_core_members", "d"),
    ("LayerAllComponents", "network/layers[2]/components_with_core_members", "d"),
    ("BioOnlyLccShare", "network/core_bio_only/lcc_share_pct", ".0f"),
    ("WithinUniShare", "universities/within_university_tie_share_pct", ".0f"),
    ("BetweenSameCityShare", "universities/between_tie_same_city_pct", ".0f"),
    ("UniPairsLinked", "universities/university_pairs_linked", "d"),
    ("UniPairs", "universities/gravity/pairs", ",d"),
    ("UniBackbone", "universities/university_backbone_edges", "d"),
    ("GravityMass", "universities/gravity_ratios/ppml:log_mass[0]", ".1f"),
    ("GravityDistance", "universities/gravity_ratios/ppml:log_distance[0]", ".2f"),
    ("GravityDistanceP", "universities/gravity_ratios/ppml:log_distance[3]", ".2f"),
    ("GravityRegion", "universities/gravity_ratios/ppml:same_region_other_city[0]", ".1f"),
    ("GravityRegionP", "universities/gravity_ratios/ppml:same_region_other_city[3]", ".2f"),
    ("GravityRegionLogit", "universities/gravity_ratios/logit:same_region_other_city[0]", ".1f"),
    ("GravityRegionLogitLow", "universities/gravity_ratios/logit:same_region_other_city[1]", ".1f"),
    ("GravityRegionLogitHigh", "universities/gravity_ratios/logit:same_region_other_city[2]", ".1f"),
    ("MapInstitutions", "universities/institution_map/institutions", "d"),
    ("PhdAbroad", "training/phd_abroad", "d"),
    ("PhdUsShare", "training/phd_abroad_us_share_pct", ".0f"),
    ("PhdDomesticUnis", "training/phd_domestic_universities", "d"),
    ("ReturneeIntl", "training/returnee_models/international_share/coef", "pp"),
    ("ReturneeIntlLow", "training/returnee_models/international_share/ci[0]", "pp"),
    ("ReturneeIntlHigh", "training/returnee_models/international_share/ci[1]", "pp"),
    ("ReturneeFwciP", "training/returnee_models/log_mean_fwci/p", ".2f"),
    ("ReturneeDegreeP", "training/returnee_models/degree/p", ".2f"),
    ("AdvisorLinks", "training/genealogy/links", "d"),
    ("AdvisorLinksTitle", "training/genealogy/evidence/title", "d"),
    ("AdvisorLinksCatalogue", "training/genealogy/links_within_catalogue", "d"),
    ("Families", "training/genealogy/families", "d"),
    ("LargestFamily", "training/genealogy/largest_family", "d"),
    ("MaxGenerations", "training/genealogy/max_generations", "d"),
    ("NAreas", "topics/areas", "d"),
    ("DistinctTopics", "topics/distinct_topics", "d"),
    ("DistinctSubfields", "topics/distinct_subfields", "d"),
    ("WorksWithTopic", "topics/works_with_topic", ",d"),
    ("RcaCoreShare", "topics/core_fields/share_pct", ".0f"),
    ("RcaCoreTopics", "topics/core_fields/topics", "d"),
    ("RcaCoreWorks", "topics/core_fields/works", ",d"),
    ("CoauthorJaccard", "topics/coauthor_area_overlap/mean_jaccard", ".2f"),
    ("CoauthorJaccardNull", "topics/coauthor_area_overlap/null_mean", ".2f"),
    ("EmergingSingleCell", "topics/emerging_last5_share_pct/Single-cell", ".1f"),
    ("EmergingDeepLearning", "topics/emerging_last5_share_pct/Deep learning", ".1f"),
    ("EmergingStructure", "topics/emerging_last5_share_pct/Protein structure prediction", ".1f"),
    ("EmergingCovid", "topics/emerging_last5_share_pct/COVID-19", ".1f"),
    ("ProjectTies", "layers/project_ties", "d"),
    ("ProjectAlsoCoauthor", "layers/project_ties_also_coauthors_pct", ".0f"),
    ("CoauthorAlsoProject", "layers/coauthor_ties_also_projects_pct", ".0f"),
    ("TopicAuc", "layers/topic_similarity/auc_similarity_predicts_coauthorship", ".2f"),
    ("MissedPairs", "layers/topic_similarity/missed_pairs", "d"),
    ("MissedCrossUni", "layers/topic_similarity/missed_cross_university_pct", ".0f"),
    ("MissedComponentsAfter", "layers/topic_similarity/components_if_missed_realised", "d"),
    ("IntlWorks", "international/works_with_countries", ",d"),
    ("IntlShare", "international/international_pct", ".0f"),
    ("IntlShareRecent", "international/international_pct_last5", ".0f"),
    ("PartnerCountries", "international/partner_countries", "d"),
    ("FwciIntl", "international/impact/median_fwci_international", ".2f"),
    ("FwciDomestic", "international/impact/median_fwci_domestic", ".2f"),
    ("TopTenIntl", "international/impact/top10_share_international_pct", ".0f"),
    ("TopTenDomestic", "international/impact/top10_share_domestic_pct", ".0f"),
    ("OpenAccessShare", "international/open_access_pct", ".0f"),
    ("ForeignOutsideMedian", "international/members_foreign_share_of_outside_coauthors_median", "pct"),
    ("LccTwentyTen", "temporal/windows[1]/cumulative_lcc_share_pct", ".0f"),
    ("LccTwentyTwenty", "temporal/windows[3]/cumulative_lcc_share_pct", ".0f"),
    ("LccTwentyTwentyFive", "temporal/windows[4]/cumulative_lcc_share_pct", ".0f"),
    ("AttachPercentileFirst", "temporal/attachment[0]/mean_incumbent_degree_percentile", ".2f"),
    ("AttachPercentileLast", "temporal/attachment[3]/mean_incumbent_degree_percentile", ".2f"),
    ("ImpactLccTopTen", "impact/top10_share/in_lcc[0]", "pp"),
    ("ImpactLccTopTenP", "impact/top10_share/in_lcc[3]", ".3f"),
    ("ImpactDegreeFwciP", "impact/log_mean_fwci/log_degree[3]", ".2f"),
    ("LpTestPositives", "linkpred/test_positives", "d"),
    ("LpTestPairs", "linkpred/test_pairs", ",d"),
    ("LpAucLogit", "linkpred/evaluation/logistic_regression/roc_auc", ".2f"),
    ("LpAucPath", "linkpred/evaluation/neg_path_length/roc_auc", ".2f"),
    ("LpAucTopic", "linkpred/evaluation/topic_cosine/roc_auc", ".2f"),
    ("LpPrecFiftyLogit", "linkpred/evaluation/logistic_regression/precision_at_50", "pct"),
    ("LpBaseRate", "linkpred/evaluation/base_rate/average_precision", "pct1"),
    ("SensMembersFourHundred", "sensitivity/min_score_400/members", "d"),
    ("SensLccFourHundred", "sensitivity/min_score_400/lcc_share_pct", ".0f"),
    ("SensBigThreeFourHundred", "sensitivity/min_score_400/big_three_share_pct", ".0f"),
    ("SensMembersRule", "sensitivity/article_10pct_rule/members", "d"),
    ("SensLccRule", "sensitivity/article_10pct_rule/lcc_share_pct", ".0f"),
    ("GenderClassified", "gender/classified_pct", ".0f"),
    ("FemaleShare", "gender/female_pct", ".0f"),
    ("FemaleProfessor", "gender/female_pct_by_rank/Professor", ".0f"),
    ("FemaleAssociate", "gender/female_pct_by_rank/Associate professor", ".0f"),
    ("FemaleAssistant", "gender/female_pct_by_rank/Assistant professor", ".0f"),
    ("FemaleResearchAssistant", "gender/female_pct_by_rank/Research assistant", ".0f"),
    ("FemaleComputational", "gender/female_pct_by_culture/Computational", ".0f"),
    ("FemaleHybrid", "gender/female_pct_by_culture/Hybrid", ".0f"),
    ("FemaleLifeScience", "gender/female_pct_by_culture/Life sciences & medicine", ".0f"),
    ("SameGenderObserved", "gender/same_gender_ties_observed_pct", ".0f"),
    ("SameGenderExpected", "gender/same_gender_ties_expected_pct", ".0f"),
    ("NTools", "tools/tools_and_databases", "d"),
    ("NToolsMethods", "tools/by_type/Method / model", "d"),
    ("NToolsSoftware", "tools/by_type/Software / pipeline", "d"),
    ("NToolsWeb", "tools/by_type/Web server / service", "d"),
    ("NToolsDatabases", "tools/by_type/Database", "d"),
]

# Macros that need results the landscape paper does not use (validation, the portal).
OPTIONAL_MACROS: List[Tuple[str, str, str]] = [
    ("ValPrecision", "validation/community/precision", "pct"),
    ("ValRecall", "validation/community/recall_in_sample", "pct"),
    ("ValDecided", "validation/community/decided", "d"),
    ("ValKappaCG", "validation/community/pairwise_kappa/claude~grok", ".2f"),
    ("ValSubPrecision", "validation/subfields/precision", ".2f"),
    ("ValSubRecall", "validation/subfields/recall", ".2f"),
    ("ValSubFOne", "validation/subfields/f1", ".2f"),
    ("RecAuc", "linkpred/portal_model/test_roc_auc", ".2f"),
    ("RecPrecFifty", "linkpred/portal_model/test_precision_at_50", "pct"),
    ("RecBaseRate", "linkpred/portal_model/test_base_rate", "pct1"),
    ("IdMatched", "identity/with_openalex_author", "d"),
    ("IdOrcidBase", "identity/match_methods/orcid", "d"),
    ("IdOrcidApi", "identity/match_methods/orcid_api_strict", "d"),
    ("IdUnmatched", "identity/match_methods/none", "d"),
    ("IdEligible", "identity/members_with_min_yok_works", "d"),
    ("IdMedianOverlap", "identity/median_overlap", "pct"),
    ("IdHalfOverlap", "identity/overlap_at_least_half_pct", ".0f"),
    ("IdLow", "identity/low_overlap_members", "d"),
]


# BIB revision (snapshot 2026-12-03 on): written only when the summary has the revision modules ("robustness").
_ROB, _MB = "robustness/grid_ranges", "robustness/bootstrap/members_minus_10pct"
_LIFT, _WM, _OV = "layers/temporal_lift", "international/within_member", "sensitivity/identity_overlap_50pct"
_XM, _XL, _RC = "multiplex/measures", "multiplex/layers", "recall/core_venues"
REVISION_MACROS: List[Tuple[str, str, str]] = [
    # Step 167: moved here from MACROS; the Database paper's 2026-11-01 summary has none of them.
    # BIB revision: the 10% minimum share for every member, without the field exemption
    ("SensMembersRatioAll", "sensitivity/ratio_10pct_all/members", "d"),
    ("SensLccRatioAll", "sensitivity/ratio_10pct_all/lcc_share_pct", ".0f"),
    ("SensBigThreeRatioAll", "sensitivity/ratio_10pct_all/big_three_share_pct", ".0f"),
    ("SensIsolatesRatioAll", "sensitivity/ratio_10pct_all/isolates_pct", ".0f"),
    # BIB revision: first, last or sole author of at least one bioinformatics work
    ("SensMembersLead", "sensitivity/lead_author/members", "d"),
    ("SensLccLead", "sensitivity/lead_author/lcc_share_pct", ".0f"),
    ("SensBigThreeLead", "sensitivity/lead_author/big_three_share_pct", ".0f"),
    ("SensIsolatesLead", "sensitivity/lead_author/isolates_pct", ".0f"),
    # BIB revision: women's coefficient with the returnee model's controls (rank, career, culture)
    ("GenderFwciAdj", "gender/adjusted_models/log_mean_fwci/coef", ".2f"),
    ("GenderFwciAdjLow", "gender/adjusted_models/log_mean_fwci/ci[0]", ".2f"),
    ("GenderFwciAdjHigh", "gender/adjusted_models/log_mean_fwci/ci[1]", ".2f"),
    ("GenderFwciAdjP", "gender/adjusted_models/log_mean_fwci/p", ".2f"),
    ("GenderIntlAdj", "gender/adjusted_models/international_share/coef", "pp"),
    ("GenderIntlAdjLow", "gender/adjusted_models/international_share/ci[0]", "pp"),
    ("GenderIntlAdjHigh", "gender/adjusted_models/international_share/ci[1]", "pp"),
    ("GenderIntlAdjP", "gender/adjusted_models/international_share/p", ".2f"),
    ("RobConfigs", "robustness/configurations", "d"),
    ("RobUniAbove", "robustness/grid_homophily/same_university_above_expected", "s"),
    ("RobRegionAbove", "robustness/grid_homophily/same_region_above_expected", "s"),
    ("RobCultureAbove", "robustness/grid_homophily/same_culture_above_expected", "s"),
    ("RobModMin", f"{_ROB}/modularity/min", ".2f"), ("RobModMax", f"{_ROB}/modularity/max", ".2f"),
    ("RobSigmaMin", f"{_ROB}/small_world_sigma/min", ".1f"), ("RobSigmaMax", f"{_ROB}/small_world_sigma/max", ".1f"),
    ("RobLccMin", f"{_ROB}/lcc_share_pct/min", ".0f"), ("RobLccMax", f"{_ROB}/lcc_share_pct/max", ".0f"),
    ("RobUniObsMin", f"{_ROB}/same_university_obs_pct/min", ".0f"),
    ("RobUniObsMax", f"{_ROB}/same_university_obs_pct/max", ".0f"),
    ("RobUniExpMax", f"{_ROB}/same_university_exp_pct/max", ".0f"),
    ("RobTeamMax", "robustness/team_max_authors", "d"), ("RobLastYears", "robustness/last_years", "d"),
    ("RobBootDraws", "robustness/bootstrap_draws", "d"),
    ("RobBootLccLow", f"{_MB}/lcc_share_pct[1]", ".0f"), ("RobBootLccHigh", f"{_MB}/lcc_share_pct[2]", ".0f"),
    ("RobBootModLow", f"{_MB}/modularity[1]", ".2f"), ("RobBootModHigh", f"{_MB}/modularity[2]", ".2f"),
    ("RobBootUniLow", f"{_MB}/same_university_obs_pct[1]", ".0f"),
    ("RobBootUniHigh", f"{_MB}/same_university_obs_pct[2]", ".0f"),
    ("LiftCutoff", f"{_LIFT}/cutoff", "d"), ("LiftMembers", f"{_LIFT}/members_with_topics", "d"),
    ("LiftPairs", f"{_LIFT}/unconnected_pairs", ",d"), ("LiftNewPairs", f"{_LIFT}/pairs_coauthoring_after", "d"),
    ("LiftBaseRate", f"{_LIFT}/base_rate_pct", ".2f"), ("LiftAuc", f"{_LIFT}/auc_unconnected_pairs", ".2f"),
    ("LiftTopOneNew", f"{_LIFT}/tops[0]/new_coauthor_pairs", "d"),
    ("LiftTopFive", f"{_LIFT}/tops[1]/lift", ".2f"), ("LiftTopTen", f"{_LIFT}/tops[2]/lift", ".2f"),
    ("LiftTopTenP", f"{_LIFT}/tops[2]/binomial_p", ".2f"),
    ("LiftTestFirst", f"{_LIFT}/test_years[0]", "d"), ("LiftTestLast", f"{_LIFT}/test_years[1]", "d"),
    ("WithinMembers", f"{_WM}/members", "d"), ("WithinMinWorks", f"{_WM}/min_works_each", "d"),
    ("WithinDiff", f"{_WM}/fixed_effects_diff_log1p_fwci", ".2f"),
    ("WithinLow", f"{_WM}/fixed_effects_ci95[0]", ".2f"), ("WithinHigh", f"{_WM}/fixed_effects_ci95[1]", ".2f"),
    ("WithinHigherShare", f"{_WM}/members_international_higher_pct", ".0f"),
    ("WithinTopTenIntl", f"{_WM}/top10_share_pct_within/international", ".0f"),
    ("WithinTopTenDom", f"{_WM}/top10_share_pct_within/domestic", ".0f"),
    ("OvMembers", f"{_OV}/members", "d"), ("OvLcc", f"{_OV}/lcc_share_pct", ".0f"),
    ("OvIsolatesPct", f"{_OV}/isolates_pct", ".0f"), ("OvModularity", f"{_OV}/modularity", ".2f"),
    ("OvClustering", f"{_OV}/clustering", ".2f"),
    ("OvSameUniObs", f"{_OV}/same_university_obs_pct", ".0f"), ("OvSameUniExp", f"{_OV}/same_university_exp_pct", ".0f"),
    ("OvIntlPct", f"{_OV}/international_works_pct", ".0f"),
    ("XnEdgesCopub", f"{_XM}/copub/edges", "d"), ("XnEdgesExt", f"{_XM}/extended/edges", "d"),
    ("XnLccCopub", f"{_XM}/copub/lcc_share_pct", ".1f"), ("XnLccExt", f"{_XM}/extended/lcc_share_pct", ".1f"),
    ("XnModCopub", f"{_XM}/copub/modularity", ".2f"), ("XnModExt", f"{_XM}/extended/modularity", ".2f"),
    ("XnClustCopub", f"{_XM}/copub/clustering", ".2f"), ("XnClustExt", f"{_XM}/extended/clustering", ".2f"),
    ("XnSigmaCopub", f"{_XM}/copub/small_world_sigma", ".1f"), ("XnSigmaExt", f"{_XM}/extended/small_world_sigma", ".1f"),
    ("XnProjectEdges", f"{_XL}/project/edges", "d"), ("XnProjectAlso", f"{_XL}/project/also_copub_pct", ".0f"),
    ("XnAdvisorEdges", f"{_XL}/advisor/edges", "d"), ("XnAdvisorAlso", f"{_XL}/advisor/also_copub_pct", ".0f"),
    ("XnCoadvisorEdges", f"{_XL}/coadvisor/edges", "d"), ("XnCoadvisorAlso", f"{_XL}/coadvisor/also_copub_pct", ".0f"),
    ("XnFundingEdges", f"{_XL}/funding/edges", "d"), ("XnFundingAlso", f"{_XL}/funding/also_copub_pct", ".0f"),
    ("XnAwardsShared", "multiplex/funding/awards_shared", "d"),
    ("XnAwardsNotSpecific", "multiplex/funding/awards_left_out_not_specific", "d"),
    ("XnAwardMaxOutputs", "multiplex/funding/max_award_outputs", "d"),
    ("XnAwardMaxMembers", "multiplex/funding/max_award_members", "d"),
    ("XnFundingEdgesAll", "multiplex/funding/edges_without_specificity_rule", "d"),
    ("XnIsolates", "multiplex/copub_isolates", "d"), ("XnIsolatesTied", "multiplex/copub_isolates_tied_in_extended", "d"),
    ("OaTopics", "oa_areas/mapping/topics", "d"), ("OaTopicsWithArea", "oa_areas/mapping/topics_with_area", "d"),
    ("OaNativeMembers", "oa_areas/native/labelled_members", "d"),
    ("OaMappedMembers", "oa_areas/mapped/labelled_members", "d"),
    ("OaShareArea", "oa_areas/mapped_vs_llm/members_sharing_an_area_pct", ".0f"),
    ("OaBoth", "oa_areas/mapped_vs_llm/members_labelled_by_both", "d"),
    ("OaPrecision", "oa_areas/mapped_vs_llm/precision_vs_llm", ".2f"),
    ("OaRecall", "oa_areas/mapped_vs_llm/recall_vs_llm", ".2f"),
    ("OaSpearman", "oa_areas/mapped_vs_llm/spearman_members_per_area", ".2f"),
    ("OaSpearmanCulture", "oa_areas/mapped_vs_llm/spearman_culture_profiles", ".2f"),
    ("OaLlmJaccard", "oa_areas/llm/coauthor_overlap/mean_jaccard", ".2f"),
    ("OaLlmNull", "oa_areas/llm/coauthor_overlap/null_mean", ".2f"),
    ("OaNativeJaccard", "oa_areas/native/coauthor_overlap/mean_jaccard", ".2f"),
    ("OaNativeNull", "oa_areas/native/coauthor_overlap/null_mean", ".2f"),
    ("OaMappedJaccard", "oa_areas/mapped/coauthor_overlap/mean_jaccard", ".2f"),
    ("OaMappedNull", "oa_areas/mapped/coauthor_overlap/null_mean", ".2f"),
    ("RcVenues", f"{_RC}/venues", "d"), ("RcFirstYear", f"{_RC}/years[0]", "d"), ("RcLastYear", f"{_RC}/years[1]", "d"),
    ("RcMinWorks", f"{_RC}/min_works", "d"), ("RcTrWorks", f"{_RC}/works_with_tr_affiliation", "d"),
    ("RcAcademics", f"{_RC}/all/academics", "d"), ("RcCatalogue", f"{_RC}/all/catalogue", "d"),
    ("RcRecallCat", f"{_RC}/all/recall_catalogue_pct", ".0f"), ("RcRecallRec", f"{_RC}/all/recall_recorded_pct", ".0f"),
    ("RcUnlinked", f"{_RC}/unlinked_tr_authors_min_works", "d"),
    ("RcNameAcademics", f"{_RC}/with_name_links/all/academics", "d"),
    ("RcNameRecallCat", f"{_RC}/with_name_links/all/recall_catalogue_pct", ".0f"),
    ("RsgPeople", "recall/rsg/people", "d"), ("RsgAcademics", "recall/rsg/academics", "d"),
    ("RsgCatalogue", "recall/rsg/catalogue", "d"),
    ("RsgOutside", "recall/rsg/recorded_not_catalogue", "d"),
    ("RsgNoMatch", "recall/rsg/not_recorded", "d"),
    ("RsgUnresolved", "recall/rsg/not_a_yok_academic_or_unresolved", "d"),
    ("RsgRecallCat", "recall/rsg/recall_catalogue_pct", ".0f"), ("RsgRecallRec", "recall/rsg/recall_recorded_pct", ".0f"),
]

# Written only when the value exists: labellers or result parts added later (Codex, the human panel, the
# non-match reasons). The text uses such a macro only once it exists, so LaTeX stops on a missing one.
_VC, _NM = "validation/community", "nonmatch"
CONDITIONAL_MACROS: List[Tuple[str, str, str]] = [
    # Sample size belongs to the task design. Agreement still requires two annotators.
    ("AuditIdentityItems", "panel/identity/items", "d"),
    # The first author's identity labels while no second annotator has finished (the consensus is then that one
    # annotator's label). Replace them by the Panel* macros once two annotators have finished.
    ("AuditIdentityCorrect", "panel/identity/consensus/correct", "d"),
    ("AuditIdentityMixed", "panel/identity/consensus/mixed", "d"),
    ("AuditIdentityWrong", "panel/identity/consensus/wrong", "d"),
    # The Database paper's portal timings and identity hand check (repository-only files of its snapshot).
    ("LatApiList", "performance/median_ms/api_list_50", "d"),
    ("LatApiRecord", "performance/median_ms/api_record", "d"),
    ("LatSuggest", "performance/median_ms/api_suggestions", "d"),
    ("LatProfile", "performance/median_ms/profile_page", "d"),
    ("LatCatalogue", "performance/median_ms/catalogue_page", "d"),
    ("LatCatalogueEn", "performance/median_ms/catalogue_page_english", "d"),
    ("IdCheckSampled", "hand_check/sampled", "d"),
    ("IdCheckCorrect", "hand_check/correct", "d"),
    ("IdCheckWrong", "hand_check/wrong", "d"),
    ("IdCheckUnsure", "hand_check/unsure", "d"),
    ("IdCheckPrecision", "hand_check/precision", ".2f"),
    ("IdCheckLow", "hand_check/ci95_low", ".2f"),
    ("IdCheckHigh", "hand_check/ci95_high", ".2f"),
    ("IdCheckMixed", "hand_check/mixed_records", "d"),
    ("IdCheckMixedPct", "hand_check/mixed_records_pct", ".0f"),
    ("ValKappaCC", f"{_VC}/pairwise_kappa/claude~codex", ".2f"),
    ("ValKappaXG", f"{_VC}/pairwise_kappa/codex~grok", ".2f"),
    ("ValSubSamples", "validation/subfields/samples", "d"),
    ("ValSamples", f"{_VC}/samples", "d"),
    ("ValStrataCatalogue", f"{_VC}/strata/catalogue", "d"),
    ("ValStrataNear", f"{_VC}/strata/near_miss", "d"),
    ("ValStrataRandom", f"{_VC}/strata/random_outside", "d"),
    ("ValTP", f"{_VC}/tp", "d"), ("ValFP", f"{_VC}/fp", "d"), ("ValFN", f"{_VC}/fn", "d"), ("ValTN", f"{_VC}/tn", "d"),
    ("ValSplit", f"{_VC}/disagreement/split_pct", ".0f"),
    ("ValSplitCatalogue", f"{_VC}/disagreement/split_by/stratum/catalogue/pct", ".0f"),
    ("ValSplitNear", f"{_VC}/disagreement/split_by/stratum/near_miss/pct", ".0f"),
    ("ValSplitRandom", f"{_VC}/disagreement/split_by/stratum/random_outside/pct", ".0f"),
    ("ValDecidedNear", f"{_VC}/by_stratum/near_miss/decided", "d"),
    ("ValDecidedCatalogue", f"{_VC}/by_stratum/catalogue/decided", "d"),
    ("ValYesNear", f"{_VC}/by_stratum/near_miss/yes_pct", ".0f"),
    ("ValDecidedRandom", f"{_VC}/by_stratum/random_outside/decided", "d"),
    ("ValYesRandom", f"{_VC}/by_stratum/random_outside/yes_pct", ".0f"),
    ("NmMembers", f"{_NM}/members", "d"), ("NmWorks", f"{_NM}/works", "d"),
    ("NmFound", f"{_NM}/found_in_openalex_pct", ".0f"),
    ("NmRuleType", f"{_NM}/rule_reason_pct/type_not_covered", ".0f"),
    ("NmRuleOtherAuthor", f"{_NM}/rule_reason_pct/oa_other_author", ".0f"),
    ("NmRuleSame", f"{_NM}/rule_reason_pct/title_mismatch_same", ".0f"),
    ("NmRuleMissing", f"{_NM}/rule_reason_pct/oa_author_missing", ".0f"),
    ("NmRuleRecord", f"{_NM}/rule_reason_pct/yok_record_error", ".0f"),
    ("NmRuleNational", f"{_NM}/rule_reason_pct/national_not_in_oa", ".0f"),
    ("NmAgreeClaude", f"{_NM}/rule_vs_labeller_agreement_pct/claude", ".0f"),
    ("NmAgreeGrok", f"{_NM}/rule_vs_labeller_agreement_pct/grok", ".0f"),
    ("NmLabelledGrok", f"{_NM}/labelled/grok", "d"),
    ("NmPairItemsCG", f"{_NM}/pairwise/claude~grok/items", "d"),
    ("NmAgreeCodex", f"{_NM}/rule_vs_labeller_agreement_pct/codex", ".0f"),
    ("NmCodexOther", f"{_NM}/label_shares_pct/codex/other", ".0f"),
    ("NmPairCG", f"{_NM}/pairwise/claude~grok/agreement_pct", ".0f"),
    ("NmKappaCG", f"{_NM}/pairwise/claude~grok/kappa", ".2f"),
]


def conditional(summary: Dict[str, Any], exact: Optional[Dict[str, float]] = None) -> List[Tuple[str, str]]:
    """(macro, value) for the conditional macros whose value exists; ``exact``: shares recomputed from counts."""
    out = []
    for name, path, spec in CONDITIONAL_MACROS:
        try:
            value = get(summary, path)
        except (KeyError, IndexError, TypeError):
            continue
        if value is not None:
            out.append((name, half_up(exact[name]) if exact and name in exact and spec == ".0f"
                        else fmt(value, spec)))
    for name, value in summary.get("hibit", {}).get("macros", {}).items():      # national YOK records of HIBIT
        if not (name.startswith("Hb") and name.isascii() and name.isalpha()
                and type(value) in (int, float) and 0 <= value < float("inf")):
            raise ValueError("Invalid HIBIT aggregate")
        out.append((name, str(value)))
    return out


# The human panel (BIB revision, editor's comments 1-3; results/<label>/panel/panel.json from mbt.panel):
# (macro, task, path inside the task, format). A task's macros are written only once at least two annotators
# finished half of it, and each only when its value exists, so the text cannot cite a panel figure too early.
PANEL_MIN_ANNOTATORS = 2
PANEL_MACROS: List[Tuple[str, str, str, str]] = [
    ("PanelBioAnnotators", "bio", "annotators", "d"), ("PanelBioItems", "bio", "items_all_labelled", "d"),
    ("PanelBioAgree", "bio", "mean_pairwise_agreement_pct", ".0f"),
    ("PanelBioKappa", "bio", "mean_pairwise_kappa", ".2f"), ("PanelBioFleiss", "bio", "fleiss_kappa", ".2f"),
    ("PanelBioGwet", "bio", "mean_pairwise_ac1", ".2f"), ("PanelBioLlmGwet", "bio", "vs_llm_majority/ac1", ".2f"),
    ("PanelBioDecided", "bio", "decided", "d"), ("PanelBioPrecision", "bio", "catalogue_precision_pct", ".0f"),
    ("PanelBioSplit", "bio", "undecided", "d"),
    ("PanelBioPrecisionLow", "bio", "catalogue_precision_bounds_pct/split_as_no", ".0f"),
    ("PanelBioPrecisionHigh", "bio", "catalogue_precision_bounds_pct/split_as_yes", ".0f"),
    ("PanelBioLlmItems", "bio", "vs_llm_majority/items", "d"),
    ("PanelBioLlmAgree", "bio", "vs_llm_majority/agreement_pct", ".0f"),
    ("PanelBioLlmKappa", "bio", "vs_llm_majority/kappa", ".2f"),
    ("PanelAreaAnnotators", "areas", "annotators", "d"), ("PanelAreaItems", "areas", "items_all_labelled", "d"),
    ("PanelAreaJaccard", "areas", "mean_pairwise_jaccard", ".2f"),
    ("PanelAreaKappa", "areas", "mean_pairwise_area_kappa", ".2f"),
    ("PanelAreaPerMember", "areas", "consensus_areas_per_member", ".1f"),
    ("PanelAreaModelP", "areas", "model_vs_consensus/precision", ".2f"),
    ("PanelAreaModelR", "areas", "model_vs_consensus/recall", ".2f"),
    ("PanelAreaModelF", "areas", "model_vs_consensus/f1", ".2f"),
    ("PanelAreaModelJaccard", "areas", "model_vs_consensus/mean_jaccard", ".2f"),
    ("PanelAreaCommon", "areas", "common_area_items", "d"), ("PanelAreaSame", "areas", "same_areas_items", "d"),
    ("PanelAreaModelFLow", "areas", "model_vs_annotator_f1/min", ".2f"),
    ("PanelAreaModelFHigh", "areas", "model_vs_annotator_f1/max", ".2f"),
    ("PanelAreaModelAny", "areas", "model_labels_chosen_pct/any", ".0f"),
    ("PanelAreaModelAll", "areas", "model_labels_chosen_pct/all", ".0f"),
    ("PanelIdAnnotators", "identity", "annotators", "d"), ("PanelIdItems", "identity", "items_all_labelled", "d"),
    ("PanelIdAgree", "identity", "mean_pairwise_agreement_pct", ".0f"),
    ("PanelIdKappa", "identity", "mean_pairwise_kappa", ".2f"), ("PanelIdFleiss", "identity", "fleiss_kappa", ".2f"),
    ("PanelIdGwet", "identity", "mean_pairwise_ac1", ".2f"),
    ("PanelIdDecided", "identity", "decided", "d"), ("PanelIdCorrect", "identity", "consensus_correct_pct", ".0f"),
    ("PanelIdWrong", "identity", "consensus/wrong", "d"), ("PanelIdMixed", "identity", "consensus/mixed", "d"),
    ("PanelNmAnnotators", "nonmatch", "annotators", "d"), ("PanelNmWorks", "nonmatch", "items_all_labelled", "d"),
    ("PanelNmAgree", "nonmatch", "mean_pairwise_agreement_pct", ".0f"),
    ("PanelNmKappa", "nonmatch", "mean_pairwise_kappa", ".2f"), ("PanelNmFleiss", "nonmatch", "fleiss_kappa", ".2f"),
    ("PanelNmGwet", "nonmatch", "mean_pairwise_ac1", ".2f"),
    ("PanelNmDecided", "nonmatch", "decided", "d"),
    ("PanelNmNational", "nonmatch", "consensus_reason_pct/national_not_in_oa", ".0f"),
    ("PanelNmOtherAuthor", "nonmatch", "consensus_reason_pct/oa_other_author", ".0f"),
    ("PanelNmMissing", "nonmatch", "consensus_reason_pct/oa_author_missing", ".0f"),
    ("PanelNmType", "nonmatch", "consensus_reason_pct/type_not_covered", ".0f"),
    ("PanelNmRecord", "nonmatch", "consensus_reason_pct/yok_record_error", ".0f"),
    ("PanelNmSame", "nonmatch", "consensus_reason_pct/title_mismatch_same", ".0f"),
    ("PanelNmOther", "nonmatch", "consensus_reason_pct/other", ".0f"),
    ("PanelNmClaude", "nonmatch", "models_vs_consensus/claude/agreement_pct", ".0f"),
    ("PanelNmCodex", "nonmatch", "models_vs_consensus/codex/agreement_pct", ".0f"),
    ("PanelNmGrok", "nonmatch", "models_vs_consensus/grok/agreement_pct", ".0f"),
    ("PanelNmModelMajority", "nonmatch", "model_majority_vs_consensus/agreement_pct", ".0f"),
    ("PanelNmCompared", "nonmatch", "model_majority_vs_consensus/items", "d"),
]


def panel(summary: Dict[str, Any]) -> List[Tuple[str, str]]:
    """(macro, value) for the human panel's tasks that at least two annotators finished."""
    out = []
    for name, task, path, spec in PANEL_MACROS:
        part = (summary.get("panel") or {}).get(task) or {}
        if (part.get("annotators") or 0) < PANEL_MIN_ANNOTATORS:
            continue
        try:
            value = get(part, path)
        except (KeyError, IndexError, TypeError):
            continue
        if value is not None:
            out.append((name, fmt(value, spec)))
    return out


# Macros read from result CSVs: (macro, csv path, key column, key value, value column, format).
CSV_MACROS: List[Tuple[str, str, str, str, str, str]] = [
    ("RankProfessor", "census/rank.csv", "value", "Professor", "pct", ".0f"),
    ("RankAssociate", "census/rank.csv", "value", "Associate professor", "pct", ".0f"),
    ("RankAssistant", "census/rank.csv", "value", "Assistant professor", "pct", ".0f"),
    ("RankResearchAssistant", "census/rank.csv", "value", "Research assistant", "pct", ".0f"),
    ("RankLecturer", "census/rank.csv", "value", "Lecturer", "pct", ".0f"),
    ("RegionAegean", "census/region.csv", "value", "TR3 Aegean", "pct", ".0f"),
    ("RegionWestAnatolia", "census/region.csv", "value", "TR5 West Anatolia", "pct", ".0f"),
    ("RegionEastMarmara", "census/region.csv", "value", "TR4 East Marmara", "pct", ".0f"),
    ("RegionSoutheast", "census/region.csv", "value", "TRC Southeast Anatolia", "pct", ".0f"),
    ("RegionEastBlackSea", "census/region.csv", "value", "TR9 East Black Sea", "pct", ".0f"),
    ("UniAgeOld", "census/university_age.csv", "value", "Before 1982", "pct", ".0f"),
    ("UniAgeMiddle", "census/university_age.csv", "value", "1982-2005", "pct", ".0f"),
    ("OaGold", "international/open_access.csv", "oa_status", "gold", "pct", ".0f"),
    ("OaGreen", "international/open_access.csv", "oa_status", "green", "pct", ".0f"),
    ("OaClosed", "international/open_access.csv", "oa_status", "closed", "pct", ".0f"),
    ("OaHybrid", "international/open_access.csv", "oa_status", "hybrid", "pct", ".0f"),
    ("OaBronze", "international/open_access.csv", "oa_status", "bronze", "pct", ".0f"),
    ("OaDiamond", "international/open_access.csv", "oa_status", "diamond", "pct", ".0f"),
    ("RetIntlMeanReturnee", "training/returnees.csv", "indicator", "international_share", "returnees_mean", "pct"),
    ("RetIntlMeanDomestic", "training/returnees.csv", "indicator", "international_share", "domestic_mean", "pct"),
    ("RetTopTenMeanReturnee", "training/returnees.csv", "indicator", "top10_share", "returnees_mean", "pct"),
    ("RetTopTenMeanDomestic", "training/returnees.csv", "indicator", "top10_share", "domestic_mean", "pct"),
    ("RetTopTenP", "training/returnees.csv", "indicator", "top10_share", "mannwhitney_p", ".2f"),
    ("RetBetweennessP", "training/returnees.csv", "indicator", "betweenness", "mannwhitney_p", ".3f"),
    ("RetFwciP", "training/returnees.csv", "indicator", "log_mean_fwci", "mannwhitney_p", ".3f"),
    ("CultureOther", "census/culture.csv", "value", "Other", "pct", ".0f"),
    ("CultureOtherN", "census/culture.csv", "value", "Other", "n", ".0f"),
    ("PhdDomesticShare", "census/phd_origin.csv", "value", "T\u00fcrkiye", "pct", ".0f"),
]

# Step 58: analyses added from the professor's plan (core-periphery, rising stars, selection).
MACROS += [
    ("HoldTheses", "census/holdings/supervised_theses", ",d"),
    ("HoldDoctoral", "census/holdings/doctoral_theses", "d"),
    ("HoldThesesMembers", "census/holdings/members_with_theses", "d"),
    ("HoldProjects", "census/holdings/projects", ",d"),
    ("HoldProjectsMembers", "census/holdings/members_with_projects", "d"),
    ("HoldPatents", "census/holdings/patents", "d"),
    ("HoldPatentsMembers", "census/holdings/members_with_patents", "d"),
    ("ScoreAssortativity", "network/homophily/score/assortativity", ".2f"),
    ("DegreeAssortativity", "network/homophily/degree/assortativity", ".2f"),
    ("CpCoreSize", "network/core_periphery/core_size", "d"),
    ("CpCoreShare", "network/core_periphery/core_share_pct", ".0f"),
    ("CpRho", "network/core_periphery/rho", ".2f"),
    ("CpRhoRandom", "network/core_periphery/rho_random_mean", ".2f"),
    ("CpRhoRandomMax", "network/core_periphery/rho_random_max", ".2f"),
    ("CpP", "network/core_periphery/p_random_ge", ".2f"),
    ("CpNRandom", "network/core_periphery/n_random", "d"),
    ("RisingN", "impact/rising_star_detail/rising_stars", "d"),
    ("RisingInLcc", "impact/rising_star_detail/rising_in_lcc", "d"),
    ("RisingFisherP", "impact/rising_star_detail/fisher_p", ".2f"),
    ("RisingDegreeP", "impact/rising_star_detail/log_degree[1]", ".2f"),
    ("RisingBetweenP", "impact/rising_star_detail/betweenness_z[1]", ".2f"),
    ("SelMatched", "identity/matched_vs_unmatched/matched", "d"),
    ("SelUnmatched", "identity/matched_vs_unmatched/unmatched", "d"),
    ("SelScoreMatched", "identity/matched_vs_unmatched/median_score_matched", ".0f"),
    ("SelScoreUnmatched", "identity/matched_vs_unmatched/median_score_unmatched", ".0f"),
    ("SelScoreP", "identity/matched_vs_unmatched/score_mannwhitney_p", ".2f"),
    ("SelProfMatched", "identity/matched_vs_unmatched/professor_matched_pct", ".0f"),
    ("SelProfUnmatched", "identity/matched_vs_unmatched/professor_unmatched_pct", ".0f"),
    ("SelCompMatched", "identity/matched_vs_unmatched/computational_matched_pct", ".0f"),
    ("SelCompUnmatched", "identity/matched_vs_unmatched/computational_unmatched_pct", ".0f"),
    ("SelStateMatched", "identity/matched_vs_unmatched/state_matched_pct", ".0f"),
    ("SelStateUnmatched", "identity/matched_vs_unmatched/state_unmatched_pct", ".0f"),
]

# Further summary paths for the expansion.
MACROS += [
    ("AttachRhoFirst", "temporal/attachment[0]/spearman_degree_vs_new_ties", ".2f"),
    ("AttachRhoLast", "temporal/attachment[3]/spearman_degree_vs_new_ties", ".2f"),
    ("ActiveFirst", "temporal/windows[0]/active_members", "d"),
    ("ActiveLast", "temporal/windows[4]/active_members", "d"),
    ("TiesFirst", "temporal/windows[0]/ties", "d"),
    ("TiesLast", "temporal/windows[4]/ties", "d"),
    ("ImpactLccFwci", "impact/log_mean_fwci/in_lcc[0]", ".2f"),
    ("ImpactLccFwciP", "impact/log_mean_fwci/in_lcc[3]", ".2f"),
    ("OaWorks", "international/works", ",d"),
    ("BrokerDegree", "network/brokers/broker_median_degree", ".1f"),
    ("OthersDegree", "network/brokers/others_median_degree", ".1f"),
    ("NToolsData", "tools/by_type/Dataset / benchmark", "d"),
    ("MinScore", "provenance/scoring_config/min_score", "d"),
    ("WField", "provenance/scoring_config/w_field", "d"),
    ("WArticle", "provenance/scoring_config/w_article", "d"),
    ("WProc", "provenance/scoring_config/w_proceedings", "d"),
    ("WPatent", "provenance/scoring_config/w_patent", "d"),
    ("WThesis", "provenance/scoring_config/w_thesis", "d"),
    ("QOne", "provenance/scoring_config/q1_mult", ".0f"),
    ("QTwo", "provenance/scoring_config/q2_mult", ".0f"),
    ("QThree", "provenance/scoring_config/q3_mult", ".0f"),
    ("QFour", "provenance/scoring_config/q4_mult", ".0f"),
]


# Further CSV cells for the extended review text.
CSV_MACROS += [
    ("PartnerUS", "international/partner_countries.csv", "country", "US", "pct_of_works_with_countries", ".0f"),
    ("PartnerCA", "international/partner_countries.csv", "country", "CA", "pct_of_works_with_countries", ".0f"),
    ("PartnerGB", "international/partner_countries.csv", "country", "GB", "pct_of_works_with_countries", ".0f"),
    ("PartnerDE", "international/partner_countries.csv", "country", "DE", "pct_of_works_with_countries", ".0f"),
    ("PhdGB", "training/phd_countries.csv", "country", "GB", "n", ".0f"),
    ("PhdDE", "training/phd_countries.csv", "country", "DE", "n", ".0f"),
    ("AreaMultiOmics", "topics/areas.csv", "area", "Multi-omics integration", "pct_of_labelled", ".0f"),
    ("AreaStructural", "topics/areas.csv", "area", "Structural bioinformatics", "pct_of_labelled", ".0f"),
    ("AreaCancer", "topics/areas.csv", "area", "Cancer genomics / bioinformatics", "pct_of_labelled", ".0f"),
    ("AreaSingleCell", "topics/areas.csv", "area", "Single-cell genomics", "pct_of_labelled", ".0f"),
    ("AreaMetagenomics", "topics/areas.csv", "area", "Metagenomics & Microbiome analysis", "pct_of_labelled", ".0f"),
    ("AreaTranscriptomics", "topics/areas.csv", "area", "Transcriptomics", "pct_of_labelled", ".0f"),
    ("WinDegreeFirst", "temporal/windows.csv", "window", "2001-2005", "mean_degree", ".2f"),
    ("WinDegreeLast", "temporal/windows.csv", "window", "2021-2025", "mean_degree", ".2f"),
    ("WinClusteringFirst", "temporal/windows.csv", "window", "2001-2005", "clustering", ".2f"),
    ("WinClusteringLast", "temporal/windows.csv", "window", "2021-2025", "clustering", ".2f"),
    ("WinLccFirst", "temporal/windows.csv", "window", "2001-2005", "lcc_share_pct", ".0f"),
    ("WinLccLast", "temporal/windows.csv", "window", "2021-2025", "lcc_share_pct", ".0f"),
    ("EntrantsNewUniA", "temporal/windows.csv", "window", "2006-2010", "entrants_new_university_pct", ".0f"),
    ("EntrantsNewUniB", "temporal/windows.csv", "window", "2011-2015", "entrants_new_university_pct", ".0f"),
    ("EntrantsNewUniC", "temporal/windows.csv", "window", "2016-2020", "entrants_new_university_pct", ".0f"),
    ("DegreeOne", "network/degree_distribution.csv", "degree", "1", "count", ".0f"),
    ("DegreeTwo", "network/degree_distribution.csv", "degree", "2", "count", ".0f"),
    ("GenderIntlFemale", "gender/indicators.csv", "indicator", "international_share", "female_mean", "pct"),
    ("GenderIntlMale", "gender/indicators.csv", "indicator", "international_share", "male_mean", "pct"),
    ("GenderIntlP", "gender/indicators.csv", "indicator", "international_share", "mannwhitney_p", ".2f"),
    ("GenderFwciP", "gender/indicators.csv", "indicator", "log_mean_fwci", "mannwhitney_p", ".2f"),
    ("LpAucCommon", "linkpred/evaluation.csv", "model", "common_neighbours", "roc_auc", ".2f"),
    ("LpAucBoost", "linkpred/evaluation.csv", "model", "gradient_boosting", "roc_auc", ".2f"),
    ("LpAucPrefAttach", "linkpred/evaluation.csv", "model", "pref_attachment", "roc_auc", ".2f"),
    ("SensComponentsTwoFifty", "sensitivity/variants.csv", "variant", "min_score_250", "components", ".0f"),
    ("SensLccTwoFifty", "sensitivity/variants.csv", "variant", "min_score_250", "lcc_share_pct", ".0f"),
    ("SensMembersTwoFifty", "sensitivity/variants.csv", "variant", "min_score_250", "members", ".0f"),
    ("SensComponentsThreeHundred", "sensitivity/variants.csv", "variant", "min_score_300", "components", ".0f"),
    ("SensLccThreeHundred", "sensitivity/variants.csv", "variant", "min_score_300", "lcc_share_pct", ".0f"),
    ("SensComponentsFourHundred", "sensitivity/variants.csv", "variant", "min_score_400", "components", ".0f"),
    ("SensIsolatesBase", "sensitivity/variants.csv", "variant", "baseline", "isolates_pct", ".0f"),
    ("SensIsolatesFourHundred", "sensitivity/variants.csv", "variant", "min_score_400", "isolates_pct", ".0f"),
    ("SensIntlBase", "sensitivity/variants.csv", "variant", "baseline", "international_works_pct", ".0f"),
    ("SensIntlFourHundred", "sensitivity/variants.csv", "variant", "min_score_400", "international_works_pct", ".0f"),
    ("SensIsolatesRule", "sensitivity/variants.csv", "variant", "article_10pct_rule", "isolates_pct", ".0f"),
]


def _rows(results: Path, rel: str) -> List[Dict[str, str]]:
    import csv
    with (results / rel).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


TR_LATEX = {"\u00dc": '\\"U', "\u00fc": '\\"u', "\u00d6": '\\"O', "\u00f6": '\\"o', "\u00c7": "\\c{C}",
            "\u00e7": "\\c{c}", "\u015e": "\\c{S}", "\u015f": "\\c{s}", "\u011e": "\\u{G}", "\u011f": "\\u{g}",
            "\u0130": "\\.I", "\u0131": "\\i{}", "&": "\\&"}


def latex_text(text: str) -> str:
    return "".join(TR_LATEX.get(ch, ch) for ch in text)


def uni_en(name: str) -> str:
    """English name of a Turkish university, LaTeX-escaped ("MARMARA \u00dcN\u0130VERS\u0130TES\u0130" -> "Marmara University")."""
    from .institutions import english_university

    return latex_text(english_university(name))


def emph_list(items: List[str]) -> str:
    """Italic names joined as an English list ("\\emph{A}, \\emph{B} and \\emph{C}")."""
    items = ["\\emph{" + s + "}" for s in items]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else 0.0


def derived_values(results: Path) -> Dict[str, Any]:
    """Values aggregated over result CSVs (sums, shares, top entries) for the review text."""
    v: Dict[str, Any] = {}
    out = _rows(results, "census/bio_output_by_year.csv")
    art = {int(r["year"]): int(r["article"]) for r in out}
    proc = {int(r["year"]): int(r["proceedings"]) for r in out}
    v["OutArticles"], v["OutProceedings"] = sum(art.values()), sum(proc.values())
    v["OutProcShare"] = _pct(v["OutProceedings"], v["OutArticles"] + v["OutProceedings"])
    v["OutArtEarly"] = sum(n for y, n in art.items() if 2011 <= y <= 2015)
    v["OutArtLate"] = sum(n for y, n in art.items() if 2021 <= y <= 2025)
    v["OutProcPeakYear"] = max(proc, key=lambda y: (proc[y], -y))
    for tag, lo, hi in (("Mid", 2015, 2019), ("Late", 2021, 2025)):
        a = sum(n for y, n in art.items() if lo <= y <= hi)
        c = sum(n for y, n in proc.items() if lo <= y <= hi)
        v["OutProcShare" + tag] = _pct(c, a + c)

    cooc = sorted(_rows(results, "topics/area_cooccurrence.csv"), key=lambda r: -int(r["members"]))
    for tag, r in (("First", cooc[0]), ("Second", cooc[1])):
        v["Cooc" + tag + "A"], v["Cooc" + tag + "B"] = latex_text(r["area_a"]), latex_text(r["area_b"])
        v["Cooc" + tag + "N"] = int(r["members"])

    ranks = ["Professor", "Associate professor", "Assistant professor", "Lecturer", "Research assistant"]
    dept = {r["dept_category"]: r for r in _rows(results, "census/department_by_rank.csv")}
    for tag, name in (("MolBio", "Molecular biology, genetics & biology"), ("CS", "Computer science & informatics"),
                      ("Bioeng", "Bioengineering & biotechnology"), ("Med", "Medicine & pharmacy")):
        row = dept[name]
        v["ProfShare" + tag] = _pct(float(row["Professor"]), sum(float(row[k]) for k in ranks))

    dom = sorted(_rows(results, "training/phd_universities_tr.csv"), key=lambda r: -int(r["n"]))
    for tag, r in zip(("One", "Two", "Three"), dom):
        v["PhdDom" + tag], v["PhdDom" + tag + "N"] = uni_en(r["university"]), int(r["n"])

    funders = _rows(results, "layers/project_funders.csv")
    fund = {r["funder"]: int(r["projects"]) for r in funders}
    total = sum(fund.values())
    v["FundTotal"] = total
    for tag, name in (("Bap", "University (BAP)"), ("Tubitak", "TUBITAK"), ("Intl", "International / EU"),
                      ("Tuseb", "TUSEB")):
        v["Fund" + tag] = _pct(fund.get(name, 0), total)
    v["FundTusebN"] = fund.get("TUSEB", 0)
    v["FundTusebMembers"] = next((int(r["members"]) for r in funders if r["funder"] == "TUSEB"), 0)

    prof = {}
    for r in _rows(results, "network/broker_profile.csv"):
        prof[(r["attribute"], r["group"], r["value"])] = float(r["pct"])
    for tag, group in (("Broker", "brokers"), ("Others", "others")):
        v[tag + "ProfShare"] = prof.get(("rank", group, "Professor"), 0.0)
        v[tag + "IstanbulShare"] = prof.get(("region", group, "TR1 Istanbul"), 0.0)

    fam = max(_rows(results, "training/families.csv"), key=lambda r: int(r["family_size"]))
    v["LargestFamilyUnis"] = int(fam["universities"])

    comps = sorted((int(r["size"]) for r in _rows(results, "network/components.csv")
                    for _ in range(int(r["count"]))), reverse=True)
    v["SecondComponent"] = comps[1] if len(comps) > 1 else 0
    v["SmallComponents"] = sum(1 for s in comps[1:] if s >= 2)

    tools = _rows(results, "tools/tools_table.csv")
    years = sorted(int(r["year"]) for r in tools)
    cites = sorted(int(r["citations"] or 0) for r in tools)
    venues = [r["venue"] for r in tools]
    v["ToolsFirstYear"] = years[0]
    v["ToolsSinceTwentySixteen"] = sum(1 for y in years if y >= 2016)
    v["ToolsMedianCitations"] = cites[len(cites) // 2]
    v["ToolsVenueBioinformatics"] = venues.count("Bioinformatics")
    v["ToolsVenueNar"] = venues.count("Nucleic Acids Research")
    v["ToolsVenueBmc"] = venues.count("BMC Bioinformatics")

    profiles = _rows(results, "topics/university_area_profiles.csv")
    lead = []                                   # labels at the top of each profile; ties count for each label
    for r in profiles:
        top = max(float(r[a]) for a in r if a != "university")
        lead += [a for a in r if a != "university" and float(r[a]) == top]
    v["UniProfiles"] = len(profiles)
    v["UniLeadSystems"] = lead.count("Systems biology & Network biology")
    v["UniLeadStructural"] = lead.count("Structural bioinformatics")
    v["UniLeadOmics"] = lead.count("Multi-omics integration")
    v["UniLeadPharma"] = lead.count("Pharmacogenomics & Drug discovery")

    stable = sorted((r for r in _rows(results, "topics/rca_community_vs_turkiye.csv") if r["stable"] == "True"),
                    key=lambda r: (-float(r["rca"]), r["name"]))
    top = stable[0]
    v["RcaTopName"] = latex_text(top["name"].replace("\u2019", "'"))
    v["RcaTopValue"] = float(top["rca"])
    v["RcaTopShare"] = float(top["share_pct"])
    v["RcaTopBase"] = float(top["baseline_share_pct"])
    names = [latex_text(r["name"].replace("\u2019", "'")) for r in stable]
    v["RcaHighList"] = emph_list(names[1:6])
    v["RcaLowList"] = emph_list(names[::-1][:4])
    v["RcaLowValue"] = float(stable[-1]["rca"])
    world = sorted((r for r in _rows(results, "topics/rca_community_vs_world.csv") if r["stable"] == "True"),
                   key=lambda r: (-float(r["rca"]), r["name"]))
    v["RcaWorldTopList"] = emph_list([latex_text(r["name"].replace("\u2019", "'")) for r in world[:3]])

    # University network: disparity backbone (as in Fig. 3) and the best-connected universities.
    import networkx as nx

    from .universities import disparity_backbone

    unis = {r["university"]: r for r in _rows(results, "universities/universities.csv")}
    g = nx.Graph()
    g.add_nodes_from(unis)
    for r in _rows(results, "universities/university_edges.csv"):
        g.add_edge(r["university_a"], r["university_b"], weight=int(r["weight"]))
    bb = disparity_backbone(g)
    edges = list(bb.edges())
    city = {u: r["city"] for u, r in unis.items()}
    v["UniBackboneNodes"] = sum(1 for u in bb if bb.degree(u) > 0)
    v["UniBackboneCities"] = len({city[u] for e in edges for u in e})
    v["UniBackboneIstanbul"] = sum(1 for a, b in edges if "\u0130stanbul" in (city[a], city[b]))
    v["UniBackboneSameCity"] = sum(1 for a, b in edges if city[a] == city[b])
    v["UniBackboneWeight"] = _pct(sum(d["weight"] for *_, d in bb.edges(data=True)),
                                  sum(d["weight"] for *_, d in g.edges(data=True)))
    v["UniLinked"] = sum(1 for u in g if g.degree(u) > 0)
    hubs = sorted((u for u in g if int(unis[u]["members"]) >= 5),
                  key=lambda u: (-g.degree(u), -int(unis[u]["members"]), u))
    for tag, u in zip(("One", "Two", "Three"), hubs):
        v["UniHub" + tag], v["UniHub" + tag + "Deg"] = uni_en(u), str(g.degree(u))
    if len(hubs) > 3:   # Step 167: universities level with the third are named with it ("14 each")
        third = [u for u in hubs[2:] if g.degree(u) == g.degree(hubs[2])]
        if len(third) > 1:
            names = [uni_en(u) for u in third]
            v["UniHubThree"] = ", ".join(names[:-1]) + " and " + names[-1]
            v["UniHubThreeDeg"] = f"{g.degree(hubs[2])} each"

    by_year = _rows(results, "international/by_year.csv")
    for tag, lo, hi in (("Early", 2011, 2015), ("Late", 2021, 2025)):
        rows = [r for r in by_year if lo <= int(r["year"]) <= hi]
        works = sum(int(r["works"]) for r in rows)
        v["OaShare" + tag] = _pct(sum(int(r["works"]) * float(r["oa_pct"]) / 100 for r in rows), works)

    # Step 58: protein structure prediction before and after AlphaFold 2 (2021).
    em = _rows(results, "topics/emerging.csv")
    for tag, lo, hi in (("Pre", 2016, 2020), ("Post", 2021, 2025)):
        rows = [r for r in em if lo <= int(r["year"]) <= hi]
        total = sum(int(r["works"]) for r in rows)
        v["Struct" + tag + "Works"] = sum(int(r["Protein structure prediction"]) for r in rows)
        v["Struct" + tag] = _pct(v["Struct" + tag + "Works"], total)
        if rows and "Structural biology" in rows[0]:
            v["StructBroad" + tag] = _pct(sum(int(r["Structural biology"]) for r in rows), total)

    # Step 58: FWCI by co-author degree group (aggregates of at least three members).
    groups = {(r["degree_group"], r["in_lcc"]): r for r in _rows(results, "impact/position_groups.csv")}
    v["PosIsolatedFwci"] = float(groups[("0", "0")]["median_fwci"])
    v["PosIsolatedN"] = int(groups[("0", "0")]["members"])
    v["PosHubFwci"] = float(groups[("6+", "1")]["median_fwci"])
    v["PosHubN"] = int(groups[("6+", "1")]["members"])

    # Step 58: sub-field shares by department culture (largest gaps between cultures).
    prof = {r["area"]: r for r in _rows(results, "topics/culture_area_profiles.csv")}
    for tag, area in (("Struct", "Structural bioinformatics"), ("Cancer", "Cancer genomics / bioinformatics"),
                      ("Comp", "Comparative genomics"), ("Omics", "Multi-omics integration")):
        v["Cult" + tag + "Comp"] = float(prof[area]["Computational"])
        v["Cult" + tag + "Life"] = float(prof[area]["Life sciences & medicine"])
        v["Cult" + tag + "Hybrid"] = float(prof[area]["Hybrid"])
    return v


# (macro, format) for derived_values(); names are the keys.
DERIVED_MACROS: List[Tuple[str, str]] = [
    ("OutArticles", ",d"), ("OutProceedings", "d"), ("OutProcShare", ".0f"), ("OutArtEarly", "d"),
    ("OutArtLate", "d"), ("OutProcPeakYear", "d"),
    ("OutProcShareMid", ".0f"), ("OutProcShareLate", ".0f"),
    ("CoocFirstA", "s"), ("CoocFirstB", "s"), ("CoocFirstN", "d"),
    ("CoocSecondA", "s"), ("CoocSecondB", "s"), ("CoocSecondN", "d"),
    ("ProfShareMolBio", ".0f"), ("ProfShareCS", ".0f"), ("ProfShareBioeng", ".0f"), ("ProfShareMed", ".0f"),
    ("PhdDomOne", "s"), ("PhdDomOneN", "d"), ("PhdDomTwo", "s"), ("PhdDomTwoN", "d"),
    ("PhdDomThree", "s"), ("PhdDomThreeN", "d"),
    ("FundTotal", ",d"), ("FundBap", ".0f"), ("FundTubitak", ".0f"), ("FundIntl", ".0f"),
    ("FundTuseb", ".1f"), ("FundTusebN", "d"), ("FundTusebMembers", "d"),
    ("BrokerProfShare", ".0f"), ("OthersProfShare", ".0f"), ("BrokerIstanbulShare", ".0f"),
    ("OthersIstanbulShare", ".0f"), ("LargestFamilyUnis", "d"), ("SecondComponent", "d"), ("SmallComponents", "d"),
    ("ToolsFirstYear", "d"), ("ToolsSinceTwentySixteen", "d"), ("ToolsMedianCitations", "d"),
    ("ToolsVenueBioinformatics", "d"), ("ToolsVenueNar", "d"), ("ToolsVenueBmc", "d"),
    ("UniProfiles", "d"), ("UniLeadSystems", "d"), ("UniLeadStructural", "d"), ("UniLeadOmics", "d"), ("UniLeadPharma", "d"),
    ("RcaTopName", "s"), ("RcaTopValue", ".0f"), ("RcaTopShare", ".0f"), ("RcaTopBase", ".2f"),
    ("RcaHighList", "s"), ("RcaLowList", "s"), ("RcaLowValue", ".2f"), ("RcaWorldTopList", "s"),
    ("UniBackboneNodes", "d"), ("UniBackboneCities", "d"), ("UniBackboneIstanbul", "d"),
    ("UniBackboneSameCity", "d"), ("UniBackboneWeight", ".0f"), ("UniLinked", "d"),
    ("UniHubOne", "s"), ("UniHubOneDeg", "s"), ("UniHubTwo", "s"), ("UniHubTwoDeg", "s"),
    ("UniHubThree", "s"), ("UniHubThreeDeg", "s"),
    ("OaShareEarly", ".0f"), ("OaShareLate", ".0f"),
    ("StructPre", ".1f"), ("StructPost", ".1f"), ("StructPreWorks", "d"), ("StructPostWorks", "d"),
    ("StructBroadPre", ".1f"), ("StructBroadPost", ".1f"),
    ("PosIsolatedFwci", ".2f"), ("PosIsolatedN", "d"), ("PosHubFwci", ".2f"), ("PosHubN", "d"),
    ("CultStructComp", ".0f"), ("CultStructLife", ".0f"), ("CultStructHybrid", ".0f"),
    ("CultCancerComp", ".0f"), ("CultCancerLife", ".0f"), ("CultCancerHybrid", ".0f"),
    ("CultCompComp", ".0f"), ("CultCompLife", ".0f"), ("CultCompHybrid", ".0f"),
    ("CultOmicsComp", ".0f"), ("CultOmicsLife", ".0f"), ("CultOmicsHybrid", ".0f"),
]


def csv_value(results: Path, rel: str, key_col: str, key: str, col: str):
    import csv
    with (results / rel).open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row[key_col] == key:
                return float(row[col])
    raise KeyError(f"{rel}:{key}")


def get(summary: Dict[str, Any], path: str) -> Any:
    node: Any = summary
    for part in re.split(r"(?<! )/(?! )", path):     # "a / b" inside a key is not a separator
        idx = None
        if part.endswith("]") and "[" in part:
            part, idx = part[:-1].split("[")
        node = node[part]
        if idx is not None:
            node = node[int(idx)]
    return node


def half_up(value: Any) -> str:
    """A whole percent with halves rounded up (Python's format rounds 32.5 to 32 but 37.5 to 38)."""
    return str(Decimal(repr(float(value))).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def whole_pct(pct: Any, n: Any) -> str:
    """A one-decimal share of ``n`` items as a whole percent, rounded once from the count it stands for (Step 168,
    figure labels: 28.5% of 256 is 73/256 = 28.52% and prints 29). Below 1,000 items one count per tenth of a
    percent at most, so the count is certain; otherwise, or when no count fits, the stored share is rounded."""
    value = float(pct)
    try:
        if 0 < float(n) < 1000:
            exact = 100.0 * round(value * float(n) / 100.0) / float(n)
            value = exact if round(exact, 1) == round(value, 1) else value
    except (TypeError, ValueError):
        pass
    return half_up(value)


def _consistent(exact: float, stored: Any) -> Optional[float]:
    """``exact`` when it rounds to the stored one-decimal value, else None (then the stored value is used)."""
    try:
        return exact if round(exact, 1) == round(float(stored), 1) else None
    except (TypeError, ValueError):
        return None


NM_RULE = {"NmRuleType": "type_not_covered", "NmRuleOtherAuthor": "oa_other_author",
           "NmRuleSame": "title_mismatch_same", "NmRuleMissing": "oa_author_missing",
           "NmRuleRecord": "yok_record_error", "NmRuleNational": "national_not_in_oa"}

CULT_AREAS = (("Struct", "Structural bioinformatics"), ("Cancer", "Cancer genomics / bioinformatics"),
              ("Comp", "Comparative genomics"), ("Omics", "Multi-omics integration"))


def exact_shares(summary: Dict[str, Any], results: Optional[Path]) -> Dict[str, float]:
    """Whole-percent macros recomputed from counts (Step 167). The result files keep one decimal, so 48/88 = 54.55
    was stored as 54.5 and printed 54; recomputed, it prints 55. A recomputed share is used only when it agrees with
    the stored one-decimal value; the other macros keep the stored value."""
    out: Dict[str, float] = {}

    def put(name: str, part: Any, whole: Any, stored: Any) -> None:
        try:
            value = _consistent(_pct(float(part), float(whole)), stored)
        except (TypeError, ValueError):
            return
        if value is not None:
            out[name] = value

    tr = summary.get("training") or {}
    put("PhdUsShare", (tr.get("phd_abroad_countries") or {}).get("US"), tr.get("phd_abroad"),
        tr.get("phd_abroad_us_share_pct"))
    # Step 168: the rule's reasons are shares of the works it decided, which are all the works once every work
    # was looked up in OpenAlex (2026-12-03: 844 of 844). The counts follow from the one-decimal shares (below
    # 1,000 works one count per tenth of a percent); they must reproduce every share and add up to the works:
    # 190/844 = 22.51% prints 23.
    nm = summary.get("nonmatch") or {}
    shares, works = nm.get("rule_reason_pct") or {}, nm.get("works")
    try:
        counts = {k: round(float(v) * works / 100.0) for k, v in shares.items()} if works and works < 1000 else {}
    except (TypeError, ValueError):
        counts = {}
    if counts and sum(counts.values()) == works and all(
            round(100.0 * counts[k] / works, 1) == round(float(v), 1) for k, v in shares.items()):
        for name, key in NM_RULE.items():
            if key in counts:
                put(name, counts[key], works, shares[key])
    if results is None:
        return out

    def rows(rel: str) -> List[Dict[str, str]]:
        return _rows(results, rel) if (results / rel).exists() else []

    for r in rows("gender/by_rank.csv"):
        if r.get("rank") == "Professor":
            put("FemaleProfessor", r["female"], float(r["female"]) + float(r["male"]), r["female_pct"])
    rank = rows("census/rank.csv")
    for r in rank:
        if r["value"] == "Assistant professor":
            put("RankAssistant", r["n"], sum(float(x["n"]) for x in rank), r["pct"])
    labelled = (summary.get("topics") or {}).get("labelled_members")
    for r in rows("topics/areas.csv"):
        if r["area"] == "Multi-omics integration" and labelled:
            put("AreaMultiOmics", r["members"], labelled, r["pct_of_labelled"])
    culture_n = {r["value"]: float(r["n"]) for r in rows("census/culture.csv")}
    if labelled and labelled == sum(culture_n.values()):   # every member labelled: shares of each culture's members
        prof = {r["area"]: r for r in rows("topics/culture_area_profiles.csv")}
        for tag, area in CULT_AREAS:
            for suffix, col in (("Comp", "Computational"), ("Life", "Life sciences & medicine"), ("Hybrid", "Hybrid")):
                if area in prof and culture_n.get(col):
                    n = culture_n[col]
                    put("Cult" + tag + suffix, round(float(prof[area][col]) * n / 100.0), n, prof[area][col])
    return out


EXACT_DERIVED = ("ProfShareMolBio", "ProfShareCS", "ProfShareBioeng", "ProfShareMed")   # shares of counts


def fmt(value: Any, spec: str) -> str:
    if spec == "s":
        return str(value)
    if spec == "short":
        return str(value)[:7]
    if spec == "pp":                      # proportion difference -> percentage points
        return f"{100 * float(value):.0f}"
    if spec == "pct":                     # proportion -> percent
        return f"{100 * float(value):.0f}"
    if spec == "pct1":
        return f"{100 * float(value):.1f}"
    if spec == ",d":
        return f"{int(value):,}".replace(",", "{,}")
    return format(value, spec)


# Result files kept beside summary.json and read into it under these keys (when present).
EXTRA_RESULTS: Tuple[Tuple[str, str], ...] = (
    ("validation", "validation/scores.json"),
    ("performance", "portal/performance.json"),
    ("hand_check", "identity/hand_check.json"),   # the identity hand check (advisor 2026-11-11)
    ("hibit", "recall/hibit.json"),                # BIB revision: HIBIT contributions in national YOK records
    ("recall", "recall/recall_tr.json"),           # BIB revision: recall against the core venues and the RSG guide
    ("nonmatch", "nonmatch/summary.json"),         # BIB revision: why YOK works have no OpenAlex counterpart
    ("panel", "panel/panel.json"),                 # BIB revision: the human panel (mbt.panel)
)


def render(summary: Dict[str, Any], results: Optional[Path] = None) -> str:
    lines = [f"% Generated by mbt.numbers from summary.json ({summary['provenance']['label']}). Do not edit."]
    exact = exact_shares(summary, results)

    def show(name: str, value: Any, spec: str) -> str:
        if spec == ".0f" and name in exact:
            return half_up(exact[name])
        return fmt(value, spec)

    for name, path, spec in MACROS:
        lines.append(f"\\newcommand{{\\{name}}}{{{show(name, get(summary, path), spec)}}}")
    for name, path, spec in OPTIONAL_MACROS:
        try:
            value = fmt(get(summary, path), spec)
        except (KeyError, IndexError, TypeError):
            value = "??"
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    for name, value in conditional(summary, exact) + panel(summary):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    if "robustness" in summary:
        for name, path, spec in REVISION_MACROS:
            lines.append(f"\\newcommand{{\\{name}}}{{{fmt(get(summary, path), spec)}}}")
    if results is not None:
        for name, rel, key_col, key, col, spec in CSV_MACROS:
            lines.append("\\newcommand{\\" + name + "}{" + show(name, csv_value(results, rel, key_col, key, col), spec) + "}")
        values = derived_values(results)
        for name, spec in DERIVED_MACROS:
            value = half_up(values[name]) if name in EXACT_DERIVED and spec == ".0f" else show(name, values[name], spec)
            lines.append("\\newcommand{\\" + name + "}{" + value + "}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    summary = json.loads((args.results / "summary.json").read_text(encoding="utf-8"))
    for key, rel in EXTRA_RESULTS:
        extra = args.results / rel
        if extra.exists():
            summary[key] = json.loads(extra.read_text(encoding="utf-8"))
    args.out.write_text(render(summary, args.results), encoding="utf-8", newline="\n")
    revision = len(REVISION_MACROS) if "robustness" in summary else 0
    total = len(MACROS) + len(OPTIONAL_MACROS) + len(conditional(summary)) + len(panel(summary)) + revision + len(CSV_MACROS) + len(DERIVED_MACROS)
    print(f"{total} macros -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
