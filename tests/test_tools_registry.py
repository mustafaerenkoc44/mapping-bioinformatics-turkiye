from mbt import tools_registry as tr


def test_title_patterns():
    assert tr.NAMED.match("DeepGO: predicting protein functions")
    assert tr.NAMED.match("ProFAB - open protein functional annotation benchmark")
    assert not tr.NAMED.match("Genome analysis of a bacterium isolated from soil")
    assert tr.RESOURCE.search("A web server for miRNA target prediction")
    assert tr.RESOURCE.search("an R package for single-cell clustering")
    assert not tr.RESOURCE.search("Expression of genes in tumours")
