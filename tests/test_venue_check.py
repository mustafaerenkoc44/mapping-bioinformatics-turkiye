import pandas as pd
import pytest
from mbt.supplement import venue_coverage

def make(folder, bad=None):
    rows = pd.DataFrame(dict(venue=['X','Y'],works=[2,0],works_with_tr_affiliation=[2,0],
                             strict_academics=[1,0],catalogue=[1,0],recorded_not_catalogue=[0,0],not_recorded=[0,0]))
    global_counts = pd.DataFrame(dict(venue=['Y','X'],works=[15,21],works_with_tr_affiliation=[0,2]))
    if bad=='missing': global_counts=global_counts[1:]
    if bad=='duplicate': global_counts.loc[0,'venue']='X'
    if bad=='cross': global_counts.loc[1,'works_with_tr_affiliation']=0
    if bad=='negative': global_counts.loc[1,'works']=-1
    if bad=='individuals': rows.loc[0,'catalogue']=0
    if bad=='fraction': global_counts['works']=[1.2,21.]
    if bad=='excess': global_counts.loc[1,'works']=1
    if bad=='missing_count': rows.loc[0,'catalogue']=None
    global_counts.to_csv(folder/'core_venues_all.csv',index=False)
    rows.to_csv(folder/'core_venues_tr.csv',index=False)

def test_match_by_source(tmp_path):
    make(tmp_path)
    assert venue_coverage(tmp_path).values.tolist()==[['X',21,2,1,1,0,0],['Y',15,0,0,0,0,0]]

@pytest.mark.parametrize('bad',['missing','duplicate','cross','negative','individuals','fraction','excess','missing_count'])
def test_fail_closed(tmp_path,bad):
    make(tmp_path,bad)
    with pytest.raises(ValueError):venue_coverage(tmp_path)
