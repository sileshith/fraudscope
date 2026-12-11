import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fraudscope.config import load_config,resolve_serving
from fraudscope.explain import evidence_brief
from fraudscope.models import load_bundle
from fraudscope.metrics import capacity_queue,select_policy,evaluate,review_cost
from fraudscope.monitor import reference_profile,drift_report

ROOT=Path(__file__).resolve().parents[1]

def test_full_pipeline_artifacts(trained):
    root,df,x,r=trained
    for filename in ['model.joblib','model.json','metrics.json','selection.json','holdout_predictions.csv','portfolio.html','evaluation.png']:
        assert (root/filename).is_file()
    assert r['production_approved'] is False
    selection=json.loads((root/'selection.json').read_text())
    assert selection['test_used_for_selection'] is False
    assert r['test']['n']>1000
    assert 0<r['test']['average_precision']<=1
    assert r['policy']['validation_review_rate']<=.05

def test_serialization_and_unknown_categories(trained):
    root,df,x,r=trained;b=load_bundle(root/'model.joblib');a=b.predict(x.head(10));x2=x.head(10).copy();x2['product']='never_seen'
    assert np.isfinite(b.predict(x2)).all()
    assert np.allclose(a,load_bundle(root/'model.joblib').predict(x.head(10)))
    with pytest.raises(ValueError):b.predict(x.head().drop(columns=['product']))

def test_corrupt_model_rejected(trained,tmp_path):
    root=trained[0];p=tmp_path/'model.joblib';p.write_bytes((root/'model.joblib').read_bytes()+b'bad')
    p.with_suffix('.json').write_bytes((root/'model.json').read_bytes())
    with pytest.raises(ValueError,match='checksum'):load_bundle(p)

def test_cost_math():
    assert review_cost([1,0],[100,50],[1,1])==pytest.approx(31)
    assert review_cost([1,0],[100,50],[0,0])==100

def test_threshold_ties_and_capacity():
    p=select_policy([1]*10+[0]*90,[.5]*100,[100]*100,capacity=.05)
    assert p['threshold']>1 and p['validation_review_rate']==0

def test_ranking_metrics_and_single_class_error():
    y=np.array([1,0]*50);s=y*.9;result=evaluate(y,s,np.ones(100))
    assert result['average_precision']==1 and result['precision_at_5pct']==1
    with pytest.raises(ValueError):evaluate([0,0],[.1,.3],[1,1])

def test_capacity_queue_is_top_k():
    scores=[0.1,0.9,0.8,0.2,0.7,0.3,0.4,0.5,0.6,0.05]
    queued=capacity_queue(scores,capacity=.2)
    assert queued["k"]==2 and queued["indices"]==[1,2] and int(queued["review"].sum())==2
    tied=capacity_queue([0.5,0.5,0.5,0.1],capacity=.5)
    assert tied["k"]==2 and tied["indices"]==[0,1]
    assert capacity_queue([0.99],capacity=.05)["k"]==0

def test_reason_code_cutoffs_match_the_python_rules():
    base={"account_txn_1h":0,"device_accounts_24h":0,"amount_ratio_7d":1,"new_device_7d":0,
          "failed_logins_24h":0,"geo_distance_km":0,"cross_border":1}
    def features(**updates):
        return [item["feature"] for item in evidence_brief({**base,**updates},0.2,"pass","v")["evidence"]]
    assert features()==[]
    assert features(account_txn_1h=1)==[]
    assert features(account_txn_1h=2)==["account_txn_1h"]
    assert features(failed_logins_24h=1)==[]
    assert features(failed_logins_24h=2)==["failed_logins_24h"]
    assert features(geo_distance_km=499)==[]
    assert features(geo_distance_km=500)==["geo_distance_km"]
    assert features(new_device_7d=1)==["new_device_7d"]
    assert "cross_border" not in features(cross_border=1)

def test_explicit_serving_policy_is_not_the_research_winner():
    cfg=load_config()
    kept=resolve_serving("no_edge_mlp",cfg)
    assert kept["served_model"]=="logistic" and kept["serving_rule"]=="explicit" and kept["serving_model_changed"] is False
    promoted=resolve_serving("hist_gradient_boosting",{**cfg,"serving":{**cfg["serving"],"rule":"validation_cost"}})
    assert promoted["served_model"]=="hist_gradient_boosting" and promoted["serving_model_changed"] is True

def test_serving_policy_sources_agree():
    cfg=load_config()["serving"]
    evidence=json.loads((ROOT/"applications/workbench/model-data/evidence.json").read_text())
    models=json.loads((ROOT/"applications/workbench/model-data/models.json").read_text())
    provenance=json.loads((ROOT/"applications/workbench/model-data/provenance.json").read_text())
    card=(ROOT/"docs/MODEL_CARD.md").read_text()
    assert evidence["serving"]["model"]==models["serving"]["model"]==cfg["model"]=="logistic"
    assert evidence["serving"]["seed"]==models["serving"]["seed"]==cfg["seed"]==42
    assert evidence["serving"]["rule"]==models["serving"]["rule"]==cfg["rule"]=="explicit"
    assert evidence["serving"]["research_selection"]=="selection_by_seed"
    assert [(row["seed"],row["overall"]) for row in evidence["selection_by_seed"]]==[(42,"no_edge_mlp"),(73,"no_edge_mlp"),(101,"hist_gradient_boosting")]
    assert "served_model: logistic" in card and "serving_seed: 42" in card and "serving_rule: explicit" in card
    assert models["active"]["pre"]["imputer_noop"] is True and models["graph_pre"]["imputer_noop"] is True and models["teacher"]["pre"]["imputer_noop"] is True
    digest=hashlib.sha256((ROOT/"applications/workbench/model-data/models.json").read_bytes()).hexdigest()
    assert provenance["models_sha256"]==digest
    assert provenance["live_role"].startswith("explicit serving policy logistic")

def test_saved_bundle_follows_serving_policy(trained):
    root,_,_,result=trained
    selection=json.loads((root/"selection.json").read_text())
    bundle=load_bundle(root/"model.joblib")
    meta=json.loads((root/"model.json").read_text())
    costs={row["model"]:row["validation"]["estimated_cost"] for row in selection["validation_results"] if "validation" in row}
    assert selection["research_winner"]==min(costs,key=costs.get)==selection["winner"]
    assert selection["served_model"]==bundle.model_name==result["served_model"]=="logistic"
    assert meta["served_model"]=="logistic" and meta["serving_rule"]=="explicit" and meta["serving_seed"]==42
    assert meta["seed"]==19 and selection["test_used_for_selection"] is False

def test_manifest_serving_mismatch_rejected(trained,tmp_path):
    root=trained[0]; target=tmp_path/"model.joblib"
    target.write_bytes((root/"model.joblib").read_bytes())
    meta=json.loads((root/"model.json").read_text()); meta["served_model"]="hist_gradient_boosting"
    target.with_suffix(".json").write_text(json.dumps(meta))
    with pytest.raises(ValueError,match="Serving policy"): load_bundle(target)

def test_image_builds_artifact_and_env_example_has_no_secret():
    docker=(ROOT/"Dockerfile").read_text()
    assert "fraudscope.cli demo" in docker and "COPY reports/demo" not in docker
    example=(ROOT/".env.example").read_text()
    for key in ("FRAUDSCOPE_API_KEY=","FRAUDSCOPE_MODEL=","FRAUDSCOPE_DB="):
        assert key in example
    value=next(line.split("=",1)[1] for line in example.splitlines() if line.startswith("FRAUDSCOPE_API_KEY="))
    assert len(value.strip())<24
    assert "demo:" in (ROOT/"Makefile").read_text()

def test_drift_detects_shift():
    x=pd.DataFrame({'a':np.arange(1000),'b':['known']*1000})
    ref=reference_profile(x,['a'],['b'])
    assert drift_report(ref,x)['status']=='no_alert'
    shifted=x.copy();shifted['a']+=2000;shifted['b']='new'
    assert drift_report(ref,shifted)['status']=='investigate'

