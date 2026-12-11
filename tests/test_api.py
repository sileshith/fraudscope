import json
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fraudscope.features import build_features
from fraudscope.models import load_bundle
from fraudscope.service import create_app,verify_audit
from fastapi.testclient import TestClient

def test_authentication(api,event):
    c,h,db=api
    assert c.get('/healthz').status_code==200
    assert c.post('/v1/score',json=event).status_code==401
    assert c.post('/v1/score',headers={'X-API-Key':'wrong'},json=event).status_code==401
    assert c.get('/readyz',headers=h).status_code==200

def test_missing_secret_fails_closed(trained,tmp_path,monkeypatch):
    monkeypatch.delenv('FRAUDSCOPE_API_KEY',raising=False)
    with pytest.raises(RuntimeError,match='API_KEY'):
        with TestClient(create_app(trained[0]/'model.joblib',tmp_path/'x.sqlite',api_key='short')):pass

def test_idempotency_conflict_and_order(api,event):
    c,h,db=api;a=c.post('/v1/score',json=event,headers=h)
    assert a.status_code==200
    assert c.post('/v1/score',json=event,headers=h).json()==a.json()
    assert c.post('/v1/score',json=event|{'amount':80},headers=h).status_code==409
    assert c.post('/v1/score',json=event|{'transaction_id':'older','event_time':99},headers=h).status_code==409
    assert c.get('/v1/operations',headers=h).json()['events']==1

def test_online_offline_parity(api,event,trained):
    c,h,db=api
    events=[event,event|{'transaction_id':'tx_2','event_time':120.,'amount':150.},event|{'transaction_id':'tx_3','event_time':120.,'account_id':'a2'}]
    expected=build_features(pd.DataFrame(events));bundle=load_bundle(trained[0]/'model.joblib')
    actual=[]
    for row in events:
        response=c.post('/v1/score',headers=h,json=row);assert response.status_code==200
        actual.append(response.json()['fraud_probability'])
    assert np.allclose(actual,bundle.predict(expected))
    with sqlite3.connect(db) as con:stored=pd.DataFrame([json.loads(r[0]) for r in con.execute('SELECT features FROM events ORDER BY seq')])[expected.columns]
    pd.testing.assert_frame_equal(stored,expected,check_dtype=False)

def test_restart_retains_history(api,event,trained):
    c,h,db=api;c.post('/v1/score',headers=h,json=event)
    with TestClient(create_app(trained[0]/'model.joblib',db,h['X-API-Key'])) as new:
        assert new.get('/v1/operations',headers=h).json()['events']==1
        assert new.post('/v1/score',headers=h,json=event).status_code==200

def test_feedback_and_audit(api,event):
    c,h,db=api;c.post('/v1/score',headers=h,json=event)
    f={'transaction_id':'tx_1','label':1,'available_time':200000.,'source':'confirmed_chargeback'}
    assert c.post('/v1/feedback',headers=h,json=f).status_code==200
    assert c.post('/v1/feedback',headers=h,json=f).status_code==200
    assert c.post('/v1/feedback',headers=h,json=f|{'label':0,'source':'confirmed_legitimate'}).status_code==409
    assert c.post('/v1/feedback',headers=h,json=f|{'available_time':50.}).status_code==422
    assert c.get('/v1/audit',headers=h).json()['valid']
    with sqlite3.connect(db) as con:con.execute("UPDATE events SET response='{}'")
    assert verify_audit(db)['valid'] is False

def test_invalid_body_and_no_autonomous_action(api,event):
    c,h,db=api
    assert c.post('/v1/score',headers=h,json=event|{'is_fraud':1}).status_code==422
    r=c.post('/v1/score',headers=h,json=event).json()
    assert r['automatic_block'] is False and r['brief']['external_model_calls']==0
    assert c.post('/v1/feedback',headers=h,json={'transaction_id':'missing','label':1,'available_time':200.,'source':'confirmed_chargeback'}).status_code==404

def test_audit_detects_feature_state_change(api,event):
    c,h,db=api;c.post('/v1/score',headers=h,json=event)
    with sqlite3.connect(db) as con:con.execute('UPDATE events SET amount=999')
    assert verify_audit(db)['valid'] is False

def test_single_event_threshold_and_batch_capacity_queue(api,event):
    c,h,db=api
    solo=c.post("/v1/score",headers=h,json=event|{"transaction_id":"solo","event_time":500.})
    assert solo.status_code==200
    one=solo.json()
    assert one["decision_rule"]=="frozen_threshold"
    assert one["decision"]==("review" if one["fraud_probability"]>=one["threshold"] else "pass")
    assert one["automatic_block"] is False
    events=[event|{"transaction_id":f"q{i:02d}","event_time":1000.+i,"amount":20.+i,"account_id":f"acct{i%4}","device_id":f"dev{i%3}"} for i in range(20)]
    batch=c.post("/v1/score/batch",headers=h,json={"events":events})
    assert batch.status_code==200, batch.text
    body=batch.json()
    assert body["decision_rule"]=="top_k_capacity" and body["review_queue_k"]==1 and len(body["review_queue"])==1
    assert sum(row["decision"]=="review" for row in body["results"])==1
    assert all(row["decision_rule"]=="top_k_capacity" for row in body["results"])
    top=max(body["results"],key=lambda row:(row["fraud_probability"],-body["results"].index(row)))
    assert body["review_queue"]==[top["transaction_id"]]
    assert next(row["decision"] for row in body["results"] if row["transaction_id"]==top["transaction_id"])=="review"
    assert all(row["decision"]=="pass" for row in body["results"] if row["transaction_id"]!=top["transaction_id"])
    assert c.post("/v1/score/batch",headers=h,json={"events":events}).json()==body
    assert c.post("/v1/score/batch",headers=h,json={"events":[events[0]|{"amount":80},*events[1:]]}).status_code==409
    assert c.post("/v1/score/batch",headers=h,json={"events":[events[0],events[0]|{"transaction_id":"new","event_time":2000.}]}).status_code==409
    ops=c.get("/v1/operations",headers=h).json()
    assert ops["events"]==21 and ops["review_queue_rule"]=="top_k_capacity" and ops["review_queue_k"]==1
    with sqlite3.connect(db) as con:
        stored=[json.loads(row[0]) for row in con.execute("SELECT response FROM events ORDER BY seq")]
    order=sorted(range(len(stored)),key=lambda i:(-stored[i]["fraud_probability"],i))
    assert ops["review_queue"]==[stored[order[0]]["transaction_id"]]
    assert len(ops["review_queue"])<=ops["capacity_target"]*ops["recent_window_n"]+1e-9

def test_batch_rejects_out_of_order_without_writes(api,event):
    c,h,_=api
    backwards=[event|{"transaction_id":"later","event_time":300.},event|{"transaction_id":"earlier","event_time":200.}]
    assert c.post("/v1/score/batch",headers=h,json={"events":backwards}).status_code==409
    assert c.post("/v1/score/batch",headers=h,json={"events":[]}).status_code==422
    assert c.get("/v1/operations",headers=h).json()["events"]==0

def test_serving_policy_mismatch_refuses_to_boot(trained,tmp_path,monkeypatch):
    text=(Path(__file__).resolve().parents[1]/"configs"/"config.yaml").read_text()
    path=tmp_path/"config.yaml"
    path.write_text(text.replace("model: logistic","model: hist_gradient_boosting"))
    monkeypatch.setenv("FRAUDSCOPE_CONFIG",str(path))
    with pytest.raises(RuntimeError,match="serving"):
        with TestClient(create_app(trained[0]/"model.joblib",tmp_path/"x.sqlite",api_key="test-secret-with-more-than-24-characters")):
            pass

def test_concurrent_duplicate_requests_are_atomic(api,event):
    from concurrent.futures import ThreadPoolExecutor
    c,h,db=api
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda _:c.post('/v1/score',headers=h,json=event),range(8)))
    assert all(r.status_code==200 for r in results)
    assert len({json.dumps(r.json(),sort_keys=True) for r in results})==1
    assert c.get('/v1/operations',headers=h).json()['events']==1

