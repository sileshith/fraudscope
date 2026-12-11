"""Single-node reference scoring API. Strict event ordering is part of its contract."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
import hashlib
import hmac
import json
import os
import sqlite3
import time
import pandas as pd
from fastapi import FastAPI,Depends,HTTPException
from fastapi.security import APIKeyHeader
from pydantic import BaseModel,ConfigDict,Field
from .contracts import Transaction,FEATURES,FEATURE_VERSION
from .features import extract,DAY
from .models import load_bundle
from .explain import evidence_brief
from .metrics import capacity_queue
from .config import load_config

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)

def state_hash(row):
    return hashlib.sha256(canonical({k:row[k] for k in ["event_time","account_id","device_id","amount"]}).encode()).hexdigest()

def connect(path):
    con=sqlite3.connect(path,timeout=10);con.row_factory=sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con

def init_db(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    with connect(path) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript("""
        CREATE TABLE IF NOT EXISTS events (
          seq INTEGER PRIMARY KEY AUTOINCREMENT,transaction_id TEXT UNIQUE NOT NULL,
          payload_hash TEXT NOT NULL,event_time REAL NOT NULL,account_id TEXT NOT NULL,
          device_id TEXT NOT NULL,amount REAL NOT NULL,features TEXT NOT NULL,
          response TEXT NOT NULL,audit_record TEXT NOT NULL,previous_hash TEXT NOT NULL,audit_hash TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS account_time ON events(account_id,event_time);
        CREATE INDEX IF NOT EXISTS device_time ON events(device_id,event_time);
        CREATE INDEX IF NOT EXISTS global_time ON events(event_time);
        CREATE TABLE IF NOT EXISTS feedback (
          transaction_id TEXT PRIMARY KEY REFERENCES events(transaction_id),label INTEGER NOT NULL CHECK(label IN (0,1)),
          available_time REAL NOT NULL,source TEXT NOT NULL);
        """)

def verify_audit(path):
    prev="0"*64;count=0
    with connect(path) as db:
        for row in db.execute("SELECT * FROM events ORDER BY seq"):
            digest=hashlib.sha256((prev+row["audit_record"]).encode()).hexdigest()
            record=json.loads(row["audit_record"])
            if row["previous_hash"]!=prev or digest!=row["audit_hash"] or record["transaction_id"]!=row["transaction_id"] or record["payload_hash"]!=row["payload_hash"] or record["response_hash"]!=hashlib.sha256(row["response"].encode()).hexdigest() or record["features_hash"]!=hashlib.sha256(row["features"].encode()).hexdigest() or record["state_hash"]!=state_hash(row):
                return {"valid":False,"checked":count,"failed_sequence":row["seq"]}
            prev=digest;count+=1
    return {"valid":True,"checked":count,"head":prev,"note":"Tamper evidence only. Anchor the head externally to detect wholesale rewrite or truncation."}

class Feedback(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    transaction_id:str=Field(min_length=1,max_length=64)
    label:Literal[0,1]
    available_time:float=Field(ge=0,le=4102444800)
    source:Literal["confirmed_chargeback","confirmed_legitimate"]

class ScoreBatch(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    events:list[Transaction]=Field(min_length=1,max_length=500)

def point_in_time(db,event,pending):
    t=event["event_time"]
    ah=list(db.execute("SELECT event_time,amount,device_id FROM events WHERE account_id=? AND event_time>? AND event_time<? ORDER BY event_time",(event["account_id"],t-7*DAY,t)).fetchall())
    dh=list(db.execute("SELECT event_time,account_id FROM events WHERE device_id=? AND event_time>? AND event_time<? ORDER BY event_time",(event["device_id"],t-DAY,t)).fetchall())
    for prior in pending:
        pt=prior["event_time"]
        if prior["account_id"]==event["account_id"] and t-7*DAY<pt<t: ah.append((pt,prior["amount"],prior["device_id"]))
        if prior["device_id"]==event["device_id"] and t-DAY<pt<t: dh.append((pt,prior["account_id"]))
    return extract(event,ah,dh)

def scored_response(bundle,event,features,probability,decision,decision_rule,started):
    return {"transaction_id":event["transaction_id"],"fraud_probability":probability,"decision":decision,
            "decision_rule":decision_rule,"model_version":bundle.model_version,"feature_version":bundle.feature_version,
            "threshold":bundle.policy["threshold"],"processing_ms":round((time.perf_counter()-started)*1000,3),
            "brief":evidence_brief(features,probability,decision,bundle.model_version),"automatic_block":False}

def insert_event(db,event,payload_hash,features,response):
    response_text=canonical(response);feature_text=canonical(features)
    previous=db.execute("SELECT audit_hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
    prev=previous[0] if previous else "0"*64
    audit=canonical({"transaction_id":event["transaction_id"],"payload_hash":payload_hash,"state_hash":state_hash(event),
                    "response_hash":hashlib.sha256(response_text.encode()).hexdigest(),
                    "features_hash":hashlib.sha256(feature_text.encode()).hexdigest()})
    digest=hashlib.sha256((prev+audit).encode()).hexdigest()
    db.execute("INSERT INTO events(transaction_id,payload_hash,event_time,account_id,device_id,amount,features,response,audit_record,previous_hash,audit_hash) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
               (event["transaction_id"],payload_hash,event["event_time"],event["account_id"],event["device_id"],event["amount"],feature_text,response_text,audit,prev,digest))

def batch_body(results,capacity):
    queued=capacity_queue([row["fraud_probability"] for row in results],capacity)
    return {"decision_rule":"top_k_capacity","capacity_target":float(capacity),"review_queue_k":queued["k"],
            "review_queue":[results[i]["transaction_id"] for i in queued["indices"]],"results":results}

def enforce_serving(bundle,meta,cfg):
    if meta.get("serving_rule")!=cfg["serving"]["rule"] or int(meta.get("serving_seed"))!=int(cfg["serving"]["seed"]):
        raise RuntimeError("Artifact serving policy does not match configs/config.yaml")
    if cfg["serving"]["rule"]=="explicit" and bundle.model_name!=cfg["serving"]["model"]:
        raise RuntimeError(f"Bundle model {bundle.model_name} does not match explicit serving model {cfg['serving']['model']}")
    if cfg["serving"]["rule"]=="validation_cost" and bundle.model_name!=meta.get("research_winner"):
        raise RuntimeError("validation_cost serving policy requires the research winner")

def create_app(model_path=None,db_path=None,api_key=None):
    model_path=Path(model_path or os.getenv("FRAUDSCOPE_MODEL","reports/demo/seed_42/model.joblib"))
    db_path=str(db_path or os.getenv("FRAUDSCOPE_DB","runtime/fraudscope.sqlite"))
    key=api_key or os.getenv("FRAUDSCOPE_API_KEY","")
    header=APIKeyHeader(name="X-API-Key",auto_error=False)
    def authorized(value=Depends(header)):
        if not value or not hmac.compare_digest(value,key): raise HTTPException(401,"Invalid API key")
    @asynccontextmanager
    async def lifespan(app):
        if len(key)<24: raise RuntimeError("Set FRAUDSCOPE_API_KEY to a random secret of at least 24 characters")
        bundle=load_bundle(model_path)
        meta=json.loads(model_path.with_suffix(".json").read_text())
        enforce_serving(bundle,meta,load_config())
        if bundle.dataset!="synthetic" or bundle.feature_version!=FEATURE_VERSION:
            raise RuntimeError("This raw-event API requires the synthetic-schema model. Build a separate contract for IEEE/real data.")
        init_db(db_path);app.state.bundle=bundle;app.state.manifest=meta
        yield
    app=FastAPI(title="FraudScope scoring reference",version="1.0.0",lifespan=lifespan)

    @app.get("/healthz")
    def health():return {"status":"ok"}

    @app.get("/readyz",dependencies=[Depends(authorized)])
    def ready():
        with connect(db_path) as db: db.execute("SELECT 1 FROM events LIMIT 1").fetchone()
        return {"status":"ready","model_version":app.state.bundle.model_version,"model_name":app.state.bundle.model_name,
                "serving_rule":app.state.manifest["serving_rule"],"production_approved":False}

    @app.post("/v1/score",dependencies=[Depends(authorized)])
    def score(event:Transaction):
        started=time.perf_counter();e=event.model_dump();payload_hash=hashlib.sha256(canonical(e).encode()).hexdigest()
        db=connect(db_path)
        try:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT payload_hash,response FROM events WHERE transaction_id=?",(e["transaction_id"],)).fetchone()
            if old:
                if old["payload_hash"]!=payload_hash:raise HTTPException(409,"Transaction ID already exists with different content")
                return json.loads(old["response"])
            last=db.execute("SELECT MAX(event_time) FROM events").fetchone()[0]
            if last is not None and e["event_time"]<last:
                raise HTTPException(409,"Out-of-order event. Send to the late-event reconciliation path; no state was changed.")
            b=app.state.bundle
            features=point_in_time(db,e,[])
            probability=float(b.predict(pd.DataFrame([features])[FEATURES])[0])
            decision="review" if probability>=b.policy["threshold"] else "pass"
            response=scored_response(b,e,features,probability,decision,"frozen_threshold",started)
            insert_event(db,e,payload_hash,features,response)
            db.commit();return response
        except sqlite3.OperationalError as exc:
            raise HTTPException(503,"State store unavailable; retry with the same transaction ID") from exc
        finally:
            if db.in_transaction:db.rollback()
            db.close()

    @app.post("/v1/score/batch",dependencies=[Depends(authorized)])
    def score_batch(body:ScoreBatch):
        events=[item.model_dump() for item in body.events]
        if len({e["transaction_id"] for e in events})!=len(events):
            raise HTTPException(422,"Duplicate transaction ID in batch")
        db=connect(db_path)
        try:
            db.execute("BEGIN IMMEDIATE")
            staged=[]
            for e in events:
                payload_hash=hashlib.sha256(canonical(e).encode()).hexdigest()
                old=db.execute("SELECT payload_hash,response FROM events WHERE transaction_id=?",(e["transaction_id"],)).fetchone()
                staged.append((e,payload_hash,old))
            if any(old and old["payload_hash"]!=payload_hash for _,payload_hash,old in staged):
                raise HTTPException(409,"Transaction ID already exists with different content")
            existing=[old for _,_,old in staged if old]
            b=app.state.bundle
            capacity=b.policy["capacity_target"]
            if existing and len(existing)!=len(staged):
                raise HTTPException(409,"Partial batch replay is not accepted; no state was changed.")
            if len(existing)==len(staged):
                results=[json.loads(old["response"]) for _,_,old in staged]
                db.commit();return batch_body(results,capacity)
            last=db.execute("SELECT MAX(event_time) FROM events").fetchone()[0]
            for e,_,_ in staged:
                if last is not None and e["event_time"]<last:
                    raise HTTPException(409,"Out-of-order event. Send to the late-event reconciliation path; no state was changed.")
                last=e["event_time"]
            pending=[];prepared=[]
            for e,payload_hash,_ in staged:
                started=time.perf_counter()
                features=point_in_time(db,e,pending)
                probability=float(b.predict(pd.DataFrame([features])[FEATURES])[0])
                prepared.append((e,payload_hash,features,probability,started))
                pending.append(e)
            review=capacity_queue([row[3] for row in prepared],capacity)["review"]
            results=[]
            for i,(e,payload_hash,features,probability,started) in enumerate(prepared):
                decision="review" if bool(review[i]) else "pass"
                response=scored_response(b,e,features,probability,decision,"top_k_capacity",started)
                insert_event(db,e,payload_hash,features,response)
                results.append(response)
            db.commit();return batch_body(results,capacity)
        except sqlite3.OperationalError as exc:
            raise HTTPException(503,"State store unavailable; retry with the same transaction ID") from exc
        finally:
            if db.in_transaction:db.rollback()
            db.close()

    @app.post("/v1/feedback",dependencies=[Depends(authorized)])
    def feedback(item:Feedback):
        if item.label!=int(item.source=="confirmed_chargeback"):raise HTTPException(422,"Label and source disagree")
        with connect(db_path) as db:
            row=db.execute("SELECT event_time FROM events WHERE transaction_id=?",(item.transaction_id,)).fetchone()
            if row is None:raise HTTPException(404,"Transaction not found")
            if item.available_time<row["event_time"]:raise HTTPException(422,"Outcome cannot precede the event")
            old=db.execute("SELECT label,available_time,source FROM feedback WHERE transaction_id=?",(item.transaction_id,)).fetchone()
            values=(item.label,item.available_time,item.source)
            if old and tuple(old)!=values:raise HTTPException(409,"Outcome already exists. Reconcile corrections through a governed workflow.")
            db.execute("INSERT OR IGNORE INTO feedback VALUES(?,?,?,?)",(item.transaction_id,*values))
        return {"stored":True,"automatically_retrained":False}

    @app.get("/v1/operations",dependencies=[Depends(authorized)])
    def operations():
        with connect(db_path) as db:
            count=db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            labels=db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            rows=list(db.execute("SELECT response FROM events ORDER BY seq DESC LIMIT 1000"))
        recent=[json.loads(r["response"]) for r in rows]
        chrono=list(reversed(recent))
        capacity=app.state.bundle.policy["capacity_target"]
        queued=capacity_queue([r["fraud_probability"] for r in chrono],capacity) if chrono else {"k":0,"indices":[]}
        rate=sum(r["decision"]=="review" for r in recent)/max(len(recent),1)
        return {"events":count,"feedback_count":labels,"recent_window_n":len(recent),
                "recent_review_rate":rate,"capacity_target":capacity,
                "capacity_exceeded":bool(rate>capacity) if recent else False,
                "review_queue_rule":"top_k_capacity","review_queue_k":queued["k"],
                "review_queue":[chrono[i]["transaction_id"] for i in queued["indices"]],
                "queue_review_rate":(queued["k"]/len(chrono)) if chrono else 0.0,
                "latency_ms_p95":float(pd.Series([r["processing_ms"] for r in recent]).quantile(.95)) if recent else None}

    @app.get("/v1/audit",dependencies=[Depends(authorized)])
    def audit():return verify_audit(db_path)
    return app
