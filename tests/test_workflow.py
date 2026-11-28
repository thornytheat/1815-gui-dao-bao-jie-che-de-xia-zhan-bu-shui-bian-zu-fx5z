import csv
from io import StringIO
from fastapi.testclient import TestClient
from aquaroster.api import app
from aquaroster.profile import wash_BASE_CAPACITY


def test_api_runs_full_business_document(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    wash_client=TestClient(app)
    assert wash_client.get('/health').json()['status']=='ok'
    before=wash_client.get('/api/plan').json()['report']
    assert before['summary']['used']>0
    assert before['evidence']['validation']['count']>25
    wash_response=wash_client.post('/api/preview',json={'capacity':0})
    assert wash_response.status_code==200
    after=wash_response.json()['report']
    assert after['summary']['used']==0
    assert wash_response.json()['comparison']['changed']
    wash_first=before['queue'][0]['reference']
    assert wash_client.get('/api/records/'+wash_first).json()['reference']==wash_first
    assert wash_client.get('/api/records/not-found').status_code==404
    wash_rejected=wash_client.get('/api/rejections').json()['rows']
    assert len(wash_rejected)==before['evidence']['source']['rejected']
    wash_csv_result=wash_client.get('/api/export?capacity=0')
    rows=list(csv.DictReader(StringIO(wash_csv_result.content.decode('utf-8-sig'))))
    assert len(rows)==after['summary']['total'] and sum(int(row['units']) for row in rows)==0
    payload={'capacity':0,'unavailable':[],'fingerprint':after['fingerprint'],'operator':'验收复核员',
             'key':'check-end-to-end','expected_revision':0}
    wash_issue=wash_client.post('/api/issue',json=payload)
    assert wash_issue.status_code==201 and wash_issue.json()['revision']==1
    assert wash_client.post('/api/issue',json=payload).status_code==200
    assert wash_client.post('/api/issue',json={**payload,'capacity':wash_BASE_CAPACITY}).status_code==409
    assert wash_client.get('/api/issued/1').json()==wash_issue.json()


def test_diagnostics_and_records_cite_same_training_window(monkeypatch,tmp_path):
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    wash_client=TestClient(app)
    reference=wash_client.get('/api/plan').json()['report']['queue'][0]['reference']
    wash_detail=wash_client.get('/api/records/'+reference).json()
    assert {row['field'] for row in wash_detail['measurement_bounds']}=={row['field'] for row in wash_detail['signals']}
    wash_horizon=wash_client.get('/api/diagnostics').json()
    assert sum(row['observed'] for row in wash_horizon['residuals']['bands'])>25
    assert len(wash_horizon['area_impact'])==3
    assert wash_horizon['capacity_sensitivity'][0]['capacity']==0
    assert wash_horizon['timeline']['queued']==wash_horizon['outlier_reasons']['items']


def test_queue_backlog_after_recompute_cannot_reuse_old_preview(monkeypatch,tmp_path):
    from dataclasses import replace
    from aquaroster.workflow import Session
    monkeypatch.setenv('DECISION_LOG',str(tmp_path/'decisions.db'))
    wash_client=TestClient(app)
    wash_scored=Session()
    first_key,first_plan,_=wash_scored.preview()
    wash_ref=next(item.candidate.reference for item in first_plan.queue if item.state=='scheduled')
    # 余水变紧导致原定出车的车改排队：旧指纹必须失效。
    wash_scored.candidates=tuple(replace(item,request=item.request+wash_BASE_CAPACITY)
                                 if item.reference==wash_ref else item for item in wash_scored.candidates)
    second_key,second_plan,_=wash_scored.preview()
    wash_state={item.candidate.reference:item.state for item in second_plan.queue}
    assert wash_state[wash_ref]=='waiting' and first_key!=second_key
    monkeypatch.setattr('aquaroster.api.current',lambda:wash_scored)
    # 用旧指纹签发新方案会被拒绝，且不会落库。
    wash_payload=wash_scored.document()
    wash_stale={**wash_payload,'fingerprint':first_key,'key':'stale-preview','operator':'验收复核员','expected_revision':0}
    assert wash_client.post('/api/issue',json=wash_stale).status_code==409
    assert wash_client.get('/api/issued').json()['history']==[]
    # 用新试算的指纹可以正常签发。
    wash_fresh={**wash_payload,'fingerprint':second_key,'key':'fresh-preview','operator':'验收复核员','expected_revision':0}
    assert wash_client.post('/api/issue',json=wash_fresh).status_code==201
