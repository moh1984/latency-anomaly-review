"""Audit observed provider-RPC availability without generating labels or evaluating models."""
from pathlib import Path
import json
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

def audit(root):
 rows=[]
 for path in sorted((root/'agg').glob('rt_*.parquet')):
  t=pq.read_table(path,columns=['minute','providerrpc_n','providerrpc_mcr'])
  df=pd.DataFrame({'minute':t['minute'].to_numpy(),'active_provider_rt':t['providerrpc_n'].to_numpy()>0,'positive_provider_mcr':t['providerrpc_mcr'].to_numpy()>0})
  part=df.groupby('minute').agg(service_rows=('minute','size'),services_with_positive_provider_rt=('active_provider_rt','sum'),services_with_positive_provider_mcr=('positive_provider_mcr','sum')).reset_index()
  rows.extend(part.to_dict('records'))
 frame=pd.DataFrame(rows).sort_values('minute')
 node_path=root/'agg/node_1.parquet'
 node_minutes=set(pc.unique(pq.read_table(node_path,columns=['minute'])['minute']).to_pylist())
 node_missing=sorted(set(range(720,1440))-node_minutes)
 node_ranges=[]
 for n in node_missing:
  if not node_ranges or n!=node_ranges[-1][1]+1:node_ranges.append([n,n])
  else:node_ranges[-1][1]=n
 frame['node_metrics_observed']=frame.minute.isin(node_minutes)
 frame.to_csv(root/'minute_coverage_window2.csv',index=False)
 missing=frame.loc[frame.services_with_positive_provider_rt==0,'minute'].astype(int).tolist()
 runs=[]
 for m in missing:
  if not runs or m!=runs[-1][1]+1:runs.append([m,m])
  else:runs[-1][1]=m
 result={'observed_node_minutes':len(node_minutes),'missing_node_minutes':node_missing,'missing_node_ranges':node_ranges,'minutes_with_positive_provider_rt_and_node_metrics':int(((frame.services_with_positive_provider_rt>0)&frame.node_metrics_observed).sum()),'audited_minutes':len(frame),'zero_positive_provider_rt_minutes':missing,'zero_positive_provider_rt_ranges':runs,'min_positive_provider_rt_services_per_minute':int(frame.services_with_positive_provider_rt.min()),'max_positive_provider_rt_services_per_minute':int(frame.services_with_positive_provider_rt.max()),'median_positive_provider_rt_services_per_minute':float(frame.services_with_positive_provider_rt.median()),'meaning':'A minute with no positive provider RT is unavailable for the existing target/panel definition; it is not evidence of normal operation. This audit is data availability only, not model evaluation.'}
 (root/'data_quality_window2.json').write_text(json.dumps(result,indent=2))
 return result
if __name__=='__main__':print(json.dumps(audit(Path(__file__).resolve().parent)),flush=True)
