import os,sys,json,time,hashlib,shutil,traceback,concurrent.futures
from pathlib import Path
os.environ.setdefault('POLARS_MAX_THREADS','2')
ROOT=Path(__file__).resolve().parent
import fast_aggregate as agg
import fetch

def job(kind,idx):
    label=f'{kind}_{idx}';meta_path=ROOT/'meta'/f'{label}.json'
    if meta_path.exists() and (ROOT/'agg'/f'{label}.parquet').exists():return {'job':label,'status':'already_done'}
    t=time.time()
    try:
        if shutil.disk_usage(ROOT).free<1_200_000_000:raise RuntimeError('Low disk space; raw data retained')
        path=fetch.download(kind,idx,str(ROOT/'raw'))
        size=os.path.getsize(path)
        with open(path,'rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
        df,nodes,info=agg.aggregate(path,kind)
        agg.save(df,ROOT/'agg'/f'{label}.parquet')
        if nodes is not None:agg.save(nodes,ROOT/'agg'/f'msnodes_{idx}.parquet')
        info.update(job=label,kind=kind,index=idx,status='ok',source_url=f'{fetch.BASE}/{fetch.REMOTE[kind]}_{idx}.tar.gz',compressed_bytes=size,sha256=sha,output_bytes=(ROOT/'agg'/f'{label}.parquet').stat().st_size,seconds=round(time.time()-t,2))
        meta_path.write_text(json.dumps(info,indent=2))
        os.remove(path)
        return info
    except Exception as e:
        return {'job':label,'status':'failed','error':repr(e),'traceback':traceback.format_exc()}

def main():
    (ROOT/'meta').mkdir(exist_ok=True)
    jobs=[('rt',i) for i in range(240)]+[('ms',i) for i in range(24)]+[('cg',i) for i in [0,60,120,180]]
    # Process large NodeMetrics alone after the regular jobs to bound peak memory.
    done=0;failed=[]
    with open(ROOT/'progress.jsonl','a',buffering=1) as log:
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as executor:
            futures={executor.submit(job,*j):j for j in jobs}
            for fut in concurrent.futures.as_completed(futures):
                try:r=fut.result()
                except Exception as e:r={'job':str(futures[fut]),'status':'failed','error':repr(e)}
                done+=1
                log.write(json.dumps(r)+'\n')
                print(json.dumps({'completed':done,'total':269,**{k:v for k,v in r.items() if k in ('job','status','seconds','error','input_rows','output_bytes')}}),flush=True)
                if r['status']=='failed':failed.append(r)
        r=job('node',0);log.write(json.dumps(r)+'\n');print(json.dumps(r),flush=True)
        if r['status']=='failed':failed.append(r)
    (ROOT/'failures.json').write_text(json.dumps(failed,indent=2))
    if failed:raise RuntimeError(f'{len(failed)} jobs failed, see failures.json')
    print('ALL 269 ARCHIVES COMPLETE',flush=True)
if __name__=='__main__':main()
