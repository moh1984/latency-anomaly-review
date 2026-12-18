"""Arrow streaming reader and Polars reductions, preserving fetch.py aggregation definitions."""
import os,time,tarfile,json,hashlib
os.environ.setdefault('POLARS_MAX_THREADS','2')
import polars as pl
import pyarrow as pa
import pyarrow.csv as csv
import fetch

def batches(path,kind,audit=None):
    expected=fetch.DEFAULT_COLS[kind]
    strings={'msname','msinstanceid','nodeid','traceid','service','rpc_id','um','uminstanceid','rpctype','interface','dm','dminstanceid'}
    types={c:pa.string() if c in strings else pa.float64() for c in expected}
    if kind == 'cg':types['rt']=pa.string()
    parse_options = csv.ParseOptions()
    if kind == 'cg':
        def invalid(row):
            audit.append({'expected_columns':row.expected_columns,'actual_columns':row.actual_columns,'raw_record':row.text})
            return 'skip'
        parse_options = csv.ParseOptions(invalid_row_handler=invalid)
    with tarfile.open(path,'r|gz') as tf:
        found=False
        for member in tf:
            if member.isfile() and member.name.endswith('.csv'):
                found=True
                with tf.extractfile(member) as stream:
                    reader=csv.open_csv(stream,parse_options=parse_options,read_options=csv.ReadOptions(block_size=16*1024*1024,use_threads=False),convert_options=csv.ConvertOptions(column_types=types,strings_can_be_null=True))
                    if not set(expected)<=set(reader.schema.names):
                        raise ValueError(f'Unexpected {kind} schema: {reader.schema.names}')
                    for batch in reader:
                        yield pl.from_arrow(batch)
        if not found:raise ValueError('No CSV found')

def aggregate(path,kind):
    parts=[];nodes=[];count=0;lo=None;hi=None;audit=[]
    for df in batches(path,kind,audit):
        count+=df.height
        v=df['timestamp'];mn=v.min();mx=v.max()
        lo=mn if lo is None else min(lo,mn);hi=mx if hi is None else max(hi,mx)
        df=df.with_columns((pl.col('timestamp')//60000).cast(pl.Int64).alias('minute'))
        if kind=='rt':
            df=df.filter(pl.col('msname').is_not_null())
            expressions=[]
            for p in fetch.PARADIGMS:
                rt=pl.col(p+'_rt').fill_null(0).fill_nan(0).clip(lower_bound=0)
                mcr=pl.col(p+'_mcr').fill_null(0).fill_nan(0).clip(lower_bound=0)
                expressions.extend([mcr.sum().alias(p+'_mcr'),(rt*mcr).sum().alias(p+'_rtw'),rt.sum().alias(p+'_rts'),(rt>0).cast(pl.Int64).sum().alias(p+'_n')])
            expressions.extend([pl.len().cast(pl.Int64).alias('n_inst'),pl.col('providerrpc_rt').fill_null(0).fill_nan(0).max().alias('prpc_rtmax')])
            parts.append(df.group_by(['minute','msname']).agg(expressions))
        elif kind=='ms':
            df=df.filter(pl.col('msname').is_not_null())
            parts.append(df.group_by(['minute','msname']).agg(pl.col('cpu_utilization').sum().alias('cpu_sum'),pl.col('cpu_utilization').max().alias('cpu_max'),pl.col('memory_utilization').sum().alias('mem_sum'),pl.col('memory_utilization').max().alias('mem_max'),pl.col('cpu_utilization').count().cast(pl.Int64).alias('n_pod')))
            nodes.append(df.select('msname','nodeid').unique())
        elif kind=='cg':
            df=df.filter(pl.col('um').str.starts_with('MS_') & pl.col('dm').str.starts_with('MS_') & pl.col('rpctype').is_not_null()).with_columns(pl.col('rt').cast(pl.Float64,strict=False).abs())
            parts.append(df.group_by(['um','dm','rpctype']).agg(pl.len().cast(pl.Int64).alias('calls'),pl.col('rt').sum().alias('rt_sum')))
        else:
            parts.append(df.select('minute','nodeid',pl.col('cpu_utilization').alias('node_cpu'),pl.col('memory_utilization').alias('node_mem')))
    if not parts:raise ValueError('No rows read')
    combined=pl.concat(parts)
    if kind=='rt':
        keys=['minute','msname'];cols=[c for c in combined.columns if c not in keys]
        out=combined.group_by(keys).agg([pl.col(c).max() if c=='prpc_rtmax' else pl.col(c).sum() for c in cols]).sort(keys)
        out=out.with_columns([pl.col(c).cast(pl.Int32) for c in cols if c.endswith('_n') or c=='n_inst'])
    elif kind=='ms':
        out=combined.group_by(['minute','msname']).agg([pl.col(c).max() if c.endswith('_max') else pl.col(c).sum() for c in combined.columns if c not in ('minute','msname')]).sort(['minute','msname'])
    elif kind=='cg':out=combined.group_by(['um','dm','rpctype']).sum().sort(['um','dm','rpctype'])
    else:out=combined
    mapping=pl.concat(nodes).unique().sort(['msname','nodeid']) if nodes else None
    if audit:
        from pathlib import Path
        dest=Path(__file__).resolve().parent/'quarantine'
        dest.mkdir(exist_ok=True)
        (dest/(Path(path).stem+'.invalid_rows.json')).write_text(json.dumps(audit,indent=2))
    return out,mapping,{'quarantined_malformed_rows':len(audit),'input_rows':count,'min_timestamp_ms':lo,'max_timestamp_ms':hi,'output_rows':out.height}

def save(df,path):
    df.write_parquet(str(path)+'.tmp',compression='zstd')
    os.replace(str(path)+'.tmp',path)
