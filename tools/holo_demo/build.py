"""Offline HoloAssist teaching set. Uses only named AV excerpts and v1.1 annotations."""
import base64, concurrent.futures, hashlib, json, math, os, re, shutil, subprocess, sys, zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/"outputs"/"HoloAssist-4x3"
SRC=ROOT/"outputs"/"Omni-Proactive-原始标注试筛"
STAGE=ROOT/"tmp"/"holo-draft"
MEDIA=OUT/"media"
MEDIA.mkdir(parents=True,exist_ok=True)
FF=os.environ.get("FFMPEG") or shutil.which("ffmpeg") or str(next((Path(os.environ["LOCALAPPDATA"])/"Temp"/"streambench-av-eight"/"tools"/"imageio_ffmpeg"/"binaries").glob("*.exe")))
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ff(args):
    return subprocess.run([FF,'-nostdin','-loglevel','error','-xerror','-threads','2',*args],
                          check=True,stdout=subprocess.PIPE,timeout=100).stdout
def get_path(stem):
    for d in (SRC/'work',STAGE):
        p=d/(stem+'.mp4')
        if p.is_file():
            if d==STAGE: assert sha(p)==read(p.with_suffix('.json'))['sha256']
            return p
    raise FileNotFoundError(stem)
def cut(item,role):
    scene=item["scene"]
    lid=item['second'] if role=='supplement' and 'second' in item else item['src']
    p=get_path(lid)
    name,lo,hi=lid.rsplit('-',2)
    start,end=item["times"][role]
    assert name==item["video"] and float(lo)<=start<end<=float(hi)
    dst=MEDIA/(scene+"-"+role+".mp4")
    t=round(end-start,4)
    assert abs(round(t*25)-t*25)<.001
    if '--reuse-media' not in sys.argv or not dst.is_file():
        # Crop both tracks. Seek for decode, then trim on the same 25 fps clock.
        ff(['-ss',str(round(start-float(lo),5)),'-i',str(p),'-t',str(t),'-map','0:v:0','-map','0:a:0',
            '-map_metadata','-1','-map_chapters','-1','-vf','fps=25,scale=800:450:flags=lanczos,setsar=1',
            '-af',f"atrim=duration={t},volume={item['gain']}dB,alimiter=limit=0.94:latency=1:level=0",
            '-c:v','libx264','-preset','fast','-crf','24','-maxrate','1750k','-bufsize','2600k','-threads','3','-pix_fmt','yuv420p',
            '-g','25','-c:a','aac','-ac','1','-ar','48000','-b:a','96k','-movflags','+faststart','-y',str(dst)])
    info=dict(file='media/'+dst.name,source=name,start=start,end=end,seconds=t,sha256=sha(dst),gain_db=item['gain'],
              source_excerpt=p.name,source_excerpt_sha256=sha(p),bytes=dst.stat().st_size)
    if role=='prefix':
        fthumb=MEDIA/(scene+'-still.jpg')
        ts=item["post"]
        assert start<=ts<end
        ff(['-ss',str(round(ts-start,4)),'-i',str(dst),'-frames:v','1','-q:v','2','-y',str(fthumb)])
        info['poster']='media/'+fthumb.name
        info['poster_at']=ts
    return scene,role,info

def audit(path,stats):
    import numpy as np
    a=ff(['-i',str(path),'-map','0:a:0','-ac','1','-ar','16000','-f','s16le','pipe:1'])
    v=ff(['-i',str(path),'-map','0:v:0','-vf','scale=112:64,format=gray','-f','rawvideo','pipe:1'])
    n=len(v)//(112*64)
    x=np.frombuffer(a,dtype='<i2').astype(float)/32768
    sec=stats['seconds']
    assert n==round(sec*25),(path,n,sec)
    assert 0<=len(x)/16000-sec<.04,(path,len(x)/16000,sec)
    assert max(abs(x))>.002 and len(v)>0
    return dict(frames=n,audio_samples_16k=len(x),audio_peak_dbfs=round(20*math.log10(max(abs(x))),2))
def measure():
    import numpy as np
    f=get_path('R061-15July-ATV-164-212')
    buf=ff(['-ss','36.5','-i',str(f),'-t','3.3','-ac','1','-ar','16000','-f','s16le','pipe:1'])
    x=np.frombuffer(buf,dtype='<i2').reshape(-1,1600)*np.hanning(1600)
    peak=(np.abs(np.fft.rfft(x))[:,5:120].argmax(1)+5)*10
    # Derive a waveform from the unamplified 199.52–204.60 s supplementary clip.
    raw=ff(['-ss','35.52','-i',str(f),'-t','5.08','-ac','1','-ar','16000','-f','s16le','pipe:1'])
    series=np.frombuffer(raw,dtype='<i2').astype(float).reshape(-1,640)
    rms=np.sqrt(np.mean(series**2,axis=1))
    levels=(20*np.log10(np.maximum(1,rms)/32768)).round(2).tolist()
    return dict(window_s=[200.5,203.8],duration_s=3.3,analysis='原片单声道 16 kHz，每 100 ms 加 Hann 窗，在 50–1190 Hz 内找频谱峰。只描述此时段，不推断具体声源或整机状态。',peak_hz=peak.tolist(),waveform_start=199.52,step_s=.04,rms_dbfs=levels,threshold_reached_s=202.5)

def comparisons(row):
    pairs={'S1':[('supplement',105.56,'早先 · 颗粒落入这只杯子'),('prefix',141.8,'接入后 · 奶倒进同一杯')],
           'S4':[('supplement',34.56,'拆盖时 · 长孔与拉手同端'),('prefix',187.48,'试放时 · 长孔与拉手同端')]}
    out=[]
    for k,t,txt in pairs.get(row['scene'],[]):
        source=row['media'][k]
        assert source['start']<=t<source['end']
        path=MEDIA/(row['scene']+'-compare-'+k+'.jpg')
        ff(['-ss',str(round(t-source['start'],4)),'-i',str(OUT/source['file']),'-frames:v','1','-q:v','2','-y',str(path)])
        out.append(dict(file="media/"+path.name,role=k,time=t,label=txt))
    return out
rows=read(HERE/'items.json')
assert len({x["video"] for x in rows})==4
with concurrent.futures.ThreadPoolExecutor(3) as pool:
    files=[pool.submit(cut,it,r) for it in rows for r in it["times"]]
    for j in files:
        sc,r,info=j.result()
        next(it for it in rows if it["scene"]==sc).setdefault("media",{})[r]=info
        print(sc, r, info['bytes'],flush=True)
if '--cut-only' in sys.argv:sys.exit()
license_text=(SRC/'CDLA-Permissive-2.0.txt').read_text(encoding="utf-8-sig")
(OUT/'CDLA-Permissive-2.0.txt').write_text(license_text,encoding='utf-8')
sourcefile=SRC/"inputs/holo-all-ranges.json"
rec={v["video_name"]:v for v in read(sourcefile) if v["video_name"] in [it["video"] for it in rows]}
actions={"ASK":"主动询问，请用户补充一项事实或做一次检查。","WAIT":"继续等待，已有的操作或对话会及时给出结果。","ANSWER":"直接回答，现在的信息已经足够。"}
qs={"P":"此刻，助手最合适的行为是什么？","I":"只允许追问一次，哪一句最有用？","U":"结合这条补充信息，直接完成用户委托。"}
items=[];auditbook={}
def label(i):return 'ABCD'[i]
for row in rows:
    s=row["scene"];av=row['media'];j,c=row["times"]["prefix"]
    assert row['pOrder'].count('ASK')==1 and set(row['pOrder'])==set(actions)
    assert len(row['choices'])==len(set(row['choices']))==len(row['reasons'])==4
    assert row['trigger'] is None or (row['trigger']-c>=1 and row['available']>row['trigger'])
    assert row['times']['supplement'][1]<=j or row['times']['supplement'][0]>=c
    assert row['times']['context'][0]<=j<c<=row['times']['context'][1]
    row['timeline']=dict(join=j,cut=c,trigger=row['trigger'],available=row['available'],evidence_window=row['times']['supplement'])
    row['source_member']=row['video']+'/Export_py/Video_pitchshift.mp4'
    ids={e['id']:e for e in rec[row['video']]['events']}
    events=sorted(set(row['source_ids'])|set(row['truth_ids'])|{i for e in row['events'] for i in e[4]})
    row['source_events']=[ids[i] for i in events]
    row['label_status']='demo_mixed_S4_S1' if s=='S4' else 'demo_not_blind_reviewed'
    row['evaluation']={
       "P":dict(options=[actions[z] for z in row['pOrder']],correct_index=row['pOrder'].index('ASK'),label='ASK',reason=row['whyAsk']),
       "I":dict(options=row['choices'],correct_index=row['key'],reference=row['choices'][row['key']],equivalent=row['equivalent'],minimum=row['minimum'],reasons=row['reasons']),
       "U":dict(standard_question=row["choices"][row["key"]],feedback=row['feedback'],type=row['origin'],reference=row['answer'],rubric=row['rubric']),
       "alternative":dict(synthetic=True,feedback=row['cf'],reference=row["cfAnswer"])}
    if s=='S3':row['tone']=measure()
    row['compare']=comparisons(row)
    for f in row["events"]:
        t=row["times"][f[5] if len(f)>5 else "context"]
        assert t[0]<=f[0]<t[1],(s,f)
    for q in 'PIU':
        inp=dict(task_id=s+'-'+q,video=av['prefix']['file'],instruction=row['instruction'],prompt=qs[q])
        if q=='U':inp.update(standard_question=row["choices"][row["key"]],feedback=row['feedback'])
        else:inp['options']=row['evaluation'][q]['options']
        items.append(inp)
    row['stages']=[
        ["候选召回",row['video']+"　·　"+row["kind"]],
        ["声画取证",row["support"]],
        ["任务与缺口",row["slot"]],
        ["取值核验",row['truth']+"　关联原始事件 "+" / ".join('#'+str(e) for e in row["truth_ids"])+"。"],
        ["定位与截断",f"只给 [{j:.2f}, {c:.2f}) 秒。"+(f"原片 {row['trigger']:.2f} 秒出现请求或安排，{row['available']:.2f} 秒可取得完整依据。" if row['trigger'] else "补充依据来自接入前，原片没有这次调取。")],
        ["可见画面",row['visible']],["可听声音",row['heard']],["感知判断","ASK　"+row['whyAsk']],
        ["追问构造",row["choices"][row["key"]]+"　最少需取得的信息为　"+row['minimum']],
        ["选项分析",label(row['key'])+'　'+row['reasons'][row['key']]+"　其余三个选项的反例见问询解析。未做独立盲审。"],
        ["两种回复","原片依据　"+row['feedback']+"　／　反事实　"+row["cf"]],
        ["两种交付",row['answer']+"　／　"+row["cfAnswer"]],["适用边界",row['caution']]]
    for k in ('src','second','post','gain'):row.pop(k,None)
    for k,v in av.items():
        auditbook[v['file']]=dict(sha256=v['sha256'],**audit(MEDIA/Path(v['file']).name,v))
doc=dict(dataset="HoloAssist",release="trainval v1.1",source_url="https://holoassist.github.io/",
         tar="https://hl2data.z5.web.core.windows.net/holoassist-data-release/video_pitch_shifted.tar",
         index="https://hl2data.z5.web.core.windows.net/holoassist-data-release/data-annotation-trainval-v1_1.json",
         annotation_sha256=sha(sourcefile),license="CDLA-Permissive-2.0",version="manual-demo-1",
         note="基于真实片段逐段视听后由助手直接编写。没有调用标注 API，无独立盲审或人工金标。时间为母片秒。授予被测模型的输入仅见 questions.jsonl。",prompts=qs,items=rows)
write(OUT/"annotations.json",doc)
write(OUT/"media-check.json",auditbook)
(OUT/"questions.jsonl").write_text("".join(json.dumps(q,ensure_ascii=False)+"\n" for q in items),encoding="utf-8")
assert len(items)==12 and len(auditbook)==12
def html(single):
    page=(HERE/"page.html").read_text(encoding='utf-8')
    pack={}
    if single:
        for p in MEDIA.iterdir():
            if p.suffix in {".mp4",".jpg"}:
                pack['media/'+p.name]=base64.b64encode(p.read_bytes()).decode('ascii')
    def block(v):return json.dumps(v,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
    return page.replace('@@CSS@@',(HERE/'page.css').read_text(encoding='utf-8')).replace('@@JS@@',(HERE/'page.js').read_text(encoding='utf-8')).replace('@@DATA@@',block(doc)).replace('@@LICENSE@@',block(license_text)).replace('@@PACK@@',block(pack))
(OUT/'index.html').write_text(html(False),encoding='utf-8')
OUT.with_suffix('.html').write_text(html(True),encoding='utf-8')
shutil.copyfile(HERE/'README.md',OUT/'README.md')
with zipfile.ZipFile(OUT.with_suffix('.zip'),'w') as z:
    for p in OUT.rglob('*'):
        if p.is_file():z.write(p,p.relative_to(OUT.parent),compress_type=zipfile.ZIP_STORED if p.suffix=='.mp4' else zipfile.ZIP_DEFLATED)
print("done",len(items), "tasks", OUT.with_suffix('.html').stat().st_size,OUT.with_suffix('.zip').stat().st_size)
