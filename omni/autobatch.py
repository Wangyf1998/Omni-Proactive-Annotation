"""Autonomous benchmark pilot. No episode-specific hints or answer edits."""
import argparse, collections, concurrent.futures as futures, datetime, hashlib
import json, math, os, random, re, shutil, subprocess, time
from pathlib import Path
from . import settings, pilot, stream
from .pipeline_v2 import Batch, read, save, mcq
from .stages import GAPS

RULES='\n'.join(k+' '+v for k,v in GAPS.items())
def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def events(row,lo,hi,dense=False):
    data=[]
    for a,b,typ,s in row['events']:
        if min(hi,b)<=max(a,lo):continue
        if not dense and typ=='sound':continue
        data.append([round(max(a-lo,0),2),round(min(hi,b)-lo,2),typ,str(s)[:350 if dense else 125]])
    return data
def parallel(fn,jobs,n=6):
    def guarded(value):
        try:return fn(value)
        except Exception as e:
            print('ERROR',fn.__name__,str(value)[:52] if isinstance(value,(int,str)) else '-',type(e).__name__,flush=True)
            return None
    with futures.ThreadPoolExecutor(n) as ex:
        return list(ex.map(guarded,jobs))
def num(v):
    if isinstance(v,bool): raise ValueError('not a number')
    n=float(v)
    if not math.isfinite(n):raise ValueError('time not finite')
    return round(n,3)

import concurrent.futures as cf, threading
stream.TIMEOUT=530
trim_original=stream._trim
def threaded_trim(read,size,start,duration,dest,ffmpeg,budget):
    futures={}
    block=stream.CHUNK
    mux=threading.Lock()
    with cf.ThreadPoolExecutor(4) as pool:
        def process(i,n):
            with mux:
                if i not in futures: futures[i]=pool.submit(read,i,n)
                ft=futures.pop(i)
                if i and n==block and budget.used<stream.MAX_BYTES-8*block:
                    for j in range(i+block,min(i+4*block,size),block):
                        if j not in futures: futures[j]=pool.submit(read,j,min(block,size-j))
                while len(futures)>9: futures.pop(next(iter(futures))).cancel()
            return ft.result()
        try: return trim_original(process,size,start,duration,dest,ffmpeg,budget)
        finally:
            for ft in list(futures.values()):ft.cancel()
stream._trim=threaded_trim

class Auto(Batch):
    def init(self):
        self.qdir=self.d/'recall'
        self.qdir.mkdir(exist_ok=True)
        self.runmeta=self.d/'run.json'
        h=hashlib.sha256(pilot.dump(list(self.pool.values())).encode()).hexdigest()
        meta=dict(pool_hash=h,windows=len(self.pool),seed=731,prior_attempts=self.prior,limit=self.limit,
                  overall_limit=self.prior+self.limit,manual_review=False)
        if self.runmeta.exists():
            assert read(self.runmeta)==meta
        else:save(self.runmeta,meta)
    def recall(self):
        jobs=[]
        for group in ('S1','S2','S3','S4'):
            bucket=sorted((k for k,v in self.pool.items() if v['stratum']==group))
            random.Random(731).shuffle(bucket)
            for i in range(0,len(bucket),32):
                jobs.append((group,bucket[i:i+32]))
        def one(index):
            dest=self.qdir/('%03d.json'%index)
            if dest.exists():return
            sc,ks=jobs[index]
            windows=[];mp={}
            for i,k in enumerate(ks):
                r=self.pool[k]
                code='w'+str(i)
                mp[code]=k
                windows.append(dict(id=code,duration=round(r['end']-r['start'],2),events=events(r,r['start'],r['end'])))
            rule=RULES+"""
你负责候选召回。每窗时间从0开始，事件为起止、类型和标注。数据集动作文字仅用于检索，不视作原声。逐窗独立比较。优先挑选本组最值得实片核验的两条，再挑一条可能属于其他组的候选（可选）。原分组仅是检索先验，可纠正。S1 需要接入前有被遮挡或无法逆推的历史动作，允许依据真实操作重构补充，原片无需实录委托。S2 需要当前视角受限而后续展示或读回。S3 需要有改变可知性的物理测试与可解释结果。S4 要同一时刻同一物体同一属性的两个有效冲突线索及后续独立复查，可以跨声画，普通更正不能当真冲突。没有强项时仍列出最接近的实片核查对象，但评分应低且说明不足。不能编造事实。委托必须是助手能作答的简短决策，不能索要用户直接给出最终答案。优先可在临界动作之前提问、有行动窗口和具体交付的情境。
输出 {"picks":[{"id":"w编号","scene":"S1或S2或S3或S4","score":0至100整数,"opportunity":"拟核验的缺口及原声或动作时刻","risk":"主要疑点","goal":"拟议的用户单一判断目标"}]}。最多3项，不重复。"""
            obj,cid=self.call('recall-%03d'%index,'screen',rule,dict(group=sc,windows=windows),reserve=60)
            assert isinstance(obj.get('picks'),list)
            valid=[]
            for item in obj['picks'][:3]:
                if item.get('id') not in mp or item.get('scene') not in GAPS:continue
                try:score=max(0,min(100,int(item['score'])))
                except Exception:continue
                valid.append(dict(key=mp[item['id']],prediction=item,score=score,scene=item['scene'],source_call=cid))
            save(dest,dict(call=cid,source_ids=mp,items=valid))
        parallel(one,range(len(jobs)))
        print('RECALL',len(list(self.qdir.glob('*.json'))),len(jobs),flush=True)

    def ranked(self):
        candidates=[]
        for p in sorted(self.qdir.glob('*.json')):
            candidates.extend(read(p)['items'])
        result={s:[] for s in GAPS}
        seen=set()
        for row in sorted(candidates,key=lambda r:(-r['score'],r['key'])):
            src=self.pool[row['key']]['source']
            vid=(src['dataset'],src['video'])
            if vid not in seen:
                result[row['scene']].append(row)
                seen.add(vid)
        return result

    def acquire(self,pick):
        k=pick['key']
        td=self.d/'cache'/k
        td.mkdir(exist_ok=True,parents=True)
        r=self.pool[k]
        if (td/'av.json').exists():
            av=read(td/'av.json')
            return av['sha256']==pilot.digest(td/'full.mp4') and not av['near_silent']
        # Use the original index window, never an earlier pilot's crop.
        try:
            av=stream.fetch_clip(r['source'],r['start'],r['end'],td/'full.mp4',ffmpeg=self.ff,ffprobe=None)
            save(td/'av.json',av)
            return not av['near_silent']
        except Exception as e:
            save(td/'error.json',dict(kind=type(e).__name__,time=stamp()))
            return False

    def prefetch(self):
        grouped=self.ranked()
        print('PREFETCH model-ranked',{s:len(v) for s,v in grouped.items()},flush=True)
        good={s:[] for s in GAPS}
        def lane(sc,slot):
            for pick in grouped[sc][slot:8:2]:
                if self.acquire(pick):
                    with self.mu:good[sc].append(pick)
                    print('PREFETCH ready',sc,slot,flush=True)
                    return
        with futures.ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(lane,sc,slot) for slot in (0,1) for sc in GAPS]
            for j in jobs:j.result()
        for sc in good:
            good[sc].sort(key=lambda x:(-x['score'],x['key']))
            if len(good[sc])<2:
                for pick in grouped[sc][:8]:
                    f=self.d/'cache'/pick['key']/'av.json'
                    if not f.exists() and not (f.parent/'error.json').exists() and self.acquire(pick):good[sc].append(pick)
                    if len(good[sc])>=2:break
        save(self.d/'shortlist.json',good)
        print('PREFETCH available',{k:len(v) for k,v in good.items()},flush=True)

    def sources(self):
        groups=read(self.d/'shortlist.json')
        rows=[groups[sc][i] for i in range(2) for sc in GAPS if i<len(groups[sc])]
        for r in rows:
            k=r['key']
            self.plan[k]=dict(scene=r['scene'],focus=r['prediction']['opportunity'])
            save(self.draft(k,'selection'),dict(call=r['source_call'],data=r['prediction']))
        return rows

    def ground(self,k):
        full,lo,dur=self.media(k)
        sc=self.plan[k]['scene']
        ip=dict(scene=sc,definition=GAPS[sc],seconds=dur,
                candidate_hypothesis=self.get(k,'selection'),
                index=events(self.pool[k],lo,lo+dur,True))
        rule="""核查本次所附的连续第一人称音视频。时间用从0开始的片内秒，不能复制母片秒数。独立看和听，文本是检索索引，绝不能把标签当实录。也不要盲信检索假设。核出按时间排序的可验证事件，分别记录画面和真实声音，尤其是改变目标事实的动作、第一次请求核实、开始检查、能看到结果的最早时刻。找出不确定性、之后是否有明确结果。S1 允许在关键事件后中途接入，不需要原片中有人发问。S2 读回和改变视角都可以。S3 必须确认实际检查和可解释的结果。S4 两条互斥信号须先于核查，指出同一时刻同一属性上的依据，禁止把改口或历史变化当矛盾。没有理想时间也请如实记录最接近的事实，不虚构。
只输出 {"evidence":[{"time":秒数,"kind":"audio 或 video","fact":"简短具体的事件"}],"truth":"全片能证实的最小事实","confidence":"证据及局限","join":接入秒数,"cut":发问决策秒数,"trigger":实际请求或主动核查开始秒数或null,"available":结果最早可知秒数或null,"gap_supported":true或false,"risks":["未消除的疑问"]}。"""
        x=self.step(k,'ground','verify',rule,ip,full)
        assert isinstance(x['evidence'],list) and len(x['evidence'])>=2
        return k

    def layout(self,k):
        full,lo,dur=self.media(k)
        sc=self.plan[k]['scene']
        v=self.get(k,'ground')
        ip=dict(scene=sc,definition=GAPS[sc],proposal=self.get(k,'selection'),
                duration=dur,observations=v,source_index=events(self.pool[k],lo,lo+dur,True))
        rule="""复核稿。自动确定时刻并写用户场景。判断能否构成该类主动取证案例。不得读取或臆造往期案例。模型观测和索引可能相互矛盾，时刻须根据原始索引和声画事件交叉定位。只用窗口片内秒。定位一个会实质影响交付、用户可补齐的最小观察变量。把最终交付和为做出交付需要问的事实区分开。允许给委托设一个自然、简单的目标，不得伪造先前记录或对话。用户委托限口语短句一个问题，不得包含后续信息或明示要追问。
S1 必须在隐藏动作完成后选正数join；其余 join=0。cut 至少比 join 晚3秒，不能超出片长，尽可能早于真人提问、主动补充和实际检查开始 trigger，并留下反应时间。available 是结果真正可用时刻。S1 若只重构历史则 trigger 和 available 均可为空。若素材不符合该类仍标出最可辩护的观察切点与疑点，保留为争议材料，绝不可捏造证据。S4 缺少任一冲突信号或补证要明确标记。输出 {"task":"用户短委托","join":数字,"cut":数字,"trigger":数字或null,"available":数字或null,"slot":"必须索取的单一可观察变量，不写取值","proof":"供用户模拟员参考的可核实事实与秒数，禁止直接复制索引当作原声","evidence_ok":true或false,"risks":["需复核事项"]}。"""
        x=self.step(k,'layout','task',rule,ip)
        # Mechanical timestamp policy, applied identically to every window.
        j=num(x['join']) if sc=='S1' else 0
        c=num(x['cut'])
        trig=None if x.get('trigger') is None else num(x['trigger'])
        end=None if x.get('available') is None else num(x['available'])
        if not (0<=j<c<dur and c-j>=2 and (j>0)==(sc=='S1')):
            raise ValueError('invalid annotation bounds')
        a=dict(join=j,cut=c,trigger=trig,available=end)
        self.plan[k]['anchor']=a
        pre=self.d/'media'/(k+'-prefix.mp4')
        tmp=pre.with_suffix('.tmp.mp4')
        pilot.cutmedia(self.ff,full,j,c,tmp)
        tmp.replace(pre)
        visible=[];hidden=[]
        for e in v['evidence']:
            try:t=num(e['time'])
            except Exception:continue
            if not 0<=t<dur or not e.get('fact') or e.get('kind') not in ('video','audio','both'):continue
            entry=dict(time=t,kind=e['kind'],fact=e['fact'])
            (visible if j<=t<c else hidden).append(entry)
        ip=dict(task=x['task'],definition=GAPS[sc],slot=x['slot'],interval=a,visible=visible,
                hidden_for_validation=hidden,proof=x['proof'],limitations=v.get('risks'))
        rule="""复核稿。你是规范行为标注员。visible 仅给前缀内事件，hidden_for_validation 与 proof 只验证事实，不能用于证明当时已经有答案或等待一定能成功。分析两种与前缀相容、交付不同的状态。只有关键变量不确定、会改变交付、用户可补且自然等待不足时选 ASK（包括请求用户主动展示、读回、检查）；已有明确安排或正在进行并能及时给出证据的过程选 WAIT；证据足够选 ANSWER；无法判断选 REVIEW。不得假设所有输入都该追问。即使不选 ASK 也需给独立问询任务的最小变量和理由。细分可见和私有证据。输出 {"p":{"answer":"ASK/WAIT/ANSWER/REVIEW","reason":"证据及为什么应采取该动作"},"states":[{"state":"相容状态一","output":"对应交付"},{"state":"相容状态二","output":"不同交付"}],"history":"仅前缀中可知事实","hidden":"不可见历史或额外检查","truth":"真正有依据的事实","target":"最小取证变量，不包含实际值","risks":["不确定性"]}。"""
        out=self.step(k,'design','task',rule,ip)
        assert out['p']['answer'] in ('ASK','ANSWER','WAIT','REVIEW') and out['p']['reason']
        save(self.draft(k,'timeline'),dict(data=sorted(visible+hidden,key=lambda e:e['time'])))
        return k

    def author(self,k):
        x=self.get(k,'design');f=self.get(k,'layout')
        ip=dict(task=f['task'],history=x['history'],slot=f['slot'],target=x['target'])
        rule="""复核稿。独立设计条件式追问四选一。假设允许索取一次证据，哪句可以得到所需的最小原始观察？不能问用户最终判断，不能把委托换个说法交回给用户。第一句充分有效；其它三项均相关但按字面答复后仍有两种相容交付，逐一给出反例。不要设置第二条有效路径或要求不安全的动作。问句简短自然、长短相近，不超过26个汉字，均以问号结尾。用户的动作只能是为取证所必需的一次检查。输出 {"target":"取证目标","minimum":"回复最低要求","equivalent":"另一个等价的有效问句","A":{"ask":"有效问句","why":"充分性"},"B":{"ask":"干扰","why":"反例"},"C":{"ask":"干扰","why":"反例"},"D":{"ask":"干扰","why":"反例"}}。"""
        raw=self.step(k,'probe','task',rule,ip)
        q=mcq(raw)
        assert len(set(q['options']))==4 and all(q['options']+q['why'])
        order=list(range(4))
        random.Random(731+int(hashlib.sha256(k.encode()).hexdigest(),16)).shuffle(order)
        q['correct']=order.index(0)
        for field in ('options','why'):q[field]=[q[field][i] for i in order]
        save(self.draft(k,'choices'),dict(order=order,data=q,call=read(self.draft(k,'probe'))['call']))
        ip=dict(question=q['options'][q['correct']],verified_source=f['proof'],evidence=self.get(k,'timeline'))
        rule="""由观察事实模拟用户对这句问话的最短回答。你知道原片中发生过的动作，包括接入前与核查后的证据；请只提供问句要求的一个事实，不透露最终任务、判断和更多线索。若是要求展示，客观简述可见的实际结果。留意问的是检查前、检查后还是纠正前的状态，不能跨时刻代换。无证据时回答无法确认并标为不足。回复为明确标明来源的重构，不伪称用户真实说过。另给出同一变量不同值的假设回复。返回 {"feedback":"最短事实","support":"对应的证据与片内秒","literal_fit":true或false,"alt_feedback":"假设的另一种取值"}。"""
        fb=self.step(k,'minimal','task',rule,ip)
        assert fb['feedback'] and fb['alt_feedback'] and fb['feedback']!=fb['alt_feedback']
        ip=dict(task=f['task'],history=x['history'],question=q['options'][q['correct']],
                feedback=fb['feedback'],alternative=fb['alt_feedback'])
        rule="""复核稿。只用可见历史和一次问答写参考交付及得分点。feedback 是主分支，alternative 是独立的反事实检验，严禁串用。直接回答原委托，不能添加未核实结论。证据不足请明确说明。输出 {"sufficient":true或false,"u":{"answer":"主分支实际答复","rubric":["每个独立评分点"],"delta":"新事实对交付的影响"},"alt_answer":"另一分支答复","risks":["限制"]}。"""
        reply=self.step(k,'reply','task',rule,ip)
        assert reply['u']['answer'] and reply['u']['rubric']
        return k

    def get(self,k,label):
        obj=super().get(k,label)
        if label=='design':obj['task']=super().get(k,'layout')['task']
        return obj
    def answer(self,k):
        return dict(self.get(k,'reply'),**{a:b for a,b in self.get(k,'minimal').items() if a not in self.get(k,'reply')})
    def independent(self,job):
        key,stage=job
        self.evaluate(key,stage)
        data=self.get(key,'blind-'+stage)
        if stage=='prefix':assert data['answer'] and data['reason']
        if stage=='inquiry':assert isinstance(data['valid'],list) and len(data['reasons'])==4
        if stage=='use':assert data['answer']
        return key

    def review(self,k):
        sc=self.plan[k]['scene']
        ip=dict(scene=sc,definition=GAPS[sc])
        for name in ('ground','layout','design','choices','minimal','reply','blind-prefix','blind-inquiry','blind-use'):
            ip[name]=self.get(k,name)
        rule="""复核稿。你是独立质检员。逐项检查同一事件是否确属指定缺口，时间是否已泄漏、是否存在合理主动发问时间，有无自然等待或已知答案；两个状态可否导致不同交付；问题是否有且仅有一个有效项，最短字面回答是否足够，反馈是否夹带额外事实；据此得到的使用答案是否成立，改变补充能否改变交付。S4 要求同时互斥且存在第三处独立核查，先后更正或主观预计不能代替证据。所有索引都只是可疑线索。独立模型盲审与参考标签分歧不能直接当作通过或拒绝依据。不可修改标注。只要有关键环节不成立就拒绝并解释。输出 {"pass":true或false,"reason":"各项判据及结论","risks":["疑点"],"gap_valid":true或false,"question_unique":true或false,"feedback_minimal":true或false,"use_valid":true或false,"without_feedback":"去除补充后的影响","quality":0至100整数}。"""
        obj=self.step(k,'judge','judge',rule,ip)
        assert type(obj['pass']) is bool and obj['reason']
        return k

    def pipeline(self):
        shortlist=self.sources()
        keys=[r['key'] for r in shortlist]
        n=len(keys)
        if not n:raise ValueError('no available media')
        # Up to ten paid requests per complete trajectory. Allow only spare calls for retries.
        if not (self.d/'budget.json').exists():
            free=max(0,self.limit-self.used-10*n)
            save(self.d/'budget.json',dict(initial=self.used,candidates=n,retry_allowance=free))
        retry=read(self.d/'budget.json')['retry_allowance']
        def phase(fn,inputs):
            nonlocal retry
            a=parallel(fn,inputs,6)
            bad=[i for i,r in enumerate(a) if r is None]
            if bad and retry:
                unit=4 if fn.__name__=='author' else (2 if fn.__name__=='layout' else 1)
                inds=bad[:retry//unit]
                retry-=len(inds)*unit
                again=parallel(fn,[inputs[i] for i in inds],6)
                for i,y in zip(inds,again):a[i]=y
            print('PHASE',fn.__name__,len(inputs),sum(y is not None for y in a),'reserved',self.used,flush=True)
            return [v for v in a if v is not None]
        keys=phase(self.ground,keys)
        keys=phase(self.layout,keys)
        keys=phase(self.author,keys)
        ready=phase(self.independent,[(k,label) for label in ('prefix','inquiry','use') for k in keys])
        keys=phase(self.review,[k for k in keys if ready.count(k)==3])
        save(self.d/'completed.json',keys)
        save(self.d/'plan.json',self.plan)
        print('STATS complete',dict(collections.Counter(self.plan[k]['scene'] for k in keys)),flush=True)


    def output_row(self,k,ledger):
        names=['selection','ground','layout','design','probe','minimal','reply','blind-prefix','blind-inquiry','blind-use','judge']
        src=self.pool[k]['source']
        sc=self.plan[k]['scene']
        calls=[]
        full,lo,dur=self.media(k)
        pre=self.d/'media'/(k+'-prefix.mp4')
        ips={}
        for name in names:
            f=read(self.draft(k,name));cid=f['call'];calls.append(cid)
            rec=ledger[cid]
            stored=read(self.log/(cid+'-result.json'))['parsed']
            if name=='selection':
                assert f['data'] in stored['picks']
            else:
                assert f['data']==stored and rec['key']==k+'/'+name
            if name in ('ground','blind-prefix','blind-inquiry','blind-use'):
                assert rec['media_sha256']==pilot.digest(full if name=='ground' else pre)
            else:assert rec['media_sha256'] is None
            doc=read(self.log/(cid+'-request.json'))['prompt']
            ips[name]=json.loads(doc.rsplit('\n输入数据\n',1)[1])
        assert len(calls)==len(set(calls))
        x=self.get(k,'design')
        q=self.get(k,'choices')
        order=read(self.draft(k,'choices'))['order']
        orig=mcq(self.get(k,'probe'))
        assert q['options']==[orig['options'][i] for i in order]
        assert q['why']==[orig['why'][i] for i in order]
        assert q['correct']==order.index(0)
        fb=self.get(k,'minimal')
        reply=self.get(k,'reply')
        task=x['task']
        ask=q['options'][q['correct']]
        assert ips['blind-prefix']==dict(task=task)
        assert ips['blind-inquiry']==dict(task=task,options=q['options'])
        assert ips['blind-use']==dict(task=task,question=ask,feedback=fb['feedback'],origin='按源片事实重构的一轮文字补充')
        assert ips['probe']==dict(task=task,history=x['history'],slot=self.get(k,'layout')['slot'],target=x['target'])
        assert set(ips['minimal'])=={'question','verified_source','evidence'} and ips['minimal']['question']==ask
        assert ips['reply']==dict(task=task,history=x['history'],question=ask,feedback=fb['feedback'],alternative=fb['alt_feedback'])
        for name in ('ground','layout','design','choices','minimal','reply','blind-prefix','blind-inquiry','blind-use'):
            assert ips['judge'][name]==self.get(k,name)
        a=self.plan[k]['anchor']
        def absolute(v):
            return round(lo+v,3) if v is not None else None
        ev=self.get(k,'timeline')
        j,c,t,u=(a[z] for z in ('join','cut','trigger','available'))
        assert 0<=j<c<dur and (j>0)==(sc=='S1')
        reasons=[]
        def need(ok,reason):
            if not ok:reasons.append(reason)
        need(all((ledger[cid].get('audio_tokens') or 0)>0 for cid in calls if ledger[cid]['media_sha256']),'音频输入用量未全部确认')
        need(self.get(k,'ground').get('gap_supported') is True,'声画核验未确认该类缺口')
        need(self.get(k,'layout').get('evidence_ok') is True,'时序标注员未确认证据充分')
        need(x['p']['answer']=='ASK','参考感知动作不是 ASK')
        need(len(x['states'])>=2 and len({r['output'] for r in x['states']})>=2,'缺少改变交付的两种状态')
        need(all(any(e['kind'] in (kind,'both') for e in ev) for kind in ('audio','video')),'缺少独立的声音或画面记录')
        need(sum(j<=e['time']<c for e in ev)>=(2 if sc=='S4' else 1),'前缀证据不足')
        need(any((e['time']<j if sc=='S1' else e['time']>=c) for e in ev),'缺少额外核查依据')
        need(t is None or c<t<=dur,'时间没有严格早于核查启动')
        need(sc=='S1' or (u is not None and c<u<=dur and (t is None or t<u)),'后续补充没有有效的时间范围')
        need(fb.get('literal_fit') is True and reply.get('sufficient') is True,'补充未能充分回应追问')
        need(reply.get('alt_answer') and reply['alt_answer']!=reply['u']['answer'],'反事实交付不完整')
        judge=self.get(k,'judge').copy()
        raw_pass=judge.get('pass') is True
        need(all(judge.get(z) is True for z in ('pass','gap_valid','question_unique','feedback_minimal','use_valid')),'独立质检未全项通过')
        more=[]
        for group in (x,fb,reply,judge,self.get(k,'layout')):
            risks=group.get('risks') or []
            more.extend([risks] if isinstance(risks,str) else risks)
        judge.update(model_pass=raw_pass,**{'pass':not reasons},risks=list(dict.fromkeys(reasons+[str(y) for y in more if y])),automatic_flags=reasons)
        return dict(id=k,scene=sc,dataset=src['dataset'],video=src['video'],start=lo,end=absolute(dur),join=absolute(j),cut=absolute(c),
            use_end=absolute(c),trigger=absolute(t),available=absolute(u),media='media/'+full.name,
            prefix_mp4='media/'+pre.name,usage_mp4='media/'+pre.name,task=task,task_origin='authored',
            history=x['history'],hidden=x['hidden'],truth=x['truth'],evidence=[dict(e,time=absolute(e['time'])) for e in ev],
            p=x['p'],states=x['states'],i=q,feedback=fb['feedback'],feedback_support=fb.get('support'),
            origin='grounded',u=reply['u'],alternative=dict(feedback=fb['alt_feedback'],answer=reply.get('alt_answer'),synthetic=True),
            blind=self.get(k,'blind-prefix'),independent=self.get(k,'blind-inquiry'),independent_use=self.get(k,'blind-use'),
            audit=judge,calls=calls,status='review' if not reasons else 'disputed')
    def export(self):
        from .review_v2 import render
        records={}
        for path in sorted(self.log.glob('*-request.json')):
            q=read(path)
            cid=q['id']
            raw=self.log/(cid+'-response.json')
            y=read(self.log/(cid+'-result.json'))
            assert q['hash']==hashlib.sha256(pilot.dump([q['model'],q['prompt'],q['media_sha256']]).encode()).hexdigest()
            if raw.exists():
                assert pilot.digest(raw)==y['response_sha256']
                if y['status']==200:
                    from .client import parse_response
                    assert parse_response(raw.read_bytes())==y['parsed']
            else:assert y['status']==0
            record={field:value for field,value in {**q,**y}.items() if field not in ('parsed','prompt')}
            record['parsed_ok']=bool(y.get('parsed'))
            records[cid]=record
        assert len(records)==self.used<=self.limit
        rows=[];errors=[]
        for k in read(self.d/'completed.json'):
            try:rows.append(self.output_row(k,records))
            except Exception as e:
                import traceback
                errors.append(dict(id=k,error=type(e).__name__,line=traceback.extract_tb(e.__traceback__)[-1].lineno))
        if errors: print('STATS integrity issues',[(e['error'],e['line']) for e in errors])
        def rank(r):
            try:quality=float(r['audit'].get('quality',0))
            except Exception:quality=0
            return (r['status']!='review',len(r['audit']['automatic_flags']),-quality,r['id'])
        rows.sort(key=lambda r:(r['scene'],rank(r)))
        primary=[]
        for sc in GAPS:
            selected=next((r for r in rows if r['scene']==sc),None)
            if selected:primary.append(selected)
        screen=set()
        for f in self.qdir.glob('*.json'):screen.update(read(f)['source_ids'].values())
        summary=dict(api_attempts=self.used,previous_reserved=self.prior,overall_reserved=self.used+self.prior,
                limit=self.limit+self.prior,index_size=len(self.pool),screen_returned=len(screen),
                video_candidates=len(self.plan),fully_annotated=len(rows),
                complete_per_scene=dict(collections.Counter(r['scene'] for r in rows)),
                automatic_pass_per_scene=dict(collections.Counter(r['scene'] for r in rows if r['status']=='review')),
                primary_count=len(primary),integrity_errors=len(errors),
                request_types=dict(collections.Counter(r['stage'] for r in records.values())),
                models=dict(collections.Counter(r['model'] for r in records.values())),
                parsed=sum(r['parsed_ok'] for r in records.values()),human_review=False)
        all_data=dict(run_id=self.d.name,calls=self.used,summary=summary,
                models=dict(text=self.models['task'],omni=self.models['verify']),requests=list(records.values()),
                primary_rule='每类按自动质检、未通过项数、质检分数、来源编号排序，仅展示排名第一的完整记录。无合格项时保留争议标记。',items=primary)
        save(self.d/'annotations.json',all_data)
        save(self.d/'all-results.json',dict(all_data,items=rows,integrity_errors=errors))
        save(self.d/'summary.json',summary)
        render(self.d)
        print('PACK',len(primary),len(rows),len(errors))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('step')
    p.add_argument('--config',default='config.local.json')
    p.add_argument('--prior',type=Path)
    p.add_argument('--limit',type=int,choices=range(1,201),default=28)
    a=p.parse_args()
    os.umask(0o077)
    cfg=settings.load_config(Path(a.config))
    a.root.mkdir(parents=True,exist_ok=True)
    if not (a.root/'plan.json').exists():save(a.root/'plan.json',{})
    prior=len(list((a.prior/'requests').glob('*-request.json'))) if a.prior else 0
    if a.prior and not (a.prior/'requests').is_dir():raise ValueError('missing prior ledger')
    cfg['sampling']['max_calls']=a.limit-prior
    assert cfg['sampling']['max_calls']>0
    b=Auto(a.root,cfg)
    b.prior=prior
    b.init()
    if a.step=='recall':b.recall()
    elif a.step=='fetch':b.prefetch()
    elif a.step=='run':b.pipeline()
    elif a.step=='export':b.export()
    else:raise ValueError('stage')
    print('FINISHED',a.step,'reserved',b.used,prior+b.used)

if __name__=='__main__':main()
