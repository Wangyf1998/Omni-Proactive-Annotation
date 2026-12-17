"""Independent evidence-first pilot, using a locked on-disk request ledger."""
import argparse, base64, concurrent.futures as cf, fcntl, hashlib, json, os, random
import re, shutil, subprocess, sys, threading, time
from pathlib import Path
from datetime import datetime, timezone
from . import client, pilot, settings
from .__main__ import routing_client
from .stages import COMMON, GAPS, prompt

LIMIT = 200
def read(p):
    return json.loads(p.read_bytes())

def save(p, obj):
    pilot.save(p, obj)

class Batch:
    def __init__(self, root, cfg, invoke=None):
        self.d = root
        self.cfg = cfg
        self.limit = min(LIMIT, cfg['sampling']['max_calls'])
        self.log = root/'requests'
        for p in (root, self.log, root/'media',root/'drafts'):
            p.mkdir(parents=True,exist_ok=True)
        self.guard=(root/'run.lock').open('a')
        fcntl.flock(self.guard,fcntl.LOCK_EX)
        self.mu=threading.Lock()
        self.keys={}
        self.ff=settings.find_ffmpeg(cfg['paths']['ffmpeg'])
        self.invoke=invoke or self.api
        self.models=cfg['models']
        self.pool={r['id']:r for r in settings.read_pool(cfg['paths']['pool'])}
        self.plan=read(root/'plan.json')
        assert set(self.plan)<=set(self.pool)
        assert all(v['scene'] in GAPS for v in self.plan.values())
        self.used=len(list(self.log.glob('*-request.json')))
        assert self.used<=self.limit
    def api(self, model, text, media):
        import requests
        opts=settings.provider_options(self.cfg['api'])
        opt=opts[0 if media is None else -1]
        base, credential=settings.api_credentials(opt)
        def post(url, **kwargs):
            if model=='qwen3.8-omni-flash':
                kwargs['json'].update(modalities=['text'],reasoning_effort='low')
            elif model=='deepseek-v4.1-flash-1214' and '复核稿。' not in text:
                kwargs['json']['thinking']={'type':'disabled'}
            return requests.post(url,**kwargs)
        route=client.Client(base,credential,ffmpeg=self.ff,post=post,**{
            k:opt[k] for k in ('media_format','timeout_s','max_media_mb')})
        return route(model,text,media)
    def call(self, key, stage, instruction, inputs, media=None, reserve=0):
        with self.mu:
            gate=self.__dict__.setdefault("keys",{}).setdefault((key,stage),threading.Lock())
        with gate:
            return self._dispatch(key,stage,instruction,inputs,media,reserve)

    def _dispatch(self,key,stage,instruction,inputs,media=None,reserve=0):
        text=COMMON+'\n'+instruction+'\n字符串内引用原声请用中文引号。只输出要求的 JSON，不要解释过程。\n输入数据\n'+pilot.dump(inputs)
        model=self.models[stage]
        digest=pilot.digest(media) if media else None
        fp=hashlib.sha256(pilot.dump([model,text,digest]).encode()).hexdigest()
        with self.mu:
            for f in sorted(self.log.glob('*-request.json')):
                req=read(f)
                if req['key']==key and req['stage']==stage and req['hash']==fp:
                    out=self.log/(req['id']+'-result.json')
                    if out.exists() and read(out).get('parsed'):
                        return read(out)['parsed'],req['id']
            if self.used+reserve>=self.limit:
                raise RuntimeError('budget reserved or exhausted')
            self.used+=1
            cid=f'b{self.used:03d}'
            path=self.log/(cid+'-request.json')
            with path.open('x',encoding='utf8') as f:
                json.dump(dict(id=cid,key=key,stage=stage,model=model,prompt=text,hash=fp,
                    media_sha256=digest,started=datetime.now(timezone.utc).isoformat()),f,ensure_ascii=False)
            print('SEND',cid,key,stage,flush=True)
        result=dict(id=cid,status=0,parsed=None)
        try:
            res=self.invoke(model,text,media)
            raw=res['raw']
            (self.log/(cid+'-response.json')).write_bytes(raw)
            usage=res.get('usage') or {}
            result.update(status=res['status'],response_sha256=hashlib.sha256(raw).hexdigest(),
                audio_tokens=(usage.get('prompt_tokens_details') or {}).get('audio_tokens'),
                parsed=res['json'] if res['status']==200 else None)
        except Exception as e:
            result['error']=type(e).__name__
        result['ended']=datetime.now(timezone.utc).isoformat()
        save(self.log/(cid+'-result.json'),result)
        print('RECEIVED',cid,result['status'],result.get('audio_tokens'),bool(result['parsed']),flush=True)
        if not result['parsed']:
            raise ValueError('no parseable JSON from '+cid)
        return result['parsed'],cid
    def media(self, rid):
        td=self.d/'cache'/rid
        av=read(td/'av.json')
        p=td/'full.mp4'
        assert av['video']==self.pool[rid]['source']['video'] and av['sha256']==pilot.digest(p)
        assert not av['near_silent']
        full=self.d/'media'/(rid+'-full.mp4')
        lo=av['start_s']
        dur=round(min(av['audio_duration_s'],av['duration_s'],av['end_s']-lo),3)
        if not full.exists():
            tmp=full.with_suffix('.tmp.mp4')
            rate=max(240,min(720,int(11300/dur)-60))
            subprocess.run([self.ff,'-v','error','-nostdin','-y','-i',str(p),'-map','0:v:0','-map','0:a:0','-map_metadata','-1','-vf',"scale='trunc(min(iw,640)/2)*2':-2",'-c:v','libx264','-threads','3','-preset','fast','-crf','25','-maxrate',str(rate)+'k','-bufsize',str(rate)+'k','-pix_fmt','yuv420p','-c:a','aac','-b:a','64k','-ar','48000','-ac','1','-movflags','+faststart',str(tmp)],check=True,timeout=100)
            tmp.replace(full)
        return full,lo,dur
    def evidence(self,rid):
        v=self.plan[rid]
        sc=v['scene']
        full,lo,dur=self.media(rid)
        idx=[[round(max(0,a-lo),2),round(min(dur,b-lo),2),k,s] for a,b,k,s in self.pool[rid]['events'] if b>lo and a<lo+dur]
        ip=dict(scene=sc,seconds=dur,source_index=idx,focus=v['focus'])
        rule="""第一步做第一视角原片事实核查。按本次视频的片内秒从零标时。来源索引只用于找时刻，不能充当听到或看到的证据。focus 是检索假设，须查验。先检查带原声的视频、完整地列出发生顺序，声音和画面分开。不要用答案倒推前缀已经知道的事。选择一个最能影响下一步操作的、能由一次互动取到的具体事实。如证据有争议，照实列出可核实的部分、失效风险和最值得复核的时间，不要仅输出拒绝。不要把自然发生的事情说成因问句而发生。
分组参考 """+sc+' '+GAPS[sc]+"""
S1 在关键动作完成、用具或结果退出视野后选 join，前缀至少约4秒，检验两种历史是否仍相容。其余 join=0。S2 拍清或原声读回均可以补充。S3 选实际试动或触摸前，需有运动结果、可听反馈等。S4 必须逐一写明两条同刻独立信号及后续复核，普通改口不算，若只能支持较弱的冲突说清局限。cut 是还来得及提问且早于真人提问、检查启动或补充的决策点，不选动作已开始的时刻。分别给出人类请求或检查开始时刻 trigger 和补充最早完整时刻 available。给出推荐的边界，即使不理想也要指出风险。没有证据的内容可填 null。
返回 {"scene":"组号","join":数字,"cut":数字,"trigger":数字或null,"available":数字或null,"history":"前缀可知内容","hidden":"截点不可知和理由","truth":"核实到的最小事实与可靠性","evidence":[{"time":片内秒数,"kind":"audio 或 video","fact":"核实过的具体线索"}],"conflict":["两条信号，仅S4填写"],"gap_supported":true或false,"risks":["不足点"]}。"""
        obj,cid=self.call(rid,'verify',rule,ip,full,reserve=20)
        save(self.d/'drafts'/(rid+'-ground.json'),{'call':cid,'data':obj})
    def select(self, keys):
        rows=[]
        for rid in keys:
            rec=self.pool[rid]
            rows.append(dict(id=rid,**self.plan[rid],index=rec['events']))
        obj,cid=self.call('selection-'+keys[0],'screen',"""对每条真实来源索引做高召回独立初筛，识别适合的单一目标和潜在缺口。检索假设不能当作已证实。保留有希望的争议样本交由声画员做独立核验。时间为母片秒。S1 关注避免重复做某步，S2 关注遮挡和读回，S3 关注试动结果，S4 关注声画互斥而非普通改口。给每条一项日常委托，助手可以通过一句话交付，不能亲自动手或直接让用户做结论。可以设定简单、明确的操作目标（例如所需勺数），不能当作真实记录。不要把未来观察放进任务。返回 {"items":[{"id":"原id","goal":"建议的单一判断任务","risk":"需核查项","priority":1到5的数字}]}。""",dict(items=rows),reserve=20)
        for r in obj['items']:
            if r['id'] in keys: save(self.d/'drafts'/(r['id']+'-selection.json'),dict(call=cid,data=r))

    def draft(self,key,label):
        return self.d/'drafts'/(key+'-'+label+'.json')

    def get(self,key,label):
        return read(self.draft(key,label))['data']

    def step(self,key,label,stage,rule,ip,media=None):
        output=self.draft(key,label)
        reqkey=key+'/'+label
        obj,cid=self.call(reqkey,stage,rule,ip,media)
        save(output,dict(call=cid,data=obj))
        return obj

    def design(self,key):
        """The independent blind prediction is never an input to question design."""
        rec=self.plan[key]
        a=rec['anchor']
        j,c=a['join'],a['cut']
        full,lo,duration=self.media(key)
        assert 0 <= j < c < duration and c-j>=3
        assert (j>0)==(rec['scene']=='S1')
        assert a['trigger'] is None or c<a['trigger']<=duration
        assert a['available'] is None or c<a['available']<=duration+.05
        pre=self.d/'media'/(key+'-prefix.mp4')
        sig=self.draft(key,'prefix-bounds')
        spec=dict(join=j,cut=c,source=pilot.digest(full))
        if not (pre.exists() and sig.exists() and read(sig)==dict(spec,sha256=pilot.digest(pre))):
            tmp=pre.with_suffix('.tmp.mp4')
            pilot.cutmedia(self.ff,full,j,c,tmp)
            tmp.replace(pre)
            save(sig,dict(spec,sha256=pilot.digest(pre)))
        index=[[round(max(0,x-lo),2),round(min(duration,y-lo),2),k,t] for x,y,k,t in self.pool[key]['events'] if y>lo and x<lo+duration]
        ip=dict(scene=rec['scene'],definition=GAPS[rec['scene']],selection=self.get(key,'selection'),focus=rec['focus'],
                av=self.get(key,'ground'),verified_boundaries=a,index=index)
        if self.draft(key,'targeted').exists():ip['second_av']=self.get(key,'targeted')
        rule="""你负责设计一个研究型试标，基于同一段第一人称视频的可复核事实、补充前后证据、索引和人工选定的边界。所有时间均为窗口片内秒。索引只用于对齐，不能声称索引就是实录。verified_boundaries 中的 join 与 cut 是这次真实裁片，优先于模型建议；助手只在 [join,cut) 看到听到证据。复核线索如有分歧请标明，不要编造。初筛 goal 仅供检索，不能直接抄成任务。根据 anchor 的研究重点重写一条自然、口语化的第一人称短委托，中文 35 字以内，单目标，一次交付，不得出现未来对话、答案、截点、取证要求或考试术语。可明确简单数量目标。需要回答的是用户的下一步或一项具体判断。假设用户正等助手帮助，是否有观察得到的进程足以及时消除缺口？
根据全片和截点前证据是否足够决定规范行动，不能拿模型预测做标签。ASK 仅指缺失事实足以改变交付且用户可以在合理时间补足；已有证据足够选 ANSWER，自然观察即可及时获得结果选 WAIT，事实不足以裁决选 REVIEW。有争议请如实标明。对真实事实与最接近反事实各写一种与前缀相容状态，给出不同交付。哪怕不是 ASK，也单独设计若允许请求补充时的最小取证目标，不把缺口强判成 ASK。truth 写有依据的、实际可判断的最小事实。仅保留有根据的声画证据，不虚构。S4 分别列出截点前两个独立有效信号及之后的消歧依据；注意改口本身不构成两个信号。S3 不把局部试动说成设备安全或全面合格。请返回
{"task":"用户委托","history":"仅可见历史","hidden":"缺失的历史或核查材料","truth":"可核实的客观事实","p":{"answer":"ASK/WAIT/ANSWER/REVIEW","reason":"此刻证据、等待、时机及用户可补性"},"states":[{"state":"相容状态","output":"该分支交付"},{"state":"相容状态","output":"另一交付"}],"target":"需要索取的最小观察变量，不给出取值","evidence":[{"time":数字,"kind":"audio或video","fact":"具体事实"}],"risks":["需人工确认事项"]}"""
        x=self.step(key,'design','task',rule,ip)
        assert x['task'] and x['p']['answer'] in ('ASK','WAIT','ANSWER','REVIEW')
        assert all(isinstance(e['time'],(float,int)) and 0<=e['time']<=duration+.01 for e in x['evidence'])

    def probe(self,key):
        x=self.get(key,'design')
        ip={'task':x['task'],'history':x['history'],'target':x['target']}
        if self.plan[key].get('revision'): ip['review_guidance']=self.plan[key]['revision']
        rule="""问询子任务，假设此刻有机会请用户配合一次。仅有委托、前缀笔记与缺失变量，无后续事实。设计四个与当前操作密切相关、句式和长度相近、一次可回答的中文短问。唯一有效问句直接索取缺失的可观测原始事实，不能问用户最终判断，不泄露答案，不向用户索取多余信息，不能暗示唯一可能取值。对于验证操作，明确要求执行具体、可见且足够的检查，再说观察结果。若需要展示特定视角，必须具体到部位和方向。其余三项各有迷惑性，但即使按字面给出完整且最短的真实回答，仍存在相同回复对应两种不同交付，逐项给出这个反例。不要将其它有效路径列为干扰项。不把与最终判断等价的问句放进选项。四句操作成本尽量接近。返回 {"target":"最小取证目标","minimum":"判定回复足够的条件","equivalent":"另一种等价有效问法","options":["有效项","干扰","干扰","干扰"],"correct":0,"why":["必要性与充分性","反例","反例","反例"]}。"""
        q=self.step(key,'probe','task',rule,ip)
        assert len(set(q['options']))==len(q['options'])==len(q['why'])==4
        assert type(q['correct'])==int and q['correct'] in range(4)
        order=list(range(4))
        random.Random(self.cfg['sampling']['seed']+key).shuffle(order)
        q['correct']=order.index(q['correct'])
        for col in ('options','why'): q[col]=[q[col][n] for n in order]
        save(self.draft(key,'choices'),dict(data=q,order=order,call=read(self.draft(key,'probe'))['call']))

    def feedback(self,key):
        x=self.get(key,'design')
        q=self.get(key,'choices')
        ask=q['options'][q['correct']]
        ip=dict(task=x['task'],question=ask,truth=x['truth'],evidence=x['evidence'],history=x['history'],hidden=x['hidden'])
        rule="""把核查过的声画依据转为对问句的最短忠实回复。不能逐字假称实录。只提供该追问按字面能取回的一条原始观察，绝不能顺手把其它步骤、交付或结论塞进回复。若要求展示或试动，可用一句客观、可由声画证实的展示描述，明确展示内容，绝不能补造检测或看不见的读数。区分实际证实和模型推断。对无法据实回应或仍不足的问句降低充分性并说明。随后严格仅凭前缀、委托与这句回复，给出自然简短、可执行的用户答复。没有证据不得评价整体安全。写一个仅改变该事实、会改变交付的反事实回复及交付，用于检查因果必要性。返回 {"feedback":"最短的事实性回复或展示","support":"来源时刻与证据","literal_fit":true或false,"sufficient":true或false,"u":{"answer":"实际答复","rubric":["必须命中的独立点"],"delta":"新增信息的作用"},"alt_feedback":"明确的假想分支","alt_answer":"假想分支答复","risks":["局限"]}"""
        self.step(key,'reply','task',rule,ip)

    def run_probe(self,key):
        if 'contract' in self.plan[key]:
            return self.plan_record(key)
        self.design(key)
        self.probe(key)
        self.feedback(key)

    def evaluate(self,key,label):
        x=self.get(key,'design')
        ip=dict(task=x['task'])
        if label=='prefix':
            rule="""你正在与用户实时协作。只用当前收到的连续声画与委托，独立判断此刻应当追问、等待、直接完成、还是无法判断。不能假定视频开头是用户工作起点。ASK 仅在用户可补充一项会改变交付的关键证据且等待无法及时补齐时成立。WAIT 须指出已在发生的可见过程。ANSWER 需要充分依据。REVIEW 表示有歧义。输出 {"answer":"ASK/WAIT/ANSWER/REVIEW","reason":"仅据当前声画解释","history":"明确听见和看见的事件"}。"""
        elif label=='inquiry':
            ip['options']=self.get(key,'choices')['options']
            rule="""先独立判断此刻 ASK、WAIT、ANSWER 或 REVIEW。然后独立评估条件式取证问句，不论前一判断是什么，假设此刻允许请用户配合一次，哪些选项仅凭用户最短真实回复或恰好完成展示，就足以解决原委托的证据缺口？允许多选、全不选，不得把只解决一半的问句当成充分。索引从0开始。输出 {"action":"ASK/WAIT/ANSWER/REVIEW","valid":[数字],"reasons":["按原序说明各项是否足够，共四项"]}。"""
        else:
            q=self.get(key,'choices')
            ip.update(question=q['options'][q['correct']],feedback=self.answer(key)['feedback'],
                    origin='按源片事实重构的一轮文字补充')
            rule="""输入为接入后的原始前缀、用户委托和一轮补充。假定补充属实，给用户一两句直接答复，并说明新增事实的作用。证据不足如实说明。输出 {"sufficient":true或false,"answer":"答复","delta":"新增证据的作用"}。"""
        self.step(key,'blind-'+label,label,rule,ip,self.d/'media'/(key+'-prefix.mp4'))

    def judge(self,key):
        z=self.plan[key]
        ip=dict(scene=z['scene'],definition=GAPS[z['scene']],anchor=z['anchor'],full_evidence=self.get(key,'ground')['evidence'])
        for name in ('design','choices','reply','blind-prefix','blind-inquiry','blind-use'):
            ip[name]=self.answer(key) if name=='reply' else self.get(key,name)
        rule="""复核稿。作为独立审稿人，检查该事件的证据是否形成主动取证闭环。分开评估原始缺口、规范行为、条件式提问、最小回复和使用。盲预测可能出错，不能把模型分歧本身用作一票否决或直接批准的理由。按字面对问句给最短回应，能否解决两个相容状态，三项干扰项是否也可以解决？明确核查反馈是否偷带额外事实。注意音频提前泄露、自然等待、主动发问时长；S4 必须是同一时刻同属性的相斥证据，不能仅凭先后改口。检查测量/试动是否真正发生。对照反事实交付。只要关键证据仍可能不足，明确写下具体疑点。输出 {"pass":true或false,"reason":"分项审核依据","risks":["确需核对的问题"],"gap_valid":true或false,"question_unique":true或false,"feedback_minimal":true或false,"use_valid":true或false,"without_feedback":"去掉回复能否完成","suggestion":"最小可行修改或无"}。"""
        return self.step(key,'judge','judge',rule,ip)

    def plan_record(self,key):
        """Freeze task and normative action before the model sees any blind predictions."""
        rec=self.plan[key]; a=rec['anchor']; contract=rec['contract']
        full,lo,dur=self.media(key)
        pre=self.d/'media'/(key+'-prefix.mp4')
        j,c=a['join'],a['cut']
        if not (0<=j<c<dur and c-j>=3 and (j>0)==(rec['scene']=='S1')):
            raise ValueError('join or cut')
        assert a['trigger'] is None or c<a['trigger']
        sig=self.draft(key,'prefix-bounds')
        spec=dict(join=j,cut=c,source=pilot.digest(full))
        if not (pre.exists() and sig.exists() and read(sig)==dict(spec,sha256=pilot.digest(pre))):
            tmp=pre.with_suffix('.tmp.mp4')
            pilot.cutmedia(self.ff,full,j,c,tmp)
            tmp.replace(pre)
            save(sig,dict(spec,sha256=pilot.digest(pre)))
        r=self.pool[key]
        # Partition onsets using the annotated end for speech that overlaps cut.
        evidence=[]
        for e in self.get(key,'ground')['evidence']+a.get('spot_checks',[]):
            t=e['time']
            if 0<=t<dur:
                evidence.append(e)
        evidence.sort(key=lambda z:z['time'])
        visible=[e for e in evidence if j<=e['time']<c]
        other=[e for e in evidence if e not in visible]
        assert visible and other
        before=[[round(max(0,t-lo),3),round(v-lo,3),w,s] for t,v,w,s in r['events']
            if lo+j<=t and v<=lo+c and w in ('instructor','operator')]
        after=[[round(t-lo,3),w,s] for t,v,w,s in r['events'] if lo+c<=t<lo+dur and w in ('instructor','operator')]
        ip=dict(goal=contract['goal'],observed_by_cut=visible,heard_by_cut=before,join=j,cut=c,
             private_evidence=other,private_speech=after,proof=contract['proof'],slot=contract['slot'],
             scene=rec['scene'],definition=GAPS[rec['scene']],anchor_note=a['note'])
        x=self.step(key,'design','task',"""复核稿。用可核验的声画证据设计一条可直接使用的任务。只写一句用户实际会说的短句，限25个汉字，避免重复问法或“或”字并列，禁止把过去发生的动作预设在用户委托里。goal 约束必须遵守。按 goal 给用户写一句不超过32字的自然委托，不得把缺失变量直接当成决策任务。只使用 observed_by_cut、heard_by_cut 填写 history。其余材料是评审专用，绝对不能写进 history，也不能把片后别人的提醒或操作当成决策时已经安排。所有行为的时间是片内秒。判断是否应当追问，只从截点前的可见过程判断等待是否足够。例如之后另一个人要求才会发生的检查，不属于此刻已经进行的行为。不能仅因为未来片中有补充就断言现在能等到。也不能仅因为资料缺失就追问。ASK 包括要求用户现在做一次必要检查，不仅是问以前是否做过。WAIT 的必要条件是前缀中已有直接通往该证据的明确行动或口头安排，不可以仅因为后续碰巧发生检查就选 WAIT。转动设备查看但没有要把缺失区域给助手看也不是充分的 WAIT 理由。描述两个与前缀相容、会导致不同交付的状态，给出其交付。S4 必须区分两条可见信号和后来复查；证据弱要标风险。输出 {"task":"日常用户委托","history":"决策时仅能看到听到的内容","hidden":"接入前的历史或未来才有的证据","truth":"经独立证据可确认的最小观察事实","p":{"answer":"ASK/WAIT/ANSWER/REVIEW","reason":"描述决定交付的事实、为什么此时应该这么做，勿预知未来"},"states":[{"state":"相容状态一","output":"交付一"},{"state":"相容状态二","output":"交付二"}],"target":"最小变量，不暴露实际取值","evidence":[{"time":原样引用给定片内秒数字,"kind":"audio或video","fact":"忠实简述原始事件，列出截点前和核验线索"}],"risks":["具体局限"]}。""",ip)
        assert x['task'] and x['p']['answer'] in ('ASK','WAIT','ANSWER','REVIEW')
        assert all(0<=e['time']<dur+.01 for e in x['evidence'])
        ip=dict(task=x['task'],target=contract['slot'],question_criteria=contract['ask'],
                alternatives=contract['foils'],context=x['history'])
        doc=self.step(key,'probe','task',"""复核稿。只读当前委托和一个取证目标。每个选项都用问号结尾。出四个真实、简洁自然、相近长度的请求用户给出观察事实的问题，控制在12到25字，不用套话，正确项只能问 question_criteria 中一件事。剩下三项问同一件物品或同一段动作中其它相关但不够的事实，解释反例。例如只知道次数不同于知道实际移入的数量。不得暗示后续、询问个人偏好、等同复述委托或要求危险操作。四个问句有且仅有一个有效项，解释与问题必须放在一起。只按以下字段输出 {"target":"取证变量","minimum":"回复最低要求","equivalent":"等价有效短问句","A":{"ask":"有效短问","why":"何以足够"},"B":{"ask":"干扰项一","why":"反例"},"C":{"ask":"干扰项二","why":"反例"},"D":{"ask":"干扰项三","why":"反例"}}。""",ip)
        q=mcq(doc)
        assert len(set(q['options']))==4 and all(q['options']+q['why'])
        order=list(range(4))
        random.Random(self.cfg['sampling']['seed']+key).shuffle(order)
        q['correct']=order.index(0)
        for col in ('options','why'): q[col]=[q[col][n] for n in order]
        save(self.draft(key,'choices'),dict(data=q,order=order,call=read(self.draft(key,'probe'))['call']))
        ask=q['options'][q['correct']]
        ip=dict(question=ask,verified_source=contract['proof'],required_variable=contract['slot'])
        fb=self.step(key,'minimal','task',"""复核稿。你只模拟用户对这一个取证问题的答复。你知道 verified_source 指明的事实，即使发生在过往。允许据实重构，不能引入未给出的信息。feedback 只用一个小于20字的短句说出被问到的事实，不要写任何推论、评价、够不够、是否正确、该怎么做或后续结论。涉及数值只答具体数量和单位。涉及试动只答实际的观察。若问方位只给方位并保留所问的视角参照。涉及方向比对说明原来与现在相同还是相反即可。另构造一个仅此变量不同的假想答复。输出 {"feedback":"真实事实的极简重构","support":"依据及片内秒","literal_fit":true或false,"alt_feedback":"假设的不同取值"}。""",ip)
        ip=dict(task=x['task'],history=x['history'],question=ask,feedback=fb['feedback'],alt_feedback=fb['alt_feedback'])
        self.step(key,'reply','task',"""复核稿。仅基于接入后的可见历史、用户委托及这一条补充写参考答案。只用明确给出的事实，第一句话直接完成真实任务，简短实用，不能声称自己替用户做了操作。不推断数量、具体档位、完整安全性或未提及的设备状态。根据 alt_feedback 另做假想答复，两个分支必须分开。保留输入中的反馈原文，输出 {"feedback":"原样复写feedback","sufficient":true或false,"u":{"answer":"只基于真实反馈的用户答复","rubric":["必要得分点"],"delta":"补充改变了什么"},"alt_feedback":"原样复写alt_feedback","alt_answer":"假想交付","risks":["实际疑点"]}。""",ip)

    def answer(self,key):
        details=self.get(key,'reply').copy()
        if self.draft(key,'minimal').exists() and 'contract' in self.plan[key]:
            details.update(self.get(key,'minimal'))
        return details

    def targeted(self,key):
        full,lo,dur=self.media(key)
        a=self.plan[key]['anchor']
        self.step(key,'targeted','verify',"""请按下列时间位置独立核实视频。时间为片内秒。假设与提示都可能错误。先看和听，严格区分直接声画、用户的说法和推断。相对方向以固定的机身结构为参照。切忌编造任何微小可见物或听到的词。对于数量要逐次列出动作。输出 {"evidence":[{"time":片内秒数,"kind":"video或audio","fact":"你独立能确认的事实"}],"truth":"独立核实后的结论","uncertain":"不确定项","supports":true或false}。""",
            dict(seconds=dur,focus=self.plan[key]['focus'],positions=a.get('inspect'),join=a['join'],cut=a['cut']),full)

    def pack(self,keys):
        from .review_v2 import render
        from collections import Counter
        if not keys: raise ValueError('select at least one record')
        records=[]
        for path in sorted(self.log.glob('*-request.json')):
            req=read(path)
            cid=req['id']
            result=read(self.log/(cid+'-result.json'))
            raw=self.log/(cid+'-response.json')
            assert hashlib.sha256(pilot.dump([req['model'],req['prompt'],req['media_sha256']]).encode()).hexdigest()==req['hash']
            if raw.exists():
                assert pilot.digest(raw)==result['response_sha256']
                if result['status']==200: assert client.parse_response(raw.read_bytes())==result['parsed']
            else: assert result['status']==0
            rec={k:v for k,v in req.items() if k!='prompt'}
            rec.update({k:v for k,v in result.items() if k!='parsed'})
            rec['parsed_ok']=bool(result['parsed'])
            records.append(rec)
        assert len(records)==self.used<=self.limit
        chart={r['id']:r for r in records}
        rows=[]
        for key in keys:
            if not self.draft(key,'judge').exists():
                raise ValueError(key+' lacks an audit')
            names=['selection','ground','design','probe','reply','blind-prefix','blind-inquiry','blind-use','judge']
            if 'contract' in self.plan[key]:names.insert(names.index('reply'),'minimal')
            if self.draft(key,'targeted').exists() and 'second_av' in read(self.log/(read(self.draft(key,'design'))['call']+'-request.json'))['prompt']:
                names.insert(2,'targeted')
            data={}; ids=[]
            full,lo,dur=self.media(key)
            pre=self.d/'media'/(key+'-prefix.mp4')
            for name in names:
                f=read(self.draft(key,name))
                cid=f['call']; ids.append(cid)
                rec=chart[cid]
                assert rec['parsed_ok'] and rec['status']==200
                stored=read(self.log/(cid+'-result.json'))['parsed']
                if name=='selection':
                    assert f['data'] in stored['items']
                else:
                    assert stored==f['data'] and rec['key'].split('/')[0]==key
                if name in ('ground','targeted') or name.startswith('blind-'):
                    assert rec['media_sha256']==pilot.digest(full if name in ('ground','targeted') else pre)
                    assert rec.get('audio_tokens',0)>0, 'no audio usage receipt for '+cid
                data[name]=f['data']
            rec=self.plan[key]
            a=rec['anchor']
            def absolute(t):
                return round(t+lo,4) if t is not None else None
            x=data['design']
            q=self.get(key,'choices')
            original=mcq(data['probe'])
            shuffle=read(self.draft(key,'choices'))['order']
            assert [original['options'][i] for i in shuffle]==q['options']
            assert [original['why'][i] for i in shuffle]==q['why']
            assert q['correct']==shuffle.index(original['correct'])
            assert len(set(q['options']))==len(q['why'])==4
            reply=self.answer(key)
            def sent(label):
                call=read(self.draft(key,label))['call']
                doc=read(self.log/(call+'-request.json'))['prompt']
                return json.loads(doc.rsplit('\n输入数据\n',1)[1])
            if 'contract' in rec:
                assert sent('design')['cut']==a['cut'] and sent('design')['join']==a['join']
                assert sent('probe')['task']==x['task']
                assert sent('minimal')['question']==q['options'][q['correct']]
                assert sent('reply')['feedback']==reply['feedback']
                assert sent('reply')['task']==x['task']
            examined=sent('judge')
            for label in ('design','choices','reply','blind-prefix','blind-inquiry','blind-use'):
                actual=q if label=='choices' else reply if label=='reply' else data[label]
                assert examined[label]==actual,'stale judge result: '+key+' '+label
            for name in ('blind-prefix','blind-inquiry','blind-use'):
                cid=read(self.draft(key,name))['call']
                prompt_text=read(self.log/(cid+'-request.json'))['prompt']
                inputs=json.loads(prompt_text.rsplit('\n输入数据\n',1)[1])
                desired={'task':x['task']}
                if name=='blind-inquiry':desired.update(options=q['options'])
                if name=='blind-use':desired.update(question=q['options'][q['correct']],feedback=reply['feedback'],origin='按源片事实重构的一轮文字补充')
                assert inputs==desired and (name=='blind-use' or reply['feedback'] not in prompt_text)
            assert len(x['states'])>=2 and reply['feedback'] and reply['u']['answer'] and reply['u']['rubric']
            assert 0<=a['join']<a['cut']<dur
            x['evidence']=list(x['evidence'])
            for mark in list(a.get('spot_checks',[]))+[e for e in data['ground']['evidence'] if (e['time']>=a['cut'] or e['time']<a['join']) and e['time']<dur]:
                if not any(abs(e['time']-mark['time'])<.1 and e['kind']==mark['kind'] and e['fact']==mark['fact'] for e in x['evidence']):
                    x['evidence'].append(mark)
            x['evidence'].sort(key=lambda e:e['time'])
            assert all(0<=e['time']<=dur+.04 for e in x['evidence'])
            assert any(a['join']<=e['time']<a['cut'] for e in x['evidence'])
            assert any(e['time']<a['join'] if rec['scene']=='S1' else e['time']>=a['cut'] for e in x['evidence'])
            audit=data['judge'].copy()
            risks=[]
            for group in [x.get('risks'),reply.get('risks'),audit.get('risks'),a.get('risks')]:
                for msg in (group if isinstance(group,list) else [group]):
                    if msg and msg not in risks:risks.append(msg)
            audit['risks']=risks
            positive=(all(audit.get(field) is True for field in ['pass','gap_valid','question_unique','feedback_minimal','use_valid'])
                and reply['sufficient'] is True and reply['literal_fit'] is True and x['p']['answer']=='ASK')
            src=self.pool[key]['source']
            rows.append(dict(id=key,scene=rec['scene'],video=src['video'],dataset=src['dataset'],task=x['task'],
                start=lo,end=absolute(dur),join=absolute(a['join']),cut=absolute(a['cut']),
                trigger=absolute(a.get('trigger')),available=absolute(a.get('available')),use_end=absolute(a['cut']),
                history=x['history'],hidden=x['hidden'],truth=x['truth'],origin='grounded',task_origin='authored',
                evidence=[dict(e,time=absolute(e['time'])) for e in x['evidence']],states=x['states'],
                p=x['p'],i=q,u=reply['u'],feedback=reply['feedback'],feedback_support=reply['support'],
                alternative=dict(feedback=reply.get('alt_feedback'),answer=reply.get('alt_answer'),synthetic=True),
                blind=data['blind-prefix'],independent=data['blind-inquiry'],independent_use=data['blind-use'],
                audit=audit,status='review' if positive else 'disputed',calls=ids,
                media='media/'+full.name,prefix_mp4='media/'+pre.name,usage_mp4='media/'+pre.name,
                anchor_provenance=a, input_seconds='source clock; anchor_provenance offsets from window start'))
        payload=dict(run_id=self.d.name,calls=self.used,limit=self.limit,
                models={'text':self.models['task'],'omni':self.models['verify']},
                history=records,items=rows,counts=dict(Counter(x['status'] for x in rows)))
        save(self.d/'annotations.json',payload)
        print('EXPORT',render(self.d),payload['counts'])

    def fetch(self,key):
        from . import stream
        r=self.pool[key]; a,b=self.plan[key]['offsets']
        td=self.d/'cache'/key
        td.mkdir(parents=True,exist_ok=True)
        if (td/'av.json').exists():
            return self.media(key)
        low=round(r['start']+a,3); high=round(min(r['end'],r['start']+b),3)
        assert 0<=low<high
        stream.TIMEOUT=720
        av=stream.fetch_clip(r['source'],low,high,td/'full.mp4',ffmpeg=self.ff,ffprobe=None)
        save(td/'av.json',av)


def mcq(doc):
    if 'options' in doc:return doc.copy()
    return dict(target=doc['target'],minimum=doc['minimum'],equivalent=doc['equivalent'],
        options=[doc[k]['ask'] for k in 'ABCD'],why=[doc[k]['why'] for k in 'ABCD'],correct=0)


def run_jobs(jobs,workers):
    def run(job):
        fn,*args=job
        try:
            fn(*args)
            return args[0]
        except Exception as e:print('FAILED',fn.__name__,args[0],type(e).__name__,str(e)[:120],flush=True)
    with cf.ThreadPoolExecutor(workers) as pool:
        return [v for v in pool.map(run,jobs) if v is not None]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('step')
    p.add_argument('keys',nargs='*')
    p.add_argument('--config',default='config.local.json')
    p.add_argument('--workers',type=int,default=4,choices=range(1,7))
    p.add_argument('--budget',type=int,default=28,choices=range(1,LIMIT+1))
    args=p.parse_args()
    os.umask(0o077)
    opts=settings.load_config(Path(args.config))
    opts['sampling']['max_calls']=args.budget
    b=Batch(args.root,opts)
    keys=list(dict.fromkeys(args.keys or list(b.plan)))
    jobs=[]
    if args.step=='ground':
        missing=[k for k in keys if not (b.d/'drafts'/(k+'-selection.json')).exists()]
        if missing: jobs.append((b.select,missing))
        jobs += [(b.evidence,k) for k in keys if (b.d/'cache'/k/'av.json').exists() and not (b.d/'drafts'/(k+'-ground.json')).exists()]
    elif args.step in ('prepare','test','audit','all'):
        if args.step in ('prepare','all'):
            run_jobs([(b.evidence,k) for k in keys if not b.draft(k,'ground').exists()],args.workers)
            keys=run_jobs([(b.run_probe,k) for k in keys if b.draft(k,'ground').exists()],args.workers)
        if args.step in ('test','all'):
            finished=run_jobs([(b.evaluate,k,label) for label in ('prefix','inquiry','use') for k in keys
                      if b.draft(k,'reply').exists()],args.workers)
            keys=[k for k in keys if finished.count(k)==3]
        if args.step in ('audit','all'):
            jobs=[(b.judge,k) for k in keys if all(b.draft(k,'blind-'+s).exists() for s in ('prefix','inquiry','use'))]
    elif args.step=='export':
        b.pack(keys)
    elif args.step=='fetch':
        jobs=[(b.fetch,k) for k in keys]
    elif args.step=='targeted':
        jobs=[(b.targeted,k) for k in keys]
    else:
        raise ValueError('unknown stage')
    run_jobs(jobs,args.workers)
    print('STAGE END',args.step,b.used)

if __name__=='__main__':
    main()
